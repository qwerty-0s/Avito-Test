import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModel, AutoTokenizer, BertConfig, get_linear_schedule_with_warmup

from baseline import extract_candidates
from eda import DATA_DIR, clean_train
from metric import NONE, evaluate, macro_f1, print_scores, read_csv, save_predictions
from rubert_data import collate_dialogues, collate_windows, make_windows
from rubert_model import (
    CLASSIFICATION_WEIGHT,
    MAX_ANSWER_TOKENS,
    PriceRuBERT,
    classification_metrics,
    forward_batch,
    load_batch,
    load_price_model,
    predict,
    price_loss,
    score_dialogues,
)


MODEL_ID = "DeepPavlov/rubert-base-cased"
MODEL_REVISION = "4036cab694767a299f2b9e6492909664d9414229"


def mean_training_loss(total_loss, seen, world):
    loss = total_loss.clone()
    if world > 1:
        dist.all_reduce(loss)
    return loss.item() / (seen * world)


def train_epoch(model, loader, optimizer, scheduler, scaler, device, accumulation, epoch,
                log_every=100, benchmark_updates=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    distributed = isinstance(model, DistributedDataParallel)
    world = dist.get_world_size() if distributed else 1
    leader = not distributed or dist.get_rank() == 0
    samples = len(loader.sampler)
    seen = 0
    update = 0
    total_loss = torch.zeros((), device=device)
    started = time.monotonic()
    for step, batch in enumerate(loader):
        tensors = load_batch(batch, device)
        size = len(batch["window_counts"])
        group_start = (step // accumulation) * accumulation * loader.batch_size
        group_size = min(accumulation * loader.batch_size, samples - group_start)
        synchronize = (step + 1) % accumulation == 0 or step + 1 == len(loader)
        with model.no_sync() if distributed and not synchronize else nullcontext():
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                start, end, window_logits = forward_batch(model, tensors)
                loss = price_loss(start, end, window_logits, tensors, batch["window_counts"])
            scaler.scale(loss * (size / group_size)).backward()
        seen += size
        total_loss += loss.detach() * size
        if not synchronize:
            continue
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        update += 1
        if update % log_every == 0 or update == benchmark_updates:
            mean_loss = mean_training_loss(total_loss, seen, world)
            if leader:
                elapsed = time.monotonic() - started
                peak = f", peak reserved={torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB" if device.type == "cuda" else ""
                total_seen = seen * world
                print(f"Epoch {epoch}, update {update}: loss={mean_loss:.4f}, "
                      f"{total_seen / elapsed:.2f} dialogues/s ({total_seen} in {elapsed:.1f}s){peak}",
                      flush=True)
            if update == benchmark_updates:
                return mean_loss
    return mean_training_loss(total_loss, seen, world)


def choose_threshold(rows, ranked):
    thresholds = [step / 2 for step in range(-30, 31)]
    results = [(threshold, evaluate(rows, predict(rows, ranked, threshold))) for threshold in thresholds]
    return max(results, key=lambda result: (macro_f1(result[1]), -abs(result[0])))


def make_loader(windows, tokenizer, batch_size):
    return DataLoader(
        windows,
        batch_size=batch_size,
        collate_fn=partial(collate_windows, pad_token_id=tokenizer.pad_token_id),
    )


def make_training_loader(windows, tokenizer, batch_size, seed=42):
    dialogues = defaultdict(list)
    for window in windows:
        dialogues[window.chat_id].append(window)
    dataset = list(dialogues.values())
    sampler = DistributedSampler(dataset, seed=seed) if dist.is_initialized() else None
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
        collate_fn=partial(collate_dialogues, pad_token_id=tokenizer.pad_token_id),
    )


def run_smoke_test(windows, rows, tokenizer):
    torch.set_num_threads(2)
    short = [w for w in windows if len(w.input_ids) <= 128]
    positives = {w.chat_id: w for w in short if w.start != w.cls_position}
    negatives = {w.chat_id: w for w in short if w.chat_id not in positives and w.start == w.cls_position}
    none_chats = {row["chat_id"] for row in rows if row["target"] == NONE}
    samples = list(positives.values())[:8] + [w for cid, w in negatives.items() if cid in none_chats][:8]
    assert len(samples) == 16
    sample_ids = {window.chat_id for window in samples}
    reference = [row for row in rows if row["chat_id"] in sample_ids]
    config = BertConfig(
        vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1,
        num_attention_heads=4, intermediate_size=64, pad_token_id=tokenizer.pad_token_id,
    )
    model = PriceRuBERT(AutoModel.from_config(config))
    device = torch.device("cpu")
    train_loader = make_training_loader(samples, tokenizer, 8)
    loader = make_loader(samples, tokenizer, 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    examples = {row["chat_id"]: row["target"] for row in reference}
    print("Smoke test: 16 windows with a small randomly initialized BERT")
    for epoch in range(1, 81):
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler, device, 1, epoch)
        ranked, logits = score_dialogues(model, loader, device)
        if predict(reference, ranked, 0) == examples and classification_metrics(reference, logits)["f1"] == 1:
            print(f"Smoke test passed at epoch {epoch}: 16/16 exact, 16/16 classified, loss={loss:.4f}")
            return
    raise RuntimeError("The smoke test failed to learn all 16 examples")


def train(args, device):
    distributed = dist.is_initialized()
    world = dist.get_world_size() if distributed else 1
    leader = not distributed or dist.get_rank() == 0
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    revision = MODEL_REVISION if args.model == MODEL_ID else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision, use_fast=True, fix_mistral_regex=False)
    tokenizer.model_max_length = 512
    val = [] if args.fit_only else read_csv(args.data_dir / "val.csv")
    rows = clean_train(read_csv(args.data_dir / "train.csv"), val)
    train_windows, skipped = make_windows(rows, tokenizer, training=True, use_vertical=args.use_vertical)
    if leader:
        positives = sum(window.start != window.cls_position for window in train_windows)
        print(f"Train: {len(train_windows)} windows, {positives} positive, {skipped} unalignable dialogues skipped")
    if args.smoke_test:
        run_smoke_test(train_windows, rows, tokenizer)
        return

    global_batch = args.batch_size * args.accumulation * world
    if leader:
        print(f"PyTorch {torch.__version__}, Transformers {transformers.__version__}, device {device}, "
              f"workers {world}, effective batch {global_batch}")
    if leader and not args.fit_only and args.benchmark_updates is None:
        val_windows, _ = make_windows(val, tokenizer, use_vertical=args.use_vertical)
        print(f"Validation: {len(val)} dialogues, {len(val_windows)} windows")
        val_loader = make_loader(val_windows, tokenizer, args.batch_size)
    train_loader = make_training_loader(train_windows, tokenizer, args.batch_size, args.seed)
    updates_per_epoch = math.ceil(len(train_loader) / args.accumulation)
    if args.benchmark_updates is not None and args.benchmark_updates > updates_per_epoch:
        raise ValueError(f"Benchmark exceeds the {updates_per_epoch} updates available in one epoch")
    model = PriceRuBERT(AutoModel.from_pretrained(args.model, revision=revision)).to(device)
    if args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    training_model = model
    if distributed:
        pooler = getattr(model.encoder, "pooler", None)
        if pooler is not None:
            pooler.requires_grad_(False)
        training_model = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False, gradient_as_bucket_view=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = updates_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if leader and args.benchmark_updates is None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "rubert_price.pt"
    best_f1 = -1.0
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        if distributed:
            train_loader.sampler.set_epoch(epoch)
        loss = train_epoch(training_model, train_loader, optimizer, scheduler, scaler, device,
                           args.accumulation, epoch, args.log_every, args.benchmark_updates)
        if args.benchmark_updates is not None:
            return
        if args.fit_only:
            if leader:
                print(f"Epoch {epoch}: loss={loss:.4f}")
                history.append({"epoch": epoch, "train_loss": loss})
                (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            continue
        stop = False
        if leader:
            ranked, logits = score_dialogues(model, val_loader, device)
            classification = classification_metrics(val, logits)
            threshold, scores = choose_threshold(val, ranked)
            value = macro_f1(scores)
            zero = macro_f1(evaluate(val, predict(val, ranked, 0)))
            print(f"Epoch {epoch}: loss={loss:.4f}, F1 at zero={zero:.4f}, selected threshold={threshold:.2f}")
            print(f"Price presence at p >= 0.5: F1={classification['f1']:.4f}, "
                  f"FP={classification['false_prices']}, FN={classification['missed_prices']}")
            print_scores(scores)
            history.append({"epoch": epoch, "train_loss": loss, "threshold": threshold, "f1_at_zero": zero,
                            "price_presence": classification, "macro_f1": value,
                            "verticals": {name: score.f1 for name, score in scores.items()}})
            (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            if value > best_f1:
                best_f1, best_epoch, best_threshold = value, epoch, threshold
                torch.save(model.state_dict(), checkpoint)
            elif epoch - best_epoch >= 2:
                stop = True
        if distributed:
            flag = torch.tensor(stop, device=device)
            dist.broadcast(flag, src=0)
            stop = flag.item()
        if stop:
            break

    if not leader:
        return
    if args.fit_only:
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(model.state_dict(), temporary)
        temporary.replace(checkpoint)
        best_epoch, best_threshold = args.epochs, args.threshold
    tokenizer.save_pretrained(args.output_dir)
    model.encoder.config.save_pretrained(args.output_dir)
    settings = {"threshold": best_threshold, "epoch": best_epoch, "model": args.model, "revision": revision,
                "classification_weight": CLASSIFICATION_WEIGHT, "score": "span_margin + max_price_logit",
                "use_vertical": args.use_vertical,
                "gradient_checkpointing": args.gradient_checkpointing,
                "max_length": 512, "stride": 64, "max_answer_tokens": MAX_ANSWER_TOKENS, "seed": args.seed,
                "workers": world, "effective_batch_size": global_batch}
    (args.output_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if args.fit_only:
        print(f"Saved fixed epoch {best_epoch}, threshold {best_threshold:.2f} to {checkpoint}")
        return
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    ranked, logits = score_dialogues(model, val_loader, device)
    predictions = predict(val, ranked, best_threshold)
    scores = evaluate(val, predictions)
    assert math.isclose(macro_f1(scores), best_f1)
    print(f"Reloaded best epoch {best_epoch}, threshold {best_threshold:.2f}")
    print_scores(scores)
    save_predictions(args.output_dir / "val_predictions.csv", predictions)
    span_only = {cid: (answer, score - logits[cid]) for cid, (answer, score) in ranked.items()}
    span_threshold, span_scores_at_threshold = choose_threshold(val, span_only)
    span_predictions = predict(val, span_only, span_threshold)
    print(f"Same checkpoint using only span scores, threshold {span_threshold:.2f}")
    print_scores(span_scores_at_threshold)
    save_predictions(args.output_dir / "val_span_only_predictions.csv", span_predictions)
    probabilities = torch.tensor(list(logits.values())).sigmoid().tolist()
    save_predictions(args.output_dir / "val_has_price.csv", dict(zip(logits, probabilities)), "has_price_probability")
    missing = [row for row in val if row["target"] != NONE and not any(
        candidate.text == row["target"]
        for candidate in extract_candidates(json.loads(row["payload"]), add_period_variants=True)
    )]
    print(f"Exact among {len(missing)} candidate misses of CatBoost: "
          f"{sum(predictions[row['chat_id']] == row['target'] for row in missing)}")
    if (args.data_dir / "test.csv").is_file():
        predict_test(args, model, tokenizer, device, settings)


def predict_test(args, model, tokenizer, device, settings):
    test = read_csv(args.data_dir / "test.csv")
    windows, _ = make_windows(
        test, tokenizer, max_length=settings["max_length"], stride=settings["stride"],
        use_vertical=settings.get("use_vertical", False),
    )
    ranked, _ = score_dialogues(model, make_loader(windows, tokenizer, args.batch_size), device)
    save_predictions(args.output_dir / "submission.csv", predict(test, ranked, settings["threshold"]))
    print(f"Saved {len(test)} predictions to {args.output_dir / 'submission.csv'}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune RuBERT on buyer-price spans and price presence.")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("rubert_output"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8, help="Dialogs per worker in training, windows in inference")
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=100, help="Log training speed every N optimizer updates")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--use-vertical", action="store_true", help="Include the category in every dialogue window")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--fit-only", action="store_true", help="Fit fixed epochs and save the last checkpoint without evaluating labels")
    parser.add_argument("--benchmark-updates", type=int, help="Time the first N optimizer updates without saving a model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=-1.5, help="Preselected inference threshold in fit-only mode")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation, args.log_every) < 1:
        parser.error("epochs, batch size, accumulation and log interval must be positive")
    if args.benchmark_updates is not None and args.benchmark_updates < 1:
        parser.error("benchmark updates must be positive")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and (args.predict_only or args.smoke_test):
        parser.error("Use torchrun for training or benchmarking, and one process for prediction or the smoke test")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if torch.cuda.is_available() else torch.device("cpu")
    if args.predict_only:
        tokenizer = AutoTokenizer.from_pretrained(args.output_dir, use_fast=True, fix_mistral_regex=False)
        model = load_price_model(args.output_dir, device)
        settings = json.loads((args.output_dir / "settings.json").read_text(encoding="utf-8"))
        predict_test(args, model, tokenizer, device, settings)
        return
    if args.require_gpu and device.type != "cuda" and not args.smoke_test:
        raise RuntimeError("This training run requires a GPU")
    if world > 1:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(args, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
