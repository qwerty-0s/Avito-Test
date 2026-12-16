import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from eda import clean_train
from metric import NONE, evaluate, print_scores, read_csv, save_predictions
from qwen_direct import MODEL_ID, load_model
from rubert_model import predict
from train_qwen_direct import batches

from .rerank_qwen import MAX_CANDIDATES, choice_tokens, prompt_tokens, rank_dialogues


def load_candidates(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            cid = row["chat_id"]
            options = [candidate["answer"] for candidate in row["candidates"]]
            if cid in records or len(options) > MAX_CANDIDATES or len(set(options)) != len(options) or NONE in options:
                raise ValueError(f"Invalid candidate list for {cid}")
            records[cid] = row
    return records


def training_examples(rows, records, tokenizer, max_length):
    examples, counts = [], Counter()
    if {r["chat_id"] for r in rows} != records.keys():
        raise ValueError("Training IDs must match the candidate IDs")
    for row in rows:
        rec = records[row["chat_id"]]
        if rec["target"] != row["target"]:
            raise ValueError(f"Inconsistent label for {row['chat_id']}")
        options = [candidate["answer"] for candidate in rec["candidates"]]
        target = row["target"]
        counts["dialogues"] += 1
        counts["missing_price"] += target != NONE and target not in options
        if not options:
            counts["no_options"] += 1
            continue
        ids, shortened = prompt_tokens(tokenizer, row, options, max_length)
        label = options.index(target) + 1 if target in options else 0
        examples.append((ids, [label, len(options)]))
        counts["positive" if label else "none"] += 1
        counts["shortened"] += shortened
    return examples, counts


def train_update(model, group, tokenizer, labels, optimizer, token_budget, device):
    micro_batch = max(1, token_budget // max(len(ids) for ids, _ in group))
    optimizer.zero_grad(set_to_none=True)
    loss_total = torch.zeros((), device=device)
    for first in range(0, len(group), micro_batch):
        examples = group[first:first + micro_batch]
        inputs = tokenizer.pad(
            {"input_ids": [ids for ids, _ in examples]}, padding=True, return_tensors="pt",
        ).to(device)
        targets, counts = torch.tensor([options for _, options in examples], device=device).T
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**inputs, use_cache=False, logits_to_keep=1)
            logits = output.logits[:, -1, labels].float()
            logits = logits.masked_fill(torch.arange(MAX_CANDIDATES + 1, device=device) > counts[:, None], -torch.inf)
            loss = F.cross_entropy(logits, targets, reduction="sum") / len(group)
        loss.backward()
        loss_total += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss_total


def prepare_validation(rows, records, tokenizer, max_length):
    items = []
    for row in rows:
        cid = row["chat_id"]
        options = [c["answer"] for c in records[cid]["candidates"]]
        if options:
            ids, _ = prompt_tokens(tokenizer, row, options, max_length)
            items.append((cid, options, ids))
    return sorted(items, key=lambda x: len(x[2]))


def choose_on_disagreements(references, ranked, margin=2.0):
    answers = {cid: row["published_answer"] for cid, row in references.items()}
    for cid, row in references.items():
        options = row["candidates"]
        if answers[cid] != NONE and len(options) >= 2 and cid in ranked:
            if options[0]["score"] - options[1]["score"] <= margin:
                answer, score = ranked[cid]
                answers[cid] = answer if score >= 0 else NONE
    return answers


def validate(model, tokenizer, rows, records, items, batch_size, directory):
    ranked = rank_dialogues(model.eval(), tokenizer, items, batch_size)
    versions = {
        "large": {cid: row["published_answer"] for cid, row in records.items()},
        "qwen": predict(rows, ranked, 0),
        "selective_qwen": choose_on_disagreements(records, ranked),
    }
    results = {}
    for name, answers in versions.items():
        scores = evaluate(rows, answers)
        print(name)
        print_scores(scores)
        save_predictions(directory / f"val_{name}.csv", answers)
        results[name] = sum(score.f1 for score in scores.values()) / len(scores)
    return results


def main():
    parser = argparse.ArgumentParser(description="Fit Qwen on actual out-of-fold Top-5 from ruRoBERTa Large")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--train-top5", type=Path, required=True)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--val-top5", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--schedule-epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--token-budget", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if bool(args.val) != bool(args.val_top5):
        parser.error("Provide both validation files or neither")
    if args.schedule_epochs is not None and args.schedule_epochs < args.epochs:
        parser.error("Scheduled epochs cannot be shorter than the run")
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.token_budget) < 1:
        parser.error("Use positive training and batch sizes")

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", use_fast=True)
    val = read_csv(args.val) if args.val else []
    records = load_candidates(args.train_top5)
    rows = clean_train(read_csv(args.train), val)
    if args.val and any("oof_fold" not in row for row in records.values()):
        raise ValueError("Candidate records for this training run must have out-of-fold provenance")
    examples, counts = training_examples(rows, records, tokenizer, args.max_length)
    if len(examples) < args.batch_size:
        raise ValueError("Not enough training dialogues")
    print(f"Training options: {dict(counts)}", flush=True)
    if val:
        val_records = load_candidates(args.val_top5)
        val_items = prepare_validation(val, val_records, tokenizer, args.max_length)
        if args.smoke:
            val_items = val_items[:4] + val_items[-4:]
            val_ids = {cid for cid, _, _ in val_items}
            val = [row for row in val if row["chat_id"] in val_ids]
            val_records = {cid: val_records[cid] for cid in val_ids}

    torch.manual_seed(args.seed)
    device = torch.device("cuda", 0)
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    base = prepare_model_for_kbit_training(load_model(args.model, device))
    model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32,
                                          target_modules="all-linear"))
    model.print_trainable_parameters()
    labels = torch.tensor(choice_tokens(tokenizer), device=device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    steps = math.ceil(len(examples) / args.batch_size) * (args.schedule_epochs or args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, steps // 20), steps)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        groups = batches(examples, args.batch_size, args.seed + epoch)
        if args.smoke:
            groups = [sorted(examples, key=lambda x: len(x[0]))[-args.batch_size:], groups[0]]
        started = time.monotonic()
        total = torch.zeros((), device=device)
        for step, group in enumerate(groups, 1):
            total += train_update(model, group, tokenizer, labels, optimizer, args.token_budget, device)
            scheduler.step()
            if step in (1, 5, len(groups)) or step % 20 == 0:
                rate = args.batch_size * step / (time.monotonic() - started)
                peak = torch.cuda.max_memory_reserved(device) / 2**30
                print(f"Epoch {epoch}/{args.epochs} step {step}/{len(groups)} loss={total.item()/step:.4f} "
                      f"speed={rate:.2f} dialogues/s peak={peak:.2f} GiB", flush=True)
        directory = args.output_dir / f"epoch_{epoch}"
        directory.mkdir(parents=True, exist_ok=False)
        if not args.smoke:
            model.save_pretrained(directory / "adapter")
            print(f"Saved adapter to {directory / 'adapter'}", flush=True)
        entry = {"epoch": epoch, "train_loss": total.item() / len(groups)}
        if val:
            entry.update(validate(model, tokenizer, val, val_records, val_items, args.eval_batch_size, directory))
        history.append(entry)
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if args.smoke:
            break


if __name__ == "__main__":
    main()
