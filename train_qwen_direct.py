import argparse
import json
import math
import os
import random
import time
from collections import Counter
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from eda import clean_train
from metric import NONE, read_csv
from qwen_direct import MAX_ANSWER, MODEL_ID, load_model, prepare_validation, prompt_tokens, validate


def training_examples(rows, tokenizer, max_length):
    examples = []
    counts = Counter()
    for row in rows:
        target = row["target"]
        if target != NONE:
            messages = json.loads(row["payload"])
            if not any(not m["side"] and target in m["text"] for m in messages):
                counts["not_in_buyer"] += 1
                continue
        prompt, shortened = prompt_tokens(tokenizer, row, max_length)
        if shortened:
            counts["shortened"] += 1
            if target != NONE and target not in tokenizer.decode(prompt):
                counts["answer_truncated"] += 1
                continue
        answer = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(answer) > MAX_ANSWER or tokenizer.decode(answer[:-1], clean_up_tokenization_spaces=False) != target:
            raise ValueError(f"Unrepresentable answer in chat {row['chat_id']}")
        examples.append((prompt, answer))
        counts["none" if target == NONE else "price"] += 1
    return examples, counts


def length(example):
    prompt, answer = example
    return len(prompt) + len(answer) - 1


def batches(examples, size, seed):
    rng = random.Random(seed)
    shuffled = examples.copy()
    rng.shuffle(shuffled)
    shuffled.extend(shuffled[:(-len(shuffled)) % size])
    groups = []
    for start in range(0, len(shuffled), size * 32):
        block = sorted(shuffled[start:start + size * 32], key=length)
        for i in range(0, len(block), size):
            groups.append(block[i:i + size])
    rng.shuffle(groups)
    return groups


def collate(examples, pad_id, device):
    width = max(map(length, examples))
    supervised = max(len(answer) for _, answer in examples)
    inputs, masks, labels = [], [], []
    for prompt, answer in examples:
        ids = prompt + answer[:-1]
        left = width - len(ids)
        inputs.append([pad_id] * left + ids)
        masks.append([0] * left + [1] * len(ids))
        labels.append([-100] * (supervised - len(answer)) + answer)
    return tuple(torch.tensor(x, device=device) for x in (inputs, masks, labels))


def answer_loss(logits, labels):
    losses = F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none")
    return (losses.sum(dim=1) / labels.ne(-100).sum(dim=1)).mean()


def update(model, group, tokenizer, optimizer, device, args):
    distributed = dist.is_initialized()
    local = group[dist.get_rank()::dist.get_world_size()] if distributed else group
    micro = min(len(local), max(1, args.token_budget // max(map(length, group))))
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for start in range(0, len(local), micro):
        examples = local[start:start + micro]
        ids, mask, labels = collate(examples, tokenizer.pad_token_id, device)
        final = start + micro >= len(local)
        with model.no_sync() if distributed and not final else nullcontext():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                               logits_to_keep=labels.shape[1]).logits
                loss = answer_loss(logits, labels) * len(examples) / len(local)
            loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total, norm


def run(args, device):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    distributed = dist.is_initialized()
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", use_fast=True)
    val = read_csv(args.val) if args.val is not None else []
    train = clean_train(read_csv(args.train), val)
    examples, counts = training_examples(train, tokenizer, args.max_length)
    if len(examples) < args.batch_size:
        raise ValueError("Too few training examples")
    if args.smoke:
        val = sorted(val, key=lambda row: len(row["payload"]))[-world * 2:] + val[:world * 2]
    val_items, shortened = prepare_validation(tokenizer, val, args.max_length)
    if rank == 0:
        print(f"Train: {len(examples)} of {len(train)} cleaned dialogues, {dict(counts)}")
        print(f"Validation: {len(val_items)} dialogues, {shortened} prompts shortened")
        print(f"Training on {world} GPUs, global batch {args.batch_size}, context {args.max_length}")

    base = load_model(args.model, device)
    base = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.frozen_embeddings_bf16:
        for layer in (base.get_input_embeddings(), base.get_output_embeddings()):
            if layer.weight.requires_grad or not layer.weight.is_floating_point():
                raise ValueError("Expected a frozen floating-point embedding or output projection")
            layer.to(dtype=torch.bfloat16)
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, target_modules="all-linear",
    ))
    if rank == 0:
        model.print_trainable_parameters()
    wrapped = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False) if distributed else model
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    per_epoch = math.ceil(len(examples) / args.batch_size)
    steps = per_epoch * (args.schedule_epochs or args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(steps * 0.05)), steps)
    history = []
    for epoch in range(1, args.epochs + 1):
        groups = batches(examples, args.batch_size, args.seed + epoch)
        if args.smoke:
            longest = sorted(examples, key=length)[-args.batch_size:]
            groups = [longest, groups[0]]
        wrapped.train()
        total = torch.zeros((), device=device)
        started = time.monotonic()
        for step, group in enumerate(groups, 1):
            loss, norm = update(wrapped, group, tokenizer, optimizer, device, args)
            scheduler.step()
            total += loss
            if step in (1, 5, len(groups)) or step % 20 == 0:
                running = total.clone()
                peak = torch.tensor(torch.cuda.max_memory_reserved(device) / 2**30, device=device)
                if distributed:
                    dist.all_reduce(running)
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if rank == 0:
                    speed = args.batch_size * step / (time.monotonic() - started)
                    print(f"Epoch {epoch}/{args.epochs} step {step}/{len(groups)} "
                          f"loss={running.item()/(step*world):.4f} grad={norm.item():.3f} "
                          f"speed={speed:.2f} dialogues/s peak={peak.item():.2f} GiB", flush=True)
        folder = args.output_dir / f"epoch_{epoch}"
        if rank == 0 and not args.smoke:
            model.save_pretrained(folder / "adapter")
            print(f"Saved adapter to {folder}")
        if distributed:
            dist.barrier()
        metrics = validate(model, tokenizer, val, val_items, args.eval_batch_size, folder) if val else {}
        if rank == 0:
            history.append({"epoch": epoch, "train_loss_rank0": total.item() / len(groups), **metrics})
            (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if distributed:
            dist.barrier()
        if args.smoke:
            break


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen to copy a buyer's price or output NONE.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--schedule-epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--token-budget", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--frozen-embeddings-bf16", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.lr, args.token_budget) <= 0:
        parser.error("Use positive parameters")
    if args.schedule_epochs is not None and args.schedule_epochs < args.epochs:
        parser.error("Scheduled epochs cannot be shorter than the run")
    if args.smoke and args.val is None:
        parser.error("The smoke test also requires validation data")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    if args.batch_size % world:
        parser.error("Global batch size must be divisible by the number of GPUs")
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    try:
        run(args, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
