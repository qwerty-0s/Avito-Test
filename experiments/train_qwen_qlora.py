import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from baseline import extract_candidates
from eda import clean_train
from metric import NONE, read_csv
from qwen_direct import MODEL_ID, load_model

from .rerank_qwen import MAX_CANDIDATES, choice_tokens, prompt_tokens


def training_options(row, rng):
    buyers = [m for m in json.loads(row["payload"]) if m["side"] is False]
    target = row["target"]
    if target != NONE and not any(target in m["text"] for m in buyers):
        return []

    amounts, boundaries, other = [], [], []
    for message in buyers:
        text = message["text"]
        for candidate in extract_candidates([message], add_period_variants=True):
            answer, start = candidate.text, candidate.start
            end = start + len(answer)
            amounts.append((answer, candidate.looks_like_offer))
            before = re.search(r"\S+[ \t]+$", text[:start])
            after = re.match(r"[!?]|[ \t]+\S+", text[end:])
            if before:
                boundaries.append(text[before.start():end])
            if after:
                boundaries.append(text[start:end + after.end()])
            first_number = re.search(r"\d+", answer)
            if first_number:
                boundaries.append(first_number.group())
        other.extend(re.findall(r"[^\W\d_]{2,}(?:[ \t]+[^\W\d_]{2,})?", text))

    rng.shuffle(amounts)
    amounts.sort(key=lambda item: item[1], reverse=True)
    rng.shuffle(boundaries)
    rng.shuffle(other)
    options = [target] if target != NONE else []
    for answers, take in (([answer for answer, _ in amounts], 3), (boundaries, 2), (other, MAX_CANDIDATES)):
        added = 0
        for answer in answers:
            if len(options) == MAX_CANDIDATES or added == take:
                break
            if answer not in options and answer != NONE and len(answer) <= 64:
                options.append(answer)
                added += 1
    rng.shuffle(options)
    return options


def make_dataset(rows, tokenizer, max_length, limit, seed):
    rng = random.Random(seed)
    rng.shuffle(rows)
    dataset, stats = [], Counter()
    for row in rows:
        options = training_options(row, rng)
        if not options:
            continue
        ids, shortened = prompt_tokens(tokenizer, row, options, max_length)
        label = 0 if row["target"] == NONE else options.index(row["target"]) + 1
        dataset.append((ids, len(options), label))
        stats.update({"price" if label else "NONE": 1, "shortened": int(shortened)})
        if len(dataset) == limit:
            break
    if not dataset:
        raise ValueError("No usable training dialogues")
    return dataset, stats


def train(args, device, world, rank):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", use_fast=True)
    rows = clean_train(read_csv(args.train), read_csv(args.val))
    dataset, stats = make_dataset(rows, tokenizer, args.max_length, args.limit, args.seed)
    if rank == 0:
        print(f"Train: {len(dataset)} dialogues, {dict(stats)}, context up to {args.max_length} tokens", flush=True)

    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader = DataLoader(dataset, sampler=sampler, batch_size=None)
    labels = torch.tensor(choice_tokens(tokenizer), device=device)
    base = load_model(args.model, device)
    base = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, target_modules="all-linear",
    ))
    if rank == 0:
        model.print_trainable_parameters()
        print(f"Training with {world} GPUs and {args.accumulation * world} examples per full update", flush=True)
    wrapped = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    updates_per_epoch = math.ceil(len(loader) / args.accumulation)
    total_updates = updates_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, total_updates // 10), total_updates)
    optimizer.zero_grad(set_to_none=True)
    model.train()
    started = time.monotonic()
    seen = updates = 0
    loss_sum = torch.zeros((), device=device)
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for i, (ids, count, label) in enumerate(loader):
            group_size = min(args.accumulation, len(loader) - (i // args.accumulation) * args.accumulation)
            sync = (i + 1) % args.accumulation == 0 or i + 1 == len(loader)
            input_ids = torch.tensor([ids], device=device)
            with (nullcontext() if sync else wrapped.no_sync()):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = wrapped(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits
                    choices = logits[:, -1, labels[:count + 1]].float()
                    loss = F.cross_entropy(choices, torch.tensor([label], device=device))
                (loss / group_size).backward()
            seen += 1
            loss_sum += loss.detach()
            if not sync:
                continue
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if updates == 1 or updates % args.log_every == 0 or updates == total_updates:
                totals = loss_sum.clone()
                dist.all_reduce(totals)
                peak = torch.tensor(torch.cuda.max_memory_reserved(device) / 2**30, device=device)
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if rank == 0:
                    speed = seen * world / (time.monotonic() - started)
                    print(f"Update {updates}/{total_updates}: loss={totals.item()/(seen*world):.4f}, "
                          f"{speed:.2f} dialogues/s, peak reserved across GPUs={peak.item():.2f} GiB", flush=True)
    if rank == 0:
        model.save_pretrained(args.output_dir)
        print(f"Saved adapter to {args.output_dir}", flush=True)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description="Train a QLoRA adapter to choose buyer-price candidates.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True, help="Exclude duplicates with validation")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.limit, args.epochs, args.accumulation, args.log_every) < 1 or args.max_length < 256:
        parser.error("Use positive limits and at least 256 context tokens")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=3))
    try:
        train(args, device, dist.get_world_size(), dist.get_rank())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
