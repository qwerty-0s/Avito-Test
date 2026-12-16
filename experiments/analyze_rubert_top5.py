import argparse
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from transformers import AutoTokenizer

from eda import DATA_DIR
from metric import NONE, evaluate, index_by_chat_id, macro_f1, read_csv
from rubert_data import make_windows
from rubert_model import forward_batch, load_batch, load_price_model, predict, span_scores, update_price_logits
from train_rubert import make_loader


TOP_K = 5


@dataclass(frozen=True)
class Span:
    answer: str
    score: float
    window: int
    char_start: int
    char_end: int
    buyer_message: int


def window_top_spans(window, window_index, scores, positions, max_answer_tokens):
    candidates = {}
    for score, index in zip(scores, positions):
        if not math.isfinite(score):
            break
        start, extra_tokens = divmod(index, max_answer_tokens)
        end = start + extra_tokens
        char_start, char_end = window.offsets[start][0], window.offsets[end][1]
        answer = window.text[char_start:char_end]
        if answer not in candidates:
            candidates[answer] = Span(answer, score, window_index, char_start, char_end, window.buyer_ids[start])
            if len(candidates) == TOP_K:
                break
    return candidates.values()


@torch.inference_mode()
def top_spans(model, loader, device, max_answer_tokens, positions):
    model.eval()
    by_chat = defaultdict(dict)
    price_logits = {}
    seen = 0
    started = time.monotonic()
    for batch in loader:
        tensors = load_batch(batch, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            start, end, window_logits = forward_batch(model, tensors)
        update_price_logits(price_logits, batch["windows"], window_logits)
        scores, null_score = span_scores(start, end, tensors["buyer_ids"], tensors["cls"], max_answer_tokens)
        values, indices = scores.flatten(1).sort(descending=True, stable=True)
        margins = (values - null_score[:, None]).tolist()
        for window, scores, pair_indices in zip(batch["windows"], margins, indices.tolist()):
            candidates = by_chat[window.chat_id]
            for span in window_top_spans(window, positions[id(window)], scores, pair_indices, max_answer_tokens):
                previous = candidates.get(span.answer)
                if previous is None or (span.score, -span.window) > (previous.score, -previous.window):
                    candidates[span.answer] = span
        seen += len(batch["windows"])
        if seen == len(loader.dataset) or seen % (50 * loader.batch_size) == 0:
            print(f"Scored {seen}/{len(loader.dataset)} windows in {time.monotonic() - started:.1f}s", flush=True)
    results = {}
    for cid, candidates in by_chat.items():
        best = sorted(candidates.values(), key=lambda span: (-span.score, span.window))[:TOP_K]
        bonus = price_logits.get(cid, 0.0)
        results[cid] = [replace(span, score=span.score + bonus) for span in best]
    return results


def summarize(rows, candidates, local, published):
    ranks = Counter()
    errors = defaultdict(Counter)
    for row in rows:
        cid, target = row["chat_id"], row["target"]
        if target == NONE:
            continue
        rank = next((i for i, span in enumerate(candidates.get(cid, []), 1) if span.answer == target), 0)
        ranks[rank] += 1
        if published[cid] != target:
            kind = "missed_price" if published[cid] == NONE else "wrong_span"
            errors[kind][rank] += 1
    top_k = {k: sum(ranks[i] for i in range(1, k + 1)) for k in range(1, TOP_K + 1)}
    return {
        "positive_dialogues": sum(ranks.values()),
        "correct_price_in_top_k": top_k,
        "published_errors_by_target_rank": errors,
        "local_matches_published": sum(local[cid] == answer for cid, answer in published.items()),
        "published_macro_f1": macro_f1(evaluate(rows, published)),
        "local_macro_f1": macro_f1(evaluate(rows, local)),
    }


def main():
    parser = argparse.ArgumentParser(description="Diagnose a saved RuBERT on validation using five distinct answers.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--val", type=Path, default=DATA_DIR / "val.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("rubert_output/top5"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch size and thread count must be positive")

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = json.loads((args.model_dir / "settings.json").read_text(encoding="utf-8"))
    rows = read_csv(args.val)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, fix_mistral_regex=False)
    windows, _ = make_windows(
        rows, tokenizer, max_length=settings["max_length"], stride=settings["stride"],
        use_vertical=settings.get("use_vertical", False),
    )
    positions = {id(window): index for index, window in enumerate(windows)}
    windows.sort(key=lambda window: len(window.input_ids))
    loader = make_loader(windows, tokenizer, args.batch_size)
    model = load_price_model(args.model_dir, device)

    print(f"Analyzing {len(rows)} dialogues and {len(windows)} windows on {device}", flush=True)
    candidates = top_spans(model, loader, device, settings["max_answer_tokens"], positions)
    rankings = {cid: (spans[0].answer, spans[0].score) for cid, spans in candidates.items() if spans}
    local = predict(rows, rankings, settings["threshold"])
    reference = args.model_dir / "val_predictions.csv"
    labeled = all("target" in row for row in rows)
    published = index_by_chat_id(read_csv(reference), "target_price") if labeled and reference.is_file() else local
    summary = summarize(rows, candidates, local, published) if labeled else {"dialogues": len(rows)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "val_top5.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            cid = row["chat_id"]
            record = {
                "chat_id": cid,
                "vertical": row["vertical"],
                "published_answer": published[cid],
                "local_answer": local[cid],
                "candidates": [asdict(span) for span in candidates.get(cid, [])],
            }
            if labeled:
                record["target"] = row["target"]
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
