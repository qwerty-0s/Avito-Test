import argparse
import json
from collections import Counter

from transformers import AutoConfig, AutoTokenizer

from eda import DATA_DIR, describe_lengths
from metric import NONE, VERTICALS, read_csv
from rubert_data import align_spans, find_target_spans, format_dialogue


def audit_split(path, tokenizer, max_length):
    rows = read_csv(path)
    lengths = []
    counts = Counter()
    positive_by_vertical = Counter()
    aligned_by_vertical = Counter()
    limits = sorted({min(256, max_length), max_length})
    suffix_tokens = tokenizer.num_special_tokens_to_add() - 1

    batch_size = 128
    for first in range(0, len(rows), batch_size):
        batch = rows[first:first + batch_size]
        dialogues = [format_dialogue(json.loads(row["payload"])) for row in batch]
        encoded = tokenizer(
            [text for text, _ in dialogues],
            truncation=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        for row, (text, buyer_spans), offsets in zip(batch, dialogues, encoded["offset_mapping"]):
            lengths.append(len(offsets))
            target = row.get("target")
            if target is None or target == NONE:
                continue

            vertical = row["vertical"]
            positive_by_vertical[vertical] += 1
            char_spans = list(find_target_spans(text, buyer_spans, target))
            if not char_spans:
                counts["missing"] += 1
                continue

            token_spans = list(align_spans(offsets, char_spans))
            if not token_spans:
                counts["unaligned"] += 1
                continue

            start_token, end_token = min(token_spans, key=lambda span: span[1])
            if text[offsets[start_token][0]:offsets[end_token][1]] != target:
                raise ValueError(f"Cannot recover the target in chat {row['chat_id']!r}")
            aligned_by_vertical[vertical] += 1
            counts["multiple"] += len(token_spans) > 1
            for limit in limits:
                counts[f"answer_after_{limit}"] += end_token >= limit - suffix_tokens

    print(f"\n{path.stem}: {len(rows)} dialogues")
    describe_lengths("RuBERT tokens (including role markers, [CLS] and [SEP])", lengths)
    for limit in limits:
        print(f"Dialogues longer than {limit} tokens: {sum(length > limit for length in lengths)}")
    if positive_by_vertical:
        positive = positive_by_vertical.total()
        aligned = aligned_by_vertical.total()
        print(f"Positive dialogues: {positive}; exact token spans: {aligned}/{positive} ({aligned / positive:.2%})")
        print(f"Absent from buyer messages: {counts['missing']}; literal but unaligned: {counts['unaligned']}")
        print(f"Multiple exact token spans: {counts['multiple']}")
        for vertical in VERTICALS:
            print(f"  {vertical:<9} {aligned_by_vertical[vertical]}/{positive_by_vertical[vertical]}")
        for limit in limits:
            print(f"Aligned answers lost by keeping the first {limit} tokens: {counts[f'answer_after_{limit}']}")


def main():
    parser = argparse.ArgumentParser(description="Check whether RuBERT token boundaries recover exact prices.")
    parser.add_argument("--model", default="DeepPavlov/rubert-base-cased", help="Model ID or local model folder.")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, fix_mistral_regex=False)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for character offsets.")
    config = AutoConfig.from_pretrained(args.model)
    for split in ("train", "val", "test"):
        audit_split(DATA_DIR / f"{split}.csv", tokenizer, config.max_position_embeddings)


if __name__ == "__main__":
    main()
