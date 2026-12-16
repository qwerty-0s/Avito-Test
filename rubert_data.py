import json
from bisect import bisect_right
from dataclasses import dataclass

import torch

from metric import NONE


VERTICAL_PROMPTS = {
    "Goods": "Категория: Товары",
    "Transport": "Категория: Транспорт",
    "Realty": "Категория: Недвижимость",
    "Services": "Категория: Услуги",
}


def format_dialogue(messages):
    parts = []
    buyer_spans = []
    position = 0
    for message in messages:
        is_buyer = message["side"] is False
        prefix = "Покупатель: " if is_buyer else "Продавец: "
        text = message["text"]
        start = position + len(prefix)
        end = start + len(text)
        if is_buyer:
            buyer_spans.append((start, end))
        parts.append(prefix + text + "\n")
        position = end + 1
    return "".join(parts), buyer_spans


def find_target_spans(text, buyer_spans, target):
    for start, end in buyer_spans:
        position = text.find(target, start, end)
        while position != -1:
            yield position, position + len(target)
            position = text.find(target, position + 1, end)


def align_spans(offsets, char_spans):
    starts = {start: index for index, (start, end) in enumerate(offsets) if start < end}
    ends = {end: index for index, (start, end) in enumerate(offsets) if start < end}
    for start, end in char_spans:
        if start in starts and end in ends and starts[start] <= ends[end]:
            yield starts[start], ends[end]


@dataclass
class Window:
    chat_id: str
    text: str
    input_ids: list[int]
    offsets: list[tuple[int, int]]
    buyer_ids: list[int]
    cls_position: int
    start: int
    end: int


def buyer_token_ids(offsets, buyer_spans):
    buyer_starts = [start for start, _ in buyer_spans]
    result = []
    for start, end in offsets:
        buyer = bisect_right(buyer_starts, start) - 1
        if buyer >= 0 and start < end <= buyer_spans[buyer][1]:
            result.append(buyer)
        else:
            result.append(-1)
    return result


def make_windows(rows, tokenizer, max_length=512, stride=64, training=False, use_vertical=False):
    windows = []
    skipped = 0
    for first in range(0, len(rows), 128):
        batch = rows[first:first + 128]
        dialogues = [format_dialogue(json.loads(row["payload"])) for row in batch]
        texts = [text for text, _ in dialogues]
        prompts = [VERTICAL_PROMPTS[row["vertical"]] for row in batch] if use_vertical else None
        encoded = tokenizer(
            prompts if use_vertical else texts,
            text_pair=texts if use_vertical else None,
            max_length=max_length,
            stride=stride,
            truncation="only_second" if use_vertical else True,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        by_row = [[] for _ in batch]
        for i, sample in enumerate(encoded["overflow_to_sample_mapping"]):
            token_ids = encoded["input_ids"][i]
            offsets = encoded["offset_mapping"][i]
            if use_vertical:
                offsets = [
                    offset if sequence == 1 else (0, 0)
                    for sequence, offset in zip(encoded.sequence_ids(i), offsets)
                ]
            by_row[sample].append((token_ids, offsets))

        for row, (text, buyer_spans), row_windows in zip(batch, dialogues, by_row):
            target = row["target"] if training else NONE
            char_spans = [] if target == NONE else list(find_target_spans(text, buyer_spans, target))
            found = False
            labelled = []
            for input_ids, offsets in row_windows:
                cls = input_ids.index(tokenizer.cls_token_id)
                buyer_ids = buyer_token_ids(offsets, buyer_spans)
                spans = list(align_spans(offsets, char_spans))
                start, end = max(spans, default=(cls, cls))
                if spans:
                    found = True
                    recovered = text[offsets[start][0]:offsets[end][1]]
                    if recovered != target or buyer_ids[start] < 0 or buyer_ids[start] != buyer_ids[end]:
                        raise ValueError(f"Incorrect span in chat {row['chat_id']}")
                labelled.append(Window(row["chat_id"], text, input_ids, offsets, buyer_ids, cls, start, end))
            if target != NONE and not found:
                skipped += 1
                continue
            windows.extend(labelled)
    return windows, skipped


def collate_windows(windows, pad_token_id):
    length = max(len(window.input_ids) for window in windows)
    input_ids = torch.full((len(windows), length), pad_token_id, dtype=torch.long)
    attention = torch.zeros_like(input_ids)
    buyer_ids = torch.full_like(input_ids, -1)
    for row, window in enumerate(windows):
        size = len(window.input_ids)
        input_ids[row, :size] = torch.tensor(window.input_ids)
        attention[row, :size] = 1
        buyer_ids[row, :size] = torch.tensor(window.buyer_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention,
        "buyer_ids": buyer_ids,
        "cls": torch.tensor([w.cls_position for w in windows]),
        "start": torch.tensor([w.start for w in windows]),
        "end": torch.tensor([w.end for w in windows]),
        "windows": windows,
    }


def collate_dialogues(dialogues, pad_token_id):
    windows = [window for dialogue in dialogues for window in dialogue]
    batch = collate_windows(windows, pad_token_id)
    batch["window_counts"] = [len(dialogue) for dialogue in dialogues]
    batch["has_price"] = torch.tensor(
        [any(w.start != w.cls_position for w in dialogue) for dialogue in dialogues],
        dtype=torch.float32,
    )
    return batch
