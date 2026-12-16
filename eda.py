import argparse
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from metric import NONE, VERTICALS, read_csv


DATA_DIR = Path(__file__).with_name("Данные_для_кандидатов")
PIECES = re.compile(r"\w+|[^\s\w]")


def dialogue_key(row):
    return tuple((message["side"], message["text"]) for message in json.loads(row["payload"]))


def clean_train(train, val):
    val_dialogues = {dialogue_key(row) for row in val}
    groups = defaultdict(list)
    for row in train:
        groups[dialogue_key(row)].append(row)

    clean = []
    for key, group in groups.items():
        if key in val_dialogues or len({row["target"] for row in group}) > 1:
            continue
        clean.append(group[0])
    return clean


def describe_lengths(label, lengths):
    ordered = sorted(lengths)
    percentiles = (50, 90, 95, 99, 100)
    values = (ordered[math.ceil(p * len(ordered) / 100) - 1] for p in percentiles)
    print(label + ": " + ", ".join(f"p{p}={n}" for p, n in zip(percentiles, values)))


def describe_split(path):
    rows = read_csv(path)
    verticals = Counter(row["vertical"] for row in rows)
    id_targets = defaultdict(list)
    payloads = set()
    lengths = []
    pieces = []
    positives = Counter()
    locations = Counter()
    repeated = 0
    written = 0

    for row in rows:
        messages = json.loads(row["payload"])
        target = row.get("target")
        id_targets[row["chat_id"]].append(target)
        payloads.add(tuple((m["side"], m["text"]) for m in messages))
        lengths.append(len(messages))
        pieces.append(sum(len(PIECES.findall(m["text"])) + 2 for m in messages))
        if target is None or target == NONE:
            continue

        positives[row["vertical"]] += 1
        buyer = sum(m["text"].count(target) for m in messages if m["side"] is False)
        seller = any(target in m["text"] for m in messages if m["side"] is True)
        locations["Buyer" if buyer else "Seller only" if seller else "Absent"] += 1
        repeated += buyer > 1
        written += not any(ch.isdecimal() for ch in target)

    print(f"\n{path.stem} ({len(rows)} rows)")
    for vertical in VERTICALS:
        total = verticals[vertical]
        positive = positives[vertical]
        extra = f", price {positive} ({positive / total:.1%})" if "target" in rows[0] and total else ""
        print(f"  {vertical:<9} {total:>5}{extra}")
    describe_lengths("Messages", lengths)
    describe_lengths("Approximate length in regex pieces with role markers", pieces)
    duplicates = [targets for targets in id_targets.values() if len(targets) > 1]
    conflicts = sum(len(set(targets)) > 1 for targets in duplicates)
    print(f"Duplicate ID groups: {len(duplicates)}, conflicting labels: {conflicts}")
    if "target" in rows[0]:
        print(f"Price: {positives.total()}, NONE: {len(rows) - positives.total()}")
        print("Target locations: " + ", ".join(f"{key}={locations[key]}" for key in ("Buyer", "Seller only", "Absent")))
        print(f"Repeated buyer spans: {repeated}. Targets without digits: {written}")
    return set(id_targets), payloads


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize the competition datasets without printing messages.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    splits = {name: describe_split(args.data_dir / f"{name}.csv") for name in ("train", "val", "test")}
    for a, b in combinations(splits, 2):
        ids_a, payloads_a = splits[a]
        ids_b, payloads_b = splits[b]
        print(f"{a}/{b} overlap: {len(ids_a & ids_b)} unique IDs, {len(payloads_a & payloads_b)} unique payloads")
