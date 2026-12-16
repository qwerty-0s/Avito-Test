import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from eda import clean_train
from metric import NONE, index_by_chat_id, read_csv


FOLDS = 4
SEED = 42


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def prepare(train, val, directory):
    rows = clean_train(train, val)
    index_by_chat_id(rows, "target")
    strata = defaultdict(list)
    for row in rows:
        strata[row["vertical"], row["target"] != NONE].append(row)
    rng = random.Random(SEED)
    assignments = {}
    offset = 0
    for key in sorted(strata):
        rng.shuffle(strata[key])
        for i, row in enumerate(strata[key]):
            assignments[row["chat_id"]] = (i + offset) % FOLDS
        offset += len(strata[key])

    directory.mkdir(parents=True, exist_ok=False)
    for fold in range(FOLDS):
        folder = directory / f"fold_{fold}"
        folder.mkdir()
        held = [row for row in rows if assignments[row["chat_id"]] == fold]
        fit = [row for row in rows if assignments[row["chat_id"]] != fold]
        write_rows(folder / "train.csv", fit)
        write_rows(folder / "held.csv", held)
        print(f"Fold {fold}: {len(fit)} for training, {len(held)} held out")
    (directory / "assignments.json").write_text(json.dumps(assignments) + "\n", encoding="utf-8")


def merge(directory):
    assignments = json.loads((directory / "assignments.json").read_text(encoding="utf-8"))
    seen = set()
    counts = Counter()
    output = directory / "train_top5.jsonl"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for fold in range(FOLDS):
            folder = directory / f"fold_{fold}"
            fit = {row["chat_id"] for row in read_csv(folder / "train.csv")}
            held = index_by_chat_id(read_csv(folder / "held.csv"), "target")
            if fit & held.keys() or set(held) != {cid for cid, value in assignments.items() if value == fold}:
                raise ValueError(f"Incorrect training or held-out IDs in fold {fold}")
            with (folder / "top5" / "val_top5.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    cid = row["chat_id"]
                    if cid in seen or cid not in held or row["target"] != held[cid]:
                        raise ValueError(f"Invalid candidate row for {cid} in fold {fold}")
                    seen.add(cid)
                    answers = [candidate["answer"] for candidate in row["candidates"]]
                    if len(answers) > 5 or len(set(answers)) != len(answers) or NONE in answers:
                        raise ValueError(f"Invalid options for {cid}")
                    counts["dialogues"] += 1
                    counts["positive"] += row["target"] != NONE
                    counts["covered"] += row["target"] in answers
                    row["oof_fold"] = fold
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
    if seen != assignments.keys():
        raise ValueError(f"Expected {len(assignments)} candidate groups, found {len(seen)}")
    temporary.replace(output)
    (directory / "summary.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(dict(counts))


def prepare_refit(train, val, train_top5, val_top5, directory):
    rows = clean_train(train + val, [])
    targets = index_by_chat_id(rows, "target")
    candidates = {}
    for path in (train_top5, val_top5):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                cid = row["chat_id"]
                if cid in targets:
                    if cid in candidates or row["target"] != targets[cid]:
                        raise ValueError(f"Conflicting candidates for {cid}")
                    candidates[cid] = row
    if candidates.keys() != targets.keys():
        raise ValueError("Some refit dialogues have no candidate record")
    directory.mkdir(parents=True, exist_ok=True)
    write_rows(directory / "train.csv", rows)
    with (directory / "train_top5.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(candidates[row["chat_id"]], ensure_ascii=False) + "\n")
    print(f"Prepared {len(rows)} dialogues after model selection")


def main():
    parser = argparse.ArgumentParser(description="Prepare and verify out-of-fold Top-5 data for the Qwen reranker.")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--refit-top5", type=Path, nargs=2, metavar=("TRAIN_TOP5", "VAL_TOP5"))
    args = parser.parse_args()
    if args.merge:
        merge(args.directory)
    elif args.train and args.val:
        train, val = read_csv(args.train), read_csv(args.val)
        if args.refit_top5:
            prepare_refit(train, val, *args.refit_top5, args.directory)
        else:
            prepare(train, val, args.directory)
    else:
        parser.error("Provide train and val, or use --merge after scoring the folds")


if __name__ == "__main__":
    main()
