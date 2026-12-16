import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from metric import NONE, index_by_chat_id, read_csv, save_predictions


HEADER = ["chat_id", "target_price"]


def load_predictions(path, expected_ids):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != HEADER:
            raise ValueError(f"{path}: expected CSV header {','.join(HEADER)}")
        rows = list(reader)
    if any(row.keys() != set(HEADER) or not (row["target_price"] or "").strip() for row in rows):
        raise ValueError(f"{path}: invalid or empty field")
    predictions = index_by_chat_id(rows, "target_price")
    if predictions.keys() != expected_ids:
        missing = expected_ids - predictions.keys()
        extra = predictions.keys() - expected_ids
        raise ValueError(f"{path}: {len(missing)} missing IDs and {len(extra)} unexpected IDs")
    return predictions


def combine_predictions(rows, large, qwen4=None, qwen8=None):
    answers = {}
    overrides = 0
    invalid = 0
    for row in rows:
        chat_id = row["chat_id"]
        answer = large[chat_id]
        if qwen4 is not None and qwen4[chat_id] == qwen8[chat_id]:
            answer = qwen4[chat_id]
            overrides += answer != large[chat_id]
        if answer != NONE:
            messages = json.loads(row["payload"])
            if not any(message["side"] is False and answer in message["text"] for message in messages):
                answer = NONE
                invalid += 1
        answers[chat_id] = answer
    return answers, overrides, invalid


def write_answer(path, answers):
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "answer.csv"
        save_predictions(temporary, answers)
        temporary.chmod(0o600)
        if load_predictions(temporary, answers.keys()) != answers:
            raise RuntimeError("Written CSV does not match the predictions")
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Combine ruRoBERTa and Qwen predictions into a Stepik answer.csv.")
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--large", type=Path, required=True, help="ruRoBERTa predictions")
    parser.add_argument("--qwen4", type=Path, help="Qwen3-4B predictions")
    parser.add_argument("--qwen8", type=Path, help="Qwen3-8B predictions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.qwen4 is None) != (args.qwen8 is None):
        parser.error("Provide both Qwen prediction files to enable the ensemble.")

    rows = read_csv(args.test)
    expected_ids = index_by_chat_id(rows, "payload").keys()
    large = load_predictions(args.large, expected_ids)
    qwen4 = load_predictions(args.qwen4, expected_ids) if args.qwen4 else None
    qwen8 = load_predictions(args.qwen8, expected_ids) if args.qwen8 else None
    answers, overrides, invalid = combine_predictions(rows, large, qwen4, qwen8)
    write_answer(args.output, answers)
    prices = sum(answer != NONE for answer in answers.values())
    print(f"{args.output}: {len(answers)} rows, {prices} price strings, {overrides} overrides, {invalid} invalid spans")


if __name__ == "__main__":
    main()
