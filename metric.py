import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


@dataclass
class Score:
    predicted: int = 0
    expected: int = 0
    exact: int = 0

    @property
    def f1(self):
        total = self.predicted + self.expected
        return 2 * self.exact / total if total else 0.0


def index_by_chat_id(rows, field):
    indexed = {}
    for row in rows:
        chat_id = row["chat_id"]
        if not chat_id or chat_id in indexed:
            raise ValueError(f"Missing or duplicate chat_id: {chat_id!r}")
        if not row[field]:
            raise ValueError(f"Missing {field} for chat_id {chat_id!r}")
        indexed[chat_id] = row[field]
    return indexed


def evaluate(reference_rows, predictions):
    references = index_by_chat_id(reference_rows, "target")
    missing = references.keys() - predictions.keys()
    extra = predictions.keys() - references.keys()
    if missing or extra:
        raise ValueError(f"Prediction IDs do not match: {len(missing)} missing, {len(extra)} extra")

    scores = {vertical: Score() for vertical in VERTICALS}
    for row in reference_rows:
        chat_id = row["chat_id"]
        expected = references[chat_id]
        predicted = predictions[chat_id]
        if not predicted:
            raise ValueError(f"Empty prediction for chat_id {chat_id!r}")
        score = scores[row["vertical"]]
        score.predicted += predicted != NONE
        score.expected += expected != NONE
        score.exact += predicted != NONE and predicted == expected
    return scores


def macro_f1(scores):
    return sum(score.f1 for score in scores.values()) / len(scores)


def save_predictions(path, predictions, column="target_price"):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", column])
        writer.writerows(predictions.items())


def print_scores(scores):
    print(f"{'Vertical':<11} {'Exact':>7} {'Predicted':>10} {'Expected':>9} {'F1':>8}")
    for vertical, score in scores.items():
        print(f"{vertical:<11} {score.exact:>7} {score.predicted:>10} {score.expected:>9} {score.f1:>8.4f}")
    print(f"Macro-F1: {macro_f1(scores):.4f}")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score price predictions with the Stepik metric.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print_scores(evaluate(read_csv(args.reference), index_by_chat_id(read_csv(args.predictions), "target_price")))
