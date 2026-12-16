import argparse
import json
from collections import defaultdict
from pathlib import Path

from metric import evaluate, index_by_chat_id, read_csv


def score_groups(rows, predictions):
    index = index_by_chat_id(rows, "target")
    if not index.keys() <= predictions.keys():
        raise ValueError(f"{len(index.keys() - predictions.keys())} audit dialogues have no prediction")
    groups = defaultdict(list)
    for row in rows:
        groups[row["sample_group"]].append(row)
    result = {}
    for name, group in groups.items():
        answers = {row["chat_id"]: predictions[row["chat_id"]] for row in group}
        scores = evaluate(group, answers)
        present = {row["vertical"] for row in group}
        result[name] = {
            "rows": len(group),
            "exact_dialogues": sum(answers[row["chat_id"]] == row["target"] for row in group),
            "ambiguous": sum(bool(row.get("annotation_note")) for row in group),
            "verticals": {
                vertical: {
                    "exact": score.exact,
                    "predicted_prices": score.predicted,
                    "annotated_prices": score.expected,
                    "f1": score.f1 if score.expected else None,
                }
                for vertical, score in scores.items() if vertical in present
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Score predictions against independent local audit annotations.")
    parser.add_argument("audit", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    rows = read_csv(args.audit)
    predictions = index_by_chat_id(read_csv(args.predictions), "target_price")
    print(json.dumps(score_groups(rows, predictions), indent=2))


if __name__ == "__main__":
    main()
