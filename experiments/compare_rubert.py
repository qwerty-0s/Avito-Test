import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier

from baseline import extract_candidates
from eda import DATA_DIR
from metric import NONE, evaluate, index_by_chat_id, print_scores, read_csv
from train_catboost import MODEL_PATH, best_candidates, make_features


def main():
    parser = argparse.ArgumentParser(description="Compare RuBERT and CatBoost on the same validation dialogues.")
    parser.add_argument("rubert_predictions", type=Path)
    parser.add_argument("--val", type=Path, default=DATA_DIR / "val.csv")
    parser.add_argument("--catboost-model", type=Path, default=MODEL_PATH.with_stem("catboost_price_boundaries"))
    args = parser.parse_args()

    rows = read_csv(args.val)
    rubert = index_by_chat_id(read_csv(args.rubert_predictions), "target_price")
    rubert_scores = evaluate(rows, rubert)
    model = CatBoostClassifier().load_model(str(args.catboost_model))
    features, keys = make_features(rows, add_period_variants=True)
    best = best_candidates(model, features, keys)
    threshold = model.get_probability_threshold()
    catboost = {row["chat_id"]: NONE for row in rows}
    catboost.update({chat_id: answer for chat_id, (answer, p) in best.items() if p >= threshold})
    print("CatBoost")
    print_scores(evaluate(rows, catboost))
    print("\nRuBERT")
    print_scores(rubert_scores)

    rubert_only = catboost_only = misses = recovered = 0
    for row in rows:
        chat_id, target = row["chat_id"], row["target"]
        if target == NONE:
            continue
        rubert_only += rubert[chat_id] == target and catboost[chat_id] != target
        catboost_only += catboost[chat_id] == target and rubert[chat_id] != target
        candidates = extract_candidates(json.loads(row["payload"]), add_period_variants=True)
        if all(candidate.text != target for candidate in candidates):
            misses += 1
            recovered += rubert[chat_id] == target
    print(f"Only RuBERT exact: {rubert_only}. Only CatBoost exact: {catboost_only}.")
    print(f"RuBERT exact on {recovered}/{misses} dialogues where the CatBoost extractor missed the target.")
    for name, predictions in (("CatBoost", catboost), ("RuBERT", rubert)):
        extra = sum(row["target"] == NONE and predictions[row["chat_id"]] != NONE for row in rows)
        print(f"{name} false prices on NONE: {extra}")


if __name__ == "__main__":
    main()
