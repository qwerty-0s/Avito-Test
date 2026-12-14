import argparse
import json
import re
from collections import defaultdict
from math import log1p
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

from baseline import OTHER_AFTER, OTHER_BEFORE, extract_candidates
from eda import DATA_DIR
from metric import NONE, evaluate, print_scores, read_csv


MODEL_PATH = Path(__file__).with_name("catboost_price.cbm")
WORDS = re.compile(r"[^\W\d_]+")
CAT_COLUMNS = ["vertical", "amount_format", "word_before", "word_after"]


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


def make_features(dialogues, *, add_period_variants=False):
    features, keys = [], []
    for row in dialogues:
        messages = json.loads(row["payload"])
        occurrences = [
            (position, message["text"], candidate)
            for position, message in enumerate(messages)
            for candidate in extract_candidates([message], add_period_variants=add_period_variants)
        ]
        max_amount = max((candidate.value for _, _, candidate in occurrences), default=0)
        candidate_count = len({(position, candidate.start) for position, _, candidate in occurrences})
        for position, message, candidate in occurrences:
            start = candidate.start
            end = start + len(candidate.text)
            before = message[max(0, start - 60):start].lower()
            after = message[end:end + 60].lower()
            words_before = WORDS.findall(before)
            words_after = WORDS.findall(after)

            features.append({
                "vertical": row["vertical"],
                "amount_format": re.sub(r"\d+", "0", " ".join(candidate.text.lower().split())),
                "word_before": words_before[-1] if words_before else "",
                "word_after": words_after[0] if words_after else "",
                "amount_log": log1p(candidate.value),
                "is_max_amount": int(candidate.value == max_amount),
                "looks_like_offer": int(candidate.looks_like_offer),
                "other_payment": int(bool(OTHER_BEFORE.search(before) or OTHER_AFTER.search(after))),
                "candidate_count": candidate_count,
                "message_count": len(messages),
                "message_position": position / max(1, len(messages) - 1),
                "message_length": len(message),
                "chars_before": start,
                "chars_after": len(message) - end,
            })
            keys.append((row["chat_id"], candidate.text))
    return pd.DataFrame(features), keys


def best_candidates(model, features, keys):
    probabilities = model.predict_proba(features)[:, 1]
    best = {}
    for (chat_id, text), probability in zip(keys, probabilities):
        if chat_id not in best or probability > best[chat_id][1]:
            best[chat_id] = (text, probability)
    return best


def score_at_threshold(val, best, threshold):
    predictions = {row["chat_id"]: NONE for row in val}
    predictions.update({chat_id: text for chat_id, (text, p) in best.items() if p >= threshold})
    return evaluate(val, predictions)


def main():
    parser = argparse.ArgumentParser(description="Train CatBoost to select a price for each dialogue.")
    parser.add_argument("--add-period-variants", action="store_true", help="Also consider prices without the final dot.")
    args = parser.parse_args()
    model_path = MODEL_PATH.with_stem("catboost_price_boundaries") if args.add_period_variants else MODEL_PATH

    train = read_csv(DATA_DIR / "train.csv")
    val = read_csv(DATA_DIR / "val.csv")
    train = clean_train(train, val)

    x_train, train_keys = make_features(train, add_period_variants=args.add_period_variants)
    x_val, val_keys = make_features(val, add_period_variants=args.add_period_variants)
    targets = {row["chat_id"]: row["target"] for row in train}
    y_train = [int(text == targets[chat_id]) for chat_id, text in train_keys]
    print(f"Train: {len(train)} dialogues, {len(y_train)} candidates, {sum(y_train)} positives")
    val_prices = {(row["chat_id"], row["target"]) for row in val if row["target"] != NONE}
    covered = len(val_prices.intersection(val_keys))
    print(f"Validation coverage: {covered}/{len(val_prices)} ({covered / len(val_prices):.2%})")

    model = CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.1,
        loss_function="Logloss",
        cat_features=CAT_COLUMNS,
        random_seed=42,
        thread_count=4,
        verbose=100,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train)

    best = best_candidates(model, x_val, val_keys)
    thresholds = [step / 100 for step in range(10, 91, 5)]
    scores = {threshold: score_at_threshold(val, best, threshold) for threshold in thresholds}
    threshold = max(scores, key=lambda t: sum(score.f1 for score in scores[t].values()))
    print("\nDefault threshold: 0.50")
    print_scores(scores[0.5])
    print(f"\nBest validation threshold: {threshold:.2f}")
    print_scores(scores[threshold])

    model.set_probability_threshold(threshold)
    model.save_model(str(model_path))
    print(f"Saved: {model_path}")


if __name__ == "__main__":
    main()
