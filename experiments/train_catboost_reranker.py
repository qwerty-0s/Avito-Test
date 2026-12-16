import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from metric import NONE, evaluate, index_by_chat_id, print_scores, read_csv
from train_catboost import make_features


SEED = 42
FOLDS = 5
MARGIN = 2.0
BASE_FEATURES = [
    "vertical", "is_none", "rank", "large_score", "large_top_score",
    "large_gap_to_top", "large_top_gap", "candidate_count",
]
CATBOOST_FEATURES = [
    "old_score", "old_top_score", "old_gap_to_top", "old_best_in_top5",
]
FEATURE_SETS = {
    "large_features": BASE_FEATURES,
    "large_and_old_catboost": BASE_FEATURES + CATBOOST_FEATURES,
}


def load_top5(path, rows):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    index = {record["chat_id"]: record for record in records}
    if len(index) != len(records) or index.keys() != index_by_chat_id(rows, "target").keys():
        raise ValueError("Top-5 and validation chat IDs must match and be unique")
    for row in rows:
        record = index[row["chat_id"]]
        if record["target"] != row["target"]:
            raise ValueError(f"Different validation label for chat {row['chat_id']}")
        answers = [candidate["answer"] for candidate in record["candidates"]]
        if len(answers) > 5 or len(set(answers)) != len(answers) or NONE in answers:
            raise ValueError(f"Invalid Top-5 for chat {row['chat_id']}")
    return index


def score_old_catboost(rows, model_path, threads):
    model = CatBoostClassifier().load_model(str(model_path))
    features, keys = make_features(rows, add_period_variants=True)
    scores = defaultdict(dict)
    for (chat_id, answer), score in zip(keys, model.predict_proba(features, thread_count=threads)[:, 1]):
        scores[chat_id][answer] = max(score, scores[chat_id].get(answer, 0.0))
    return scores


def make_dataset(rows, top5, old_scores):
    features, targets, groups = [], [], []
    for row in rows:
        chat_id = row["chat_id"]
        candidates = top5[chat_id]["candidates"]
        options = [candidate["answer"] for candidate in candidates] + [NONE]
        target = row["target"] if row["target"] in options else NONE
        top_score = candidates[0]["score"] if candidates else float("nan")
        top_gap = top_score - candidates[1]["score"] if len(candidates) > 1 else float("nan")
        old = old_scores.get(chat_id, {})
        old_best = max(old, key=old.__getitem__, default=None)
        old_top = old.get(old_best, float("nan"))

        for i, answer in enumerate(options):
            is_none = answer == NONE
            large_score = float("nan") if is_none else candidates[i]["score"]
            old_score = old.get(answer, float("nan"))
            features.append({
                "vertical": row["vertical"],
                "is_none": int(is_none),
                "rank": 0 if is_none else i + 1,
                "large_score": large_score,
                "large_top_score": top_score,
                "large_gap_to_top": top_score - large_score,
                "large_top_gap": top_gap,
                "candidate_count": len(candidates),
                "old_score": old_score,
                "old_top_score": old_top,
                "old_gap_to_top": old_top - old_score,
                "old_best_in_top5": int(old_best in options),
            })
            targets.append(int(answer == target))
            groups.append((chat_id, answer))
    return pd.DataFrame(features), targets, groups


def split_dialogues(rows):
    strata = defaultdict(list)
    for row in rows:
        strata[row["vertical"], row["target"] != NONE].append(row["chat_id"])
    rng = random.Random(SEED)
    folds = [set() for _ in range(FOLDS)]
    for key in sorted(strata):
        rng.shuffle(strata[key])
        for i, chat_id in enumerate(strata[key]):
            folds[i % FOLDS].add(chat_id)
    return folds


def make_pool(features, targets, groups, columns, indices):
    return Pool(
        features.iloc[indices][columns],
        label=[targets[i] for i in indices],
        group_id=[groups[i][0] for i in indices],
        cat_features=["vertical"],
    )


def new_ranker(threads, seed=SEED):
    return CatBoostRanker(
        loss_function="PairLogit", iterations=350, depth=5, learning_rate=0.05,
        random_seed=seed, thread_count=threads, verbose=False, allow_writing_files=False,
    )


def best_answers(scores, options):
    ranked = {}
    for (chat_id, answer), score in zip(options, scores, strict=True):
        if chat_id not in ranked or score > ranked[chat_id][1]:
            ranked[chat_id] = (answer, score)
    return {chat_id: answer for chat_id, (answer, _) in ranked.items()}


def run_cv(features, targets, groups, folds, columns, threads, seeds):
    predicted, unanimous = {}, {}
    for fold_number, ids in enumerate(folds, 1):
        train = [i for i, (chat_id, _) in enumerate(groups) if chat_id not in ids]
        valid = [i for i, (chat_id, _) in enumerate(groups) if chat_id in ids]
        pool = make_pool(features, targets, groups, columns, train)
        validation = features.iloc[valid][columns]
        options = [groups[i] for i in valid]
        scores_by_seed = []
        for seed in seeds:
            model = new_ranker(threads, seed)
            model.fit(pool)
            scores_by_seed.append(model.predict(validation, thread_count=threads))
        answers = best_answers(np.mean(scores_by_seed, axis=0), options)
        by_seed = [best_answers(scores, options) for scores in scores_by_seed]
        if answers.keys() != ids or answers.keys() & predicted.keys():
            raise RuntimeError("Validation fold is incomplete or overlaps an earlier fold")
        predicted.update(answers)
        unanimous.update(
            (chat_id, answer) for chat_id, answer in answers.items()
            if all(prediction[chat_id] == answer for prediction in by_seed)
        )
        print(f"  Fold {fold_number}/{len(folds)} complete", flush=True)
    return predicted, unanimous


def guard_close_choices(large, top5, reranked):
    result = large.copy()
    for chat_id, answer in reranked.items():
        candidates = top5[chat_id]["candidates"]
        if large[chat_id] != NONE and len(candidates) > 1:
            gap = candidates[0]["score"] - candidates[1]["score"]
            if gap <= MARGIN:
                result[chat_id] = answer
    return result


def write_predictions(path, rows, predictions):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((row["chat_id"], predictions[row["chat_id"]]) for row in rows)


def main():
    parser = argparse.ArgumentParser(description="Train and cross-validate CatBoost over ruRoBERTa Top-5.")
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--top5", type=Path, required=True)
    parser.add_argument("--old-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    parser.add_argument("--variant", choices=FEATURE_SETS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive number of CPU threads")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use different seeds for the ensemble")

    rows = read_csv(args.val)
    top5 = load_top5(args.top5, rows)
    old_scores = score_old_catboost(rows, args.old_model, args.threads)
    features, targets, groups = make_dataset(rows, top5, old_scores)
    folds = split_dialogues(rows)
    large = {chat_id: record["published_answer"] for chat_id, record in top5.items()}
    results = {"large": large}
    versions = [args.variant] if args.variant else list(FEATURE_SETS)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} dialogues and {len(features)} options, fold sizes: {list(map(len, folds))}", flush=True)
    for version in versions:
        columns = FEATURE_SETS[version]
        print(f"Cross-validating {version} with seeds {args.seeds}", flush=True)
        oof, unanimous = run_cv(features, targets, groups, folds, columns, args.threads, args.seeds)
        results[version] = oof
        results[f"{version}_close_only"] = guard_close_choices(large, top5, oof)
        if len(args.seeds) > 1:
            results[f"{version}_close_unanimous"] = guard_close_choices(large, top5, unanimous)
        pool = make_pool(features, targets, groups, columns, list(range(len(groups))))
        for seed in args.seeds:
            model = new_ranker(args.threads, seed)
            model.fit(pool)
            suffix = "" if len(args.seeds) == 1 else f"_seed_{seed}"
            model.save_model(str(args.output_dir / f"{version}{suffix}.cbm"))

    summary = {}
    for name, predictions in results.items():
        scores = evaluate(rows, predictions)
        print(f"\n{name}")
        print_scores(scores)
        corrected = sum(
            large[r["chat_id"]] != r["target"] and predictions[r["chat_id"]] == r["target"] for r in rows
        )
        broken = sum(
            large[r["chat_id"]] == r["target"] and predictions[r["chat_id"]] != r["target"] for r in rows
        )
        summary[name] = {
            "macro_f1": sum(score.f1 for score in scores.values()) / len(scores),
            "verticals": {name: score.f1 for name, score in scores.items()},
            "corrected": corrected, "broken": broken,
        }
        write_predictions(args.output_dir / f"{name}_predictions.csv", rows, predictions)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
