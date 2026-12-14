import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from eda import DATA_DIR
from metric import NONE, VERTICALS, evaluate, print_scores, read_csv


THOUSANDS = r"тысяч(?:а|и|у)?|тыщ(?:а|и|у)?|тыс\.?|[кk]|т\.?"
MILLIONS = r"миллион(?:а|ов)?|лям(?:а|ов)?|млн\.?|[кk]{2}|м"
CURRENCY = r"рубл(?:ей|я|ь)|руб\.?|р\.?|[₽$€]"
NUMBER = r"(?:\d{1,3}(?:[ \u00a0\u202f.,]\d{3})+|\d+)(?:[.,]\d{1,2})?"
AMOUNT = re.compile(
    rf"(?<!\w)(?:[₽$€][ \u00a0\u202f]*)?(?P<number>{NUMBER})"
    rf"(?:[^\S\r\n]*(?:(?P<millions>{MILLIONS})|(?P<thousands>{THOUSANDS})))?"
    rf"(?:[^\S\r\n]*(?:{CURRENCY}))?(?!\w)",
    re.IGNORECASE,
)
OFFER_BEFORE = re.compile(
    r"\b(?:за|до|дам|даю|предлагаю|заплачу|максимум|макс\.?|бюджет|есть|могу|готов[аы]?|"
    r"беру|возьму|заберу|куплю)\s*[:=—-]?\s*(?:\S+\s+){0,2}$",
    re.IGNORECASE,
)
OFFER_AFTER = re.compile(
    r"^\s*[,—-]?\s*(?:(?:можно|реально|готов[аы]?)\s+)?(?:заберу|возьму|беру|куплю|предлагаю|"
    r"устроит|подойд[её]т|согласны|отдадите|договоримся)\b",
    re.IGNORECASE,
)
OTHER_BEFORE = re.compile(
    r"\b(?:скидк[аиу]|доставк[аиу]|доплат[аиу]|скинете|сбросите|скинуть|доплачу|доплатить)"
    r"\s*[:=—-]?\s*(?:(?:в|на|до|за|ещ[её])\s+)?$",
    re.IGNORECASE,
)
OTHER_AFTER = re.compile(
    r"^\s*(?:(?:за|на)\s+)?(?:доставк\w*|скидк\w*|доплат\w*|%)(?!\w)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Candidate:
    text: str
    value: Decimal
    looks_like_offer: bool
    start: int = 0


def numeric_value(match):
    digits = "".join(match["number"].split())
    parts = re.split(r"[.,]", digits)
    if len(parts) > 1 and len(parts[-1]) in (1, 2):
        value = Decimal("".join(parts[:-1]) + "." + parts[-1])
    else:
        value = Decimal("".join(parts))
    if match["millions"]:
        return value * 1_000_000
    if match["thousands"]:
        return value * 1_000
    return value


def extract_candidates(messages, *, add_period_variants=False):
    for message in messages:
        if message["side"] is not False:
            continue
        text = message["text"]
        for match in AMOUNT.finditer(text):
            start, end = match.span()
            ends = [end]
            if add_period_variants and text[end - 1] == ".":
                ends.append(end - 1)

            value = numeric_value(match)
            before = text[max(0, start - 60):start]
            for candidate_end in ends:
                after = text[candidate_end:candidate_end + 60]
                bare = not before.strip(" \r\n\t!?.,") and not after.strip(" \r\n\t!?.,")
                other = OTHER_BEFORE.search(before) or OTHER_AFTER.search(after)
                offer = bare or OFFER_BEFORE.search(before) or OFFER_AFTER.search(after)
                yield Candidate(text[start:candidate_end], value, bool(offer and not other), start)


def predict(candidates):
    best = max(candidates, key=lambda candidate: candidate.value, default=None)
    return best.text if best else NONE


def evaluate_baselines(rows):
    naive, offers, oracle = {}, {}, {}
    supported = Counter()
    total = Counter()
    for row in rows:
        chat_id, target, vertical = row["chat_id"], row["target"], row["vertical"]
        candidates = list(extract_candidates(json.loads(row["payload"])))
        naive[chat_id] = predict(candidates)
        offers[chat_id] = predict(c for c in candidates if c.looks_like_offer)
        covered = target != NONE and any(candidate.text == target for candidate in candidates)
        oracle[chat_id] = target if covered else NONE
        total[vertical] += target != NONE
        supported[vertical] += covered

    print("Candidate coverage within dialogues with a target price")
    for vertical in VERTICALS:
        print(f"{vertical:<11} {supported[vertical]}/{total[vertical]}")
    print(f"Overall     {supported.total()}/{total.total()} ({supported.total() / total.total():.2%})")
    for title, predictions in (
        ("Maximum candidate", naive),
        ("Maximum candidate with offer cues", offers),
        ("Candidate oracle (uses target; upper bound)", oracle),
    ):
        print(f"\n{title}")
        print_scores(evaluate(rows, predictions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate two buyer-price heuristics against a labeled dataset.")
    parser.add_argument("reference", type=Path, nargs="?", default=DATA_DIR / "val.csv")
    args = parser.parse_args()
    evaluate_baselines(read_csv(args.reference))
