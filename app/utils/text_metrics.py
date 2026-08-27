from __future__ import annotations

import re
from collections import Counter


_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def exact_match(expected: str, predicted: str) -> float:
    return float(normalize_text(expected) == normalize_text(predicted))


def token_f1(expected: str, predicted: str) -> float:
    expected_tokens = normalize_text(expected).split()
    predicted_tokens = normalize_text(predicted).split()

    if not expected_tokens and not predicted_tokens:
        return 1.0
    if not expected_tokens or not predicted_tokens:
        return 0.0

    expected_counter = Counter(expected_tokens)
    predicted_counter = Counter(predicted_tokens)
    common = sum((expected_counter & predicted_counter).values())
    if common == 0:
        return 0.0

    precision = common / len(predicted_tokens)
    recall = common / len(expected_tokens)
    return 2 * precision * recall / (precision + recall)
