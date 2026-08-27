from __future__ import annotations

import re


_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    return normalized.split() if normalized else []


def levenshtein_distance(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)

    dp = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, token_b in enumerate(b, start=1):
            current = dp[j]
            cost = 0 if token_a == token_b else 1
            dp[j] = min(
                dp[j] + 1,
                dp[j - 1] + 1,
                prev + cost,
            )
            prev = current
    return dp[-1]


def wer(ground_truth: str, hypothesis: str) -> float:
    truth_tokens = tokenize(ground_truth)
    hypo_tokens = tokenize(hypothesis)
    if not truth_tokens:
        return 0.0 if not hypo_tokens else 1.0
    return levenshtein_distance(truth_tokens, hypo_tokens) / len(truth_tokens)


def cer(ground_truth: str, hypothesis: str) -> float:
    truth_chars = list(normalize_text(ground_truth).replace(" ", ""))
    hypo_chars = list(normalize_text(hypothesis).replace(" ", ""))
    if not truth_chars:
        return 0.0 if not hypo_chars else 1.0
    return levenshtein_distance(truth_chars, hypo_chars) / len(truth_chars)


def accuracy_from_wer(wer_value: float) -> float:
    return max(0.0, 1.0 - wer_value)


def realtime_factor(total_processing_time_ms: float, audio_duration_seconds: float | None) -> float:
    if not audio_duration_seconds or audio_duration_seconds <= 0:
        return 0.0
    return (total_processing_time_ms / 1000.0) / audio_duration_seconds
