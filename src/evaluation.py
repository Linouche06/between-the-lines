"""Evaluate predictions on all reactions, including neutral ones."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.inference import extract
from src.preprocessing import Example

Prediction = tuple[str, set[int]]


def f1(hits: int, predicted: int, actual: int) -> float:
    """Compute micro F1 from counts."""
    return 2 * hits / max(1, predicted + actual)


def pair_score(examples: list[Example], predictions: list[Prediction]) -> float:
    """Require both the correct emotion and the correct cause turn."""
    hits = sum(len(indices & e.evidence.keys()) for e, (label, indices)
               in zip(examples, predictions, strict=True) if label == e.emotion)
    return f1(hits, sum(len(p[1]) for p in predictions), sum(len(e.evidence) for e in examples))


def evaluate(examples: list[Example], predictions: list[Prediction],
             spans: Pipeline) -> tuple[dict, np.ndarray, list[dict]]:
    """Count links, token matches, distance-specific recall and case-level errors."""
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    errors = []
    by_gap = np.zeros((3, 2), dtype=int)
    weighted = np.zeros(3)
    hits = token_hits = tokens_out = tokens_gold = 0
    for e, (label, indices) in zip(examples, predictions, strict=True):
        gold = set(e.evidence)
        common = gold & indices
        # Give distant links extra weight, capped at three per link.
        for column, group in enumerate([common, indices, gold]):
            weighted[column] += sum(min(3, len(e.turns) - i) for i in group)
        hits += len(common)
        counts[e.dialogue] += [len(common) if label == e.emotion else 0, len(indices), len(gold)]
        for i in gold:
            gap = min(2, len(e.turns) - 1 - i)
            by_gap[gap] += [int(i in indices), 1]
        predicted = extract(spans, e, indices)
        tokens_out += sum(map(len, predicted.values()))
        tokens_gold += sum(map(len, e.evidence.values()))
        token_hits += sum(len(predicted[i] & e.evidence[i]) for i in common)
        if label != e.emotion:
            category = "wrong emotion"
        elif indices - gold and gold - indices:
            category = "misplaced evidence"
        elif gold - indices:
            category = "missing evidence"
        elif indices - gold:
            category = "extra evidence"
        elif predicted != e.evidence:
            category = "span boundary"
        else:
            continue
        errors.append(dict(dialogue=e.dialogue, turn=len(e.turns), category=category,
                           gold=e.emotion, predicted=label, gold_turns=sorted(i+1 for i in gold),
                           predicted_turns=sorted(i+1 for i in indices)))
    matrix = np.array(list(counts.values()))
    _, total_predicted, total_gold = matrix.sum(axis=0)
    metrics = {
        "emotion_macro_f1": f1_score([e.emotion for e in examples],
                                     [p[0] for p in predictions], average="macro"),
        "cause_f1": f1(hits, total_predicted, total_gold),
        "distance_weighted_f1": f1(*weighted),
        "pair_f1": pair_score(examples, predictions),
        "token_f1": f1(token_hits, tokens_out, tokens_gold),
    }
    for name, (found, total) in zip(["same", "previous", "earlier"], by_gap):
        metrics["recall_" + name] = found / max(1, total)
    return metrics, matrix, errors


def paired_interval(a: np.ndarray, b: np.ndarray, samples: int, seed: int) -> list[float]:
    """Resample whole dialogues together for a 95% interval on pair F1 differences."""
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(samples):
        ids = rng.integers(len(a), size=len(a))
        differences.append(f1(*a[ids].sum(axis=0)) - f1(*b[ids].sum(axis=0)))
    return np.percentile(differences, [2.5, 97.5]).tolist()
