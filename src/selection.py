"""All model and threshold selection happens on validation reactions."""
from itertools import product

import numpy as np
from sklearn.metrics import f1_score

from models import context
from models.advanced import fit_links, scores, select
from models.baseline import fit_emotions
from src.evaluation import pair_score


def fit_lexical(train: list, valid: list, cfg: dict, log: dict, demo: bool) -> dict:
    """Preserve the original TF-IDF classifier and compare the same component removals."""
    texts = [e.turns[-1][1] for e in valid]
    gold = [e.emotion for e in valid]
    grid = {}
    for c in cfg["regularization_C"]:
        model = fit_emotions(train, c, cfg["seed"])
        grid[c] = f1_score(gold, model.predict(texts), average="macro")
    log["emotion"] = grid
    best = max(grid, key=grid.get)
    emotion = fit_emotions(train, best, cfg["seed"])
    predicted = emotion.predict(texts)
    models = {"emotion": emotion, "C": best}
    variants = ["pipeline", "joint"] if demo else ["pipeline", "joint", "speaker", "distance", "context"]
    for name in variants:
        model = fit_links(train, best, name, cfg["seed"])
        dev = scores(model, valid, predicted, name)
        grid = {}
        for t in cfg["joint_thresholds" if name == "joint" else "thresholds"]:
            grid[t] = pair_score(valid, [select(y, p, t, name) for y, p in dev])
        log[name] = grid
        models[name] = (model, max(grid, key=grid.get))
    return models


def fit_neural(train: list, valid: list, vectors: dict, tfidf, cfg: dict, log: dict) -> dict:
    """Select the blend for each history condition by validation emotion macro F1."""
    gold = [e.emotion for e in valid]
    choices, trials = {}, []
    for weight in cfg["previous_weights"]:
        head = context.fit_head(train, vectors, tfidf, weight, 2.0, cfg["seed"])
        for alpha in cfg["affect_weights"]:
            head["blend"] = alpha
            predicted = context.labels(context.probabilities(head, valid, vectors))
            score = f1_score(gold, predicted, average="macro")
            trials.append([weight, alpha, score])
            choices[weight, alpha] = head.copy()
    log["fusion"] = trials
    previous = max((t for t in trials if t[0] > 0), key=lambda t: t[2])
    # Compare previous and target with the same blend to isolate the feature change.
    best = max(trials, key=lambda t: t[2])
    return {"mini": choices[0, 0], "target": choices[0, previous[1]],
            "previous": choices[previous[0], previous[1]], "best": choices[best[0], best[1]]}


def decode(probs: np.ndarray, links: list, policy: tuple) -> list:
    """Apply one policy to every reaction, preserving independent multi-source decisions."""
    return [(y, context.choose(y, conf, p, policy))
            for y, conf, p in zip(context.labels(probs), probs.max(axis=1), links, strict=True)]


def policies(valid: list, probs: np.ndarray, links: list, cfg: dict, log: dict) -> dict:
    """Choose a high-F1 policy and one subject to a validation distant-recall floor."""
    far = [(j, i) for j, e in enumerate(valid) for i in e.evidence if i < len(e.turns)-2]
    trials = []
    for policy in product(cfg["near"], cfg["far"] + [2.0], cfg["abstain"]):
        pred = decode(probs, links, policy)
        hits = sum(pred[j][0] == valid[j].emotion and i in pred[j][1] for j, i in far)
        trials.append([policy, pair_score(valid, pred), hits / max(1, len(far))])
    log["policies"] = trials
    feasible = [t for t in trials if t[2] >= cfg["min_far_recall"]]
    if not feasible:
        raise ValueError("No validation policy reaches the requested distant recall")
    return {"pooled": max(trials, key=lambda t: t[1])[0],
            "reach": max(feasible, key=lambda t: t[1])[0]}


def tune_spans(model, valid: list, log: dict) -> None:
    """Choose a token threshold on annotated validation turns, isolating the span task."""
    from models.utils import word_features

    features, gold = [], []
    for e in valid:
        for i, positions in e.evidence.items():
            words = word_features(e.turns[i][1], i == len(e.turns)-1, e.turns[-1][1])
            features.extend(words)
            gold.extend(k in positions for k in range(len(words)))
    p = model.predict_proba(features)[:, 1]
    grid = {t: f1_score(gold, p >= t) for t in (0.2, 0.3, 0.4, 0.5, 0.6)}
    log["span"] = grid
    model.cutoff = max(grid, key=grid.get)
