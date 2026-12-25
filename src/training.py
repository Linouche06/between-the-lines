"""Fit the original and overlap-controlled models, then score fixed predictions."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import joblib
from sklearn.metrics import f1_score

from models import context
from models.advanced import fit_spans, scores, select
from models.baseline import gated_two, last_two, position
from models.encoder import embeddings, pair_vectors
from src.evaluation import evaluate, paired_interval, pair_score
from src.preprocessing import load
from src.selection import decode, fit_lexical, fit_neural, policies, tune_spans
from src.splits import conversations, decontaminate, overlaps, unique

OUT = Path("data/processed")


def fold_one() -> dict:
    """Reproduce the binary rule on the supplied-emotion CSV, preserving repeated rows."""
    actual, predicted = [], []
    with Path("data/raw/fold1.csv").open() as file:
        for row in csv.DictReader(file):
            target, source = map(int, re.findall(r"utt_(\d+)", row["id"]))
            predicted.append(int(0 <= target - source < 2))
            actual.append(int(row["labels"]))
    return dict(rows=len(actual), positives=sum(actual), proposed=sum(predicted),
                positive_f1=f1_score(actual, predicted))


def fit(train: list, valid: list, vectors: dict, pairs: dict, cfg: dict, demo: bool) -> tuple:
    """Learn the heads from train, leaving test labels out of model selection."""
    log = {}
    model = fit_lexical(train, valid, cfg, log, demo)
    heads = fit_neural(train, valid, vectors, model["emotion"][0], cfg, log)
    ranker = context.fit_ranker(train, vectors, cfg["seed"])
    probs = context.probabilities(heads["best"], valid, vectors)
    links = context.link_scores(ranker, valid, vectors)
    model.update(heads=heads, ranker=ranker, policies=policies(valid, probs, links, cfg, log),
                 spans=fit_spans(train, False, cfg["seed"]),
                 conditioned=fit_spans(train, True, cfg["seed"]))
    tune_spans(model["conditioned"], valid, log)
    if not demo:
        model["distant"] = context.fit_distant(train, pairs, cfg["seed"])
    model["links"], model["threshold"] = model["pipeline"]
    return model, log


def rules(rows: list, labels: list) -> list:
    """Keep the same two-position rule for all emotion classifiers."""
    return [(str(y), last_two(e, y)) for e, y in zip(rows, labels, strict=True)]


def matched_rule(rows: list, probs, gate: float) -> list:
    """Keep the learned emotion and abstention policy fixed while replacing link scores."""
    return [(label, gated_two(e, label, score, gate))
            for e, label, score in zip(rows, context.labels(probs), probs.max(axis=1), strict=True)]


def predict_all(model: dict, rows: list, vectors: dict, pairs: dict, cfg: dict) -> tuple:
    """Separate validation choices, test comparisons and supplied-label diagnostics."""
    target = model["emotion"].predict([e.turns[-1][1] for e in rows])
    pred = {"last_two_rule": rules(rows, target)}
    for offset, name in enumerate(["current", "previous"]):
        pred[name] = [(str(y), position(e, y, offset)) for e, y in zip(rows, target)]
    for variant in ["pipeline", "joint", "speaker", "distance", "context"]:
        clf, threshold = model[variant]
        values = scores(clf, rows, target, variant)
        key = variant if variant in ("pipeline", "joint") else "without_" + variant
        pred[key] = [select(y, p, threshold, variant) for y, p in values]
    pred["last_two"] = [(y, ids & last_two(e, y)) for e, (y, ids) in zip(rows, pred["pipeline"])]
    gold = [e.emotion for e in rows]
    oracle = scores(model["links"], rows, gold, "pipeline")
    pred["gold_pipeline"] = [select(y, p, model["threshold"], "pipeline") for y, p in oracle]
    pred["gold_rule"] = rules(rows, gold)
    pred["gold_sources"] = [(e.emotion, set(e.evidence)) for e in rows]
    links = context.link_scores(model["ranker"], rows, vectors)
    for name, head in model["heads"].items():
        probs = context.probabilities(head, rows, vectors)
        pred[name + "_rule"] = rules(rows, context.labels(probs))
        pred[name + "_reach"] = decode(probs, links, model["policies"]["reach"])
        if name == "best":
            near, far, gate = model["policies"]["reach"]
            pred["no_abstention"] = decode(probs, links, (near, far, 0.0))
            pred["gated_rule"] = matched_rule(rows, probs, gate)
            revised = context.rerank(model["distant"], rows, pairs, links)
            pred["cross"] = decode(probs, revised, model["policies"]["reach"])
            tone = [context.polarity_scores(e, vectors, p) for e, p in zip(rows, links)]
            pred["tone"] = decode(probs, tone, model["policies"]["reach"])
            pred["pooled"] = decode(probs, links, model["policies"]["pooled"])
    shuffles = []
    for seed in range(cfg["seed"], cfg["seed"] + 5):
        probs = context.probabilities(model["heads"]["previous"], rows, vectors, seed)
        shuffled = rules(rows, context.labels(probs))
        shuffles.append(pair_score(rows, shuffled))
    return pred, shuffles


def experiment(parts: tuple, vectors: dict, pairs: dict, cfg: dict, tag: str, demo: bool = False) -> dict:
    """Evaluate one complete training protocol using a common ordered test population."""
    train, valid, test = parts
    model, log = fit(train, valid, vectors, pairs, cfg, demo)
    if tag == "clean":
        joblib.dump(model, "models/pipeline.joblib", compress=3)
    if demo:
        return {}
    predictions, shuffles = predict_all(model, test, vectors, pairs, cfg)
    result = {"sizes": [[len(conversations(r)), len(r)] for r in parts],
              "C": model["C"], "validation": log, "policies": model["policies"],
              "best": [model["heads"]["best"][k] for k in ("weight", "blend")],
              "shuffled_pair_f1": shuffles, "models": {}, "errors": {}}
    ids = overlaps(train, test)[0]
    exact = set(conversations(train).values())
    histories = conversations(test)
    clean_ids = {e.dialogue for e in unique(test)}
    groups = {"unique": clean_ids}
    if tag == "official":
        groups.update(no_overlap=set(histories)-ids,
                      no_exact={k for k, h in histories.items() if h not in exact})
        result["overlap_ids"] = sorted(ids)
    result["subsets"] = {name: {} for name in groups}
    counts, cache = {}, {}
    for name, outputs in predictions.items():
        use_new = name.endswith(("_reach", "_rule")) and name not in ("last_two_rule", "gold_rule")
        spans = model["conditioned" if use_new or name in ("pooled", "tone", "cross", "no_abstention") else "spans"]
        metrics, counts[name], errors = evaluate(test, outputs, spans, cache)
        result["models"][name] = metrics
        if name in ("pipeline", "best_reach"):
            result["errors"][name] = Counter(r["category"] for r in errors)
            (OUT / f"{tag}_{name}_errors.json").write_text(json.dumps(errors, indent=2))
        for group, allowed in groups.items():
            if name in ("pipeline", "last_two", "last_two_rule", "joint", "best_rule",
                        "best_reach", "gated_rule", "pooled", "mini_rule"):
                subset = [(e, p) for e, p in zip(test, outputs) if e.dialogue in allowed]
                subrows, subpred = zip(*subset)
                result["subsets"][group][name] = evaluate(subrows, subpred, spans, cache)[0]
        print(tag, name, round(metrics["pair_f1"], 4), flush=True)
    for key in ("gold_sources", "pipeline", "best_reach"):
        other = model["spans" if key == "best_reach" else "conditioned"]
        result["models"][key + "_alternate_span"] = evaluate(test, predictions[key], other, cache)[0]
    result["paired_95ci"] = {}
    for a, b in [("last_two_rule", "pipeline"), ("last_two_rule", "last_two"),
                 ("joint", "pipeline"), ("best_rule", "last_two_rule"),
                 ("best_reach", "best_rule"), ("best_reach", "last_two_rule"),
                 ("pooled", "best_rule"), ("cross", "best_reach"),
                 ("tone", "best_reach"), ("previous_rule", "target_rule"),
                 ("best_reach", "no_abstention"), ("best_reach", "gated_rule"),
                 ("gated_rule", "best_rule"), ("pooled", "gated_rule"),
                 ("pipeline", "without_distance"), ("pipeline", "without_speaker"),
                 ("pipeline", "without_context")]:
        result["paired_95ci"][a+" minus "+b] = paired_interval(
            counts[a], counts[b], cfg["bootstrap_samples"], cfg["seed"])
    return result


def run(config: dict, demo_only: bool = False) -> None:
    """Cache frozen vectors once and retrain every supervised head for each protocol."""
    OUT.mkdir(exist_ok=True, parents=True)
    data = tuple(load(s) for s in ("train", "valid", "test"))
    clean = decontaminate(*data)
    vectors = embeddings([e.turns[-1][1] for part in data for e in part], cache=True)
    pairs = {} if demo_only else pair_vectors([e for part in data for e in part], cache=True)
    results = {"clean": experiment(clean, vectors, pairs, config, "clean", demo_only)}
    if not demo_only:
        results["official"] = experiment(data, vectors, pairs, config, "official")
        results["fold_one"] = fold_one()
        (OUT / "results.json").write_text(json.dumps(results, indent=2))
