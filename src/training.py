"""Choose settings using validation data and compare on the held-out split."""
import json
from collections import Counter
from pathlib import Path

import joblib
from sklearn.metrics import f1_score

from models.advanced import fit_links, fit_spans, scores, select
from models.baseline import fit_emotions, position
from src.evaluation import evaluate, pair_score, paired_interval
from src.preprocessing import load


def run(config: dict, demo_only: bool = False) -> None:
    """Save the fitted pipeline and, for a full run, the experiment results."""
    train, valid = load("train"), load("valid")
    output = Path("data/processed")
    output.mkdir(exist_ok=True, parents=True)
    validation = {}
    for c in config["regularization_C"]:
        model = fit_emotions(train, c)
        labels = model.predict([e.turns[-1][1] for e in valid])
        validation[c] = f1_score([e.emotion for e in valid], labels, average="macro")
    best_c = max(validation, key=validation.get)
    emotion = fit_emotions(train, best_c)
    spans = fit_spans(train)
    valid_labels = emotion.predict([e.turns[-1][1] for e in valid])
    results = {"validation_macro_f1": validation, "C": best_c, "thresholds": {}, "models": {}}
    predictions = {}
    if not demo_only:
        test = load("test")
        labels = emotion.predict([e.turns[-1][1] for e in test])
        for offset, name in enumerate(["current", "previous"]):
            predictions[name] = [(str(y), position(e, y, offset)) for e, y in zip(test, labels)]

    for variant in ["pipeline", "joint", "speaker", "distance", "context"]:
        links = fit_links(train, best_c, variant)
        dev = scores(links, valid, valid_labels, variant)
        grid = {}
        for threshold in config["thresholds"]:
            pairs = [select(y, p, threshold, variant) for y, p in dev]
            grid[threshold] = pair_score(valid, pairs)
        threshold = max(grid, key=grid.get)
        key = variant if variant in ("pipeline", "joint") else "without_" + variant
        results["thresholds"][key] = threshold
        if variant == "pipeline":
            bundle = dict(emotion=emotion, spans=spans, links=links, threshold=threshold)
            joblib.dump(bundle, "models/pipeline.joblib", compress=3)
            if demo_only:
                return
        values = scores(links, test, labels, variant)
        predictions[key] = [select(y, p, threshold, variant) for y, p in values]
        if variant == "pipeline":
            predictions["last_two"] = [
                (y, {i for i in indices if i >= len(e.turns) - 2})
                for e, (y, indices) in zip(test, predictions[key])
            ]

    counts = {}
    for name, pairs in predictions.items():
        metrics, counts[name], errors = evaluate(test, pairs, spans)
        results["models"][name] = metrics
        print(name, "pair F1", round(metrics["pair_f1"], 4))
        if name == "pipeline":
            results["errors"] = Counter(row["category"] for row in errors)
            (output / "errors.json").write_text(json.dumps(errors, indent=2))
    results["pipeline_minus_other_95ci"] = {
        name: paired_interval(counts["pipeline"], matrix, config["bootstrap_samples"], config["seed"])
        for name, matrix in counts.items() if name != "pipeline"
    }
    (output / "results.json").write_text(json.dumps(results, indent=2))
