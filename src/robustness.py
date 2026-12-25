"""Independent checks on the screened protocol. Run with python -m src.robustness."""
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.model_selection import GroupKFold

from models import context
from models.advanced import fit_links, scores, select
from models.baseline import last_two
from models.encoder import embeddings
from src.evaluation import f1, pair_score, paired_interval
from src.inference import extract
from src.preprocessing import load, tokens
from src.selection import decode
from src.splits import conversations, decontaminate
from src.training import OUT, fit, matched_rule, rules


def grouped(train: list, valid: list, vectors: dict, cfg: dict) -> list:
    """Hold out whole train dialogues. Select on the separate validation split."""
    folds = []
    groups = [e.dialogue for e in train]
    for learn, hold in GroupKFold(3).split(train, groups=groups):
        parts = decontaminate([train[i] for i in learn], valid, [train[i] for i in hold])
        tr, dev, test = parts
        model, _ = fit(tr, dev, vectors, {}, cfg, demo=True)
        probs = context.probabilities(model["heads"]["best"], test, vectors)
        links = context.link_scores(model["ranker"], test, vectors)
        local = rules(test, context.labels(probs))
        policy = model["policies"]["reach"]
        gated = matched_rule(test, probs, policy[2])
        learned = decode(probs, links, policy)
        alarms = {name: sum(e.emotion == "neutral" and bool(ids)
                            for e, (_, ids) in zip(test, output, strict=True))
                  for name, output in [("both", local), ("gated_rule", gated), ("context", learned)]}
        lexical = model["emotion"].predict([e.turns[-1][1] for e in test])
        row = dict(dialogues=[len(conversations(p)) for p in parts], turns=len(test),
                   lexical=pair_score(test, rules(test, lexical)), both=pair_score(test, local),
                   gated_rule=pair_score(test, gated), neutral_alarms=alarms,
                   context=pair_score(test, learned), policy=policy)
        print(row, flush=True)
        folds.append(row)
    return folds


def link_predictions(rows: list, values: list, name: str, cutoff: float) -> list:
    """Apply the short filter after decoding the same lexical pipeline."""
    variant = "pipeline" if name == "short" else name
    predictions = []
    for e, (label, links) in zip(rows, values, strict=True):
        y, chosen = select(label, links, cutoff, variant)
        if name == "short":
            chosen &= last_two(e, y)
        predictions.append((y, chosen))
    return predictions


def lexical_grid(train: list, valid: list, test: list, model: dict, cfg: dict) -> dict:
    """Independently retune link regularization and the short-window threshold."""
    dev_labels = model["emotion"].predict([e.turns[-1][1] for e in valid])
    test_labels = model["emotion"].predict([e.turns[-1][1] for e in test])
    grids = defaultdict(list)
    for variant in ("pipeline", "joint"):
        for c in cfg["regularization_C"]:
            link = fit_links(train, c, variant, cfg["seed"])
            values = scores(link, valid, dev_labels, variant)
            names = ["pipeline", "short"] if variant == "pipeline" else ["joint"]
            for name in names:
                for t in cfg["joint_thresholds"]:
                    score = pair_score(valid, link_predictions(valid, values, name, t))
                    grids[name].append([score, c, t])
    result = {}
    for name, grid in grids.items():
        best, c, cutoff = max(grid, key=lambda row: row[0])
        variant = "pipeline" if name == "short" else name
        link = fit_links(train, c, variant, cfg["seed"])
        values = scores(link, test, test_labels, variant)
        score = pair_score(test, link_predictions(test, values, name, cutoff))
        result[name] = dict(C=c, threshold=cutoff, dev=best, test=score, grid=grid)
    return result


def distance_control(valid: list, test: list, model: dict, vectors: dict, cfg: dict) -> dict:
    """Select how many recent turns to return and when to abstain, without reading source text."""
    head = model["heads"]["best"]
    def score(rows: list, probs: np.ndarray, width: int, minimum: float) -> float:
        out = []
        for e, y, p in zip(rows, context.labels(probs), probs.max(axis=1), strict=True):
            end = len(e.turns)
            chosen = set(range(max(0, end - width), end)) if y != "neutral" and p >= minimum else set()
            out.append((y, chosen))
        return pair_score(rows, out)

    dev = context.probabilities(head, valid, vectors)
    grid = [[score(valid, dev, k, g), k, g] for k in range(1, 7) for g in cfg["abstain"]]
    best, k, gate = max(grid, key=lambda row: row[0])
    value = score(test, context.probabilities(head, test, vectors), k, gate)
    return dict(turns=k, gate=gate, dev=best, test=value, grid=grid)


def boundaries(test: list, model: dict, cfg: dict) -> dict:
    """Pair the gold-source tagger and whole-message counts by identical transcript."""
    histories = conversations(test)
    groups = defaultdict(lambda: np.zeros((2, 3), dtype=int))
    for e in test:
        predicted = extract(model["conditioned"], e, set(e.evidence))
        for i, gold in e.evidence.items():
            selected = predicted[i]
            size = len(tokens(e.turns[i][1]))
            groups[histories[e.dialogue]] += [[len(selected & gold), len(selected), len(gold)],
                                              [len(gold), size, len(gold)]]
    tagger, whole = np.stack(list(groups.values())).transpose(1, 0, 2)
    return dict(tagger=f1(*tagger.sum(axis=0)), whole=f1(*whole.sum(axis=0)),
                difference_95ci=paired_interval(tagger, whole, cfg["bootstrap_samples"], cfg["seed"]))


def run() -> None:
    """Reuse only frozen vectors and the screened model from the main run."""
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    parts = [load(k) for k in ("train", "valid", "test")]
    train, valid, test = decontaminate(*parts)
    vectors = embeddings([e.turns[-1][1] for rows in parts for e in rows], cache=True)
    model = joblib.load("models/pipeline.joblib")
    result = dict(folds=grouped(train, valid, vectors, cfg),
                  distance=distance_control(valid, test, model, vectors, cfg),
                  boundaries=boundaries(test, model, cfg),
                  lexical=lexical_grid(train, valid, test, model, cfg))
    (OUT / "robustness.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
