"""Shared prediction code for experiments and the demo."""
import numpy as np
from sklearn.pipeline import Pipeline

from models.advanced import scores, select
from models.utils import word_features
from src.preprocessing import Example, Turn


def extract(model: Pipeline, e: Example, indices: set[int]) -> dict[int, set[int]]:
    """Return one set of highlighted token positions per selected message."""
    spans = {}
    for i in sorted(indices):
        target = e.turns[-1][1] if getattr(model, "conditioned", False) else None
        rows = word_features(e.turns[i][1], i == len(e.turns) - 1, target)
        if hasattr(model, "cutoff"):
            selected = model.predict_proba(rows)[:, 1] >= model.cutoff
        else:
            selected = model.predict(rows)
        spans[i] = set(np.flatnonzero(selected).tolist())
    return spans


def predict(bundle: dict, turns: list[Turn]) -> dict:
    """Predict a reaction and its likely evidence without gold labels."""
    example = Example("demo", turns)
    model = bundle["emotion"]
    probabilities = model.predict_proba([turns[-1][1]])[0]
    label = model.classes_[probabilities.argmax()]
    emotion, links = scores(bundle["links"], [example], [label], "pipeline")[0]
    emotion, chosen = select(emotion, links, bundle["threshold"], "pipeline")
    return {"emotion": emotion, "confidence": float(probabilities.max()),
            "links": links, "spans": extract(bundle["spans"], example, chosen)}


def compare(bundle: dict, turns: list[Turn], offset: float = 0.0) -> dict:
    """Run the same clean models used in the benchmark. No gold input is accepted."""
    from models import context
    from models.baseline import gated_two, last_two
    from models.encoder import embeddings

    e = Example("live", turns)
    vectors = embeddings([text for _, text in turns])
    probs = context.probabilities(bundle["heads"]["best"], [e], vectors)
    label, confidence = context.labels(probs)[0], float(probs.max())
    links = context.link_scores(bundle["ranker"], [e], vectors)[0]
    results = {}
    for name, values in [("Context", links), ("Tone check", context.polarity_scores(e, vectors, links))]:
        near, far, minimum = bundle["policies"]["reach"]
        policy = (near + offset, far + offset, minimum)
        chosen = context.choose(label, confidence, values, policy)
        results[name] = dict(emotion=label, confidence=confidence, links=values,
                             spans=extract(bundle["conditioned"], e, chosen))
    results["Both turns"] = dict(emotion=label, confidence=confidence, links=None,
                                 spans=extract(bundle["conditioned"], e, last_two(e, label)))
    local = gated_two(e, label, confidence, minimum)
    results["Gated rule"] = dict(emotion=label, confidence=confidence, links=None,
                                 spans=extract(bundle["conditioned"], e, local))
    results["Pipeline"] = predict(bundle, turns)
    joint, cutoff = bundle["joint"]
    mood, values = scores(joint, [e], [label], "joint")[0]
    mood, ids = select(mood, values, cutoff, "joint")
    results["Joint"] = dict(emotion=mood, confidence=None, links=values,
                            spans=extract(bundle["spans"], e, ids))
    return results
