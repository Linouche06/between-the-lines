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
        rows = word_features(e.turns[i][1], i == len(e.turns) - 1)
        spans[i] = set(np.flatnonzero(model.predict(rows)).tolist())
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
