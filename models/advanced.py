"""Compare an emotion-first pipeline with a joint emotion and link model."""
import numpy as np
from sklearn.pipeline import Pipeline

from models.utils import classifier, pair_features, word_features
from src.preprocessing import Example


def fit_links(train: list[Example], c: float, variant: str, seed: int = 42) -> Pipeline:
    """Joint labels encode both link presence and the linked emotion."""
    rows, labels = [], []
    for e in train:
        if variant != "joint" and e.emotion == "neutral":
            continue
        for i in range(len(e.turns)):
            features = pair_features(e, i, variant)
            label = "none"
            if variant == "joint":
                if i in e.evidence:
                    label = e.emotion
            else:
                features["emotion"] = e.emotion
                if i in e.evidence:
                    label = "cause"
            rows.append(features)
            labels.append(label)
    return classifier(c, seed).fit(rows, labels)


def fit_spans(train: list[Example], conditioned: bool = False, seed: int = 42) -> Pipeline:
    """Learn which tokens belong to the annotated phrase in a causal turn."""
    rows, labels = [], []
    for e in train:
        for i, gold in e.evidence.items():
            target = e.turns[-1][1] if conditioned else None
            features = word_features(e.turns[i][1], i == len(e.turns) - 1, target)
            rows.extend(features)
            labels.extend(j in gold for j in range(len(features)))
    model = classifier(1.0, seed).fit(rows, labels)
    model.conditioned = conditioned
    return model


def scores(model: Pipeline, examples: list[Example], emotions: list[str],
           variant: str) -> list[tuple[str, np.ndarray]]:
    """Batch all candidates, then recover each conversation's predictions."""
    rows = []
    for e, emotion in zip(examples, emotions, strict=True):
        for i in range(len(e.turns)):
            features = pair_features(e, i, variant)
            if variant != "joint":
                features["emotion"] = emotion
            rows.append(features)
    probabilities = model.predict_proba(rows)
    results = []
    start = 0
    for e, emotion in zip(examples, emotions):
        end = start + len(e.turns)
        block = probabilities[start:end]
        if variant == "joint":
            # Use the strongest emotional link to choose one consistent label.
            peaks = block.max(axis=0)
            peaks[model.classes_ == "none"] = -1
            emotion = model.classes_[peaks.argmax()]
            link = block[:, peaks.argmax()]
        else:
            link = block[:, list(model.classes_).index("cause")]
        results.append((emotion, link))
        start = end
    return results


def select(emotion: str, link: np.ndarray, threshold: float, variant: str) -> tuple[str, set[int]]:
    """Allow multiple causes and abstain when no link clears the threshold."""
    indices = set(np.flatnonzero(link >= threshold).tolist())
    if variant == "joint" and not indices:
        emotion = "neutral"
    if emotion == "neutral":
        indices.clear()
    return str(emotion), indices
