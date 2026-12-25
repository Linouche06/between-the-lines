"""Position controls for lexical and neural emotion classifiers."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from src.preprocessing import Example


def fit_emotions(train: list[Example], c: float, seed: int = 42) -> Pipeline:
    """Learn seven emotion classes from the target message alone."""
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=c, class_weight="balanced", solver="liblinear", random_state=seed),
    )
    return model.fit([e.turns[-1][1] for e in train], [e.emotion for e in train])


def position(example: Example, emotion: str, offset: int) -> set[int]:
    """Choose the current or previous turn for a predicted emotional reaction."""
    index = len(example.turns) - 1 - offset
    if emotion == "neutral" or index < 0:
        return set()
    return {index}


def last_two(example: Example, emotion: str) -> set[int]:
    """Select both available local candidates without training a link classifier."""
    return position(example, emotion, 0) | position(example, emotion, 1)


def gated_two(example: Example, emotion: str, confidence: float, gate: float) -> set[int]:
    """Use the same inclusive emotion cutoff as Context before selecting local links."""
    return last_two(example, emotion) if confidence >= gate else set()
