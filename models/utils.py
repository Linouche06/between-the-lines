"""Sparse features for cause attribution and span extraction."""
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from src.preprocessing import Example, tokens


def classifier(c: float, seed: int = 42) -> Pipeline:
    """Use a sparse logistic model that also works for multiple classes."""
    return make_pipeline(DictVectorizer(), LogisticRegression(
        C=c, solver="liblinear", random_state=seed, max_iter=200
    ))


def pair_features(e: Example, i: int, drop: str = "") -> dict:
    """Describe a candidate message in relation to the reaction."""
    author, text = e.turns[i]
    speaker, target = e.turns[-1]
    distance = len(e.turns) - 1 - i
    words = {m.group().lower() for m in tokens(text)}
    reaction = {m.group().lower() for m in tokens(target)}
    features = {"overlap": len(words & reaction) / max(1, len(words | reaction)),
                "length": min(len(words), 30) / 30}
    if drop != "speaker":
        features["same_speaker"] = author == speaker
    if drop != "distance":
        features["gap"] = str(min(distance, 5))
    if drop != "context":
        features.update({"source_" + word: 1 for word in words})
    features.update({"target_" + word: 1 for word in reaction})
    return features


def word_features(text: str, same_turn: bool, target: str | None = None) -> list[dict]:
    """Model phrase boundaries using adjacent words and relative position."""
    words = [m.group().lower() for m in tokens(text)]
    rows = []
    for i, word in enumerate(words):
        rows.append({"word": word, "previous": words[i - 1] if i else "<start>",
                     "next": words[i + 1] if i + 1 < len(words) else "<end>",
                     "self": same_turn, "position": i / len(words)})
    if target is not None:
        query = {m.group().lower() for m in tokens(target)}
        for i, row in enumerate(rows):
            row["in_target"] = words[i] in query
            row["shared_word"] = words[i] if words[i] in query else ""
            row["target_question"] = "?" in query
            row["last_token"] = i == len(words) - 1
            row["after_comma"] = "," in words[:i]
    return rows
