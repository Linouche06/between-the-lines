"""Small trainable classifiers on frozen sentence and affect representations."""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from models.encoder import LABELS
from src.preprocessing import Example, tokens


def design(rows: list, vectors: dict, tfidf, weight: float, shuffle: int | None = None):
    """Concatenate target text, its MiniLM vector and a separate previous-turn block."""
    texts = [e.turns[-1][1] for e in rows]
    blocks = [tfidf.transform(texts), np.stack([vectors[t][:384] for t in texts])]
    if weight:
        prev = np.zeros((len(rows), 384))
        ids = [i for i, e in enumerate(rows) if len(e.turns) > 1]
        for i in ids:
            prev[i] = vectors[rows[i].turns[-2][1]][:384]
        if shuffle is not None:
            prev[ids] = prev[np.random.default_rng(shuffle).permutation(ids)]
        blocks.append(weight * prev)
    return hstack(blocks, format="csr")


def fit_head(rows: list, vectors: dict, tfidf, weight: float, c: float, seed: int) -> dict:
    """Fit a class-balanced linear classifier with no fine-tuning of the encoders."""
    head = LogisticRegression(C=c, class_weight="balanced", random_state=seed,
                              solver="liblinear", max_iter=250)
    head.fit(design(rows, vectors, tfidf, weight), [e.emotion for e in rows])
    assert head.classes_.tolist() == LABELS
    return dict(head=head, tfidf=tfidf, weight=weight, blend=0.0)


def probabilities(head: dict, rows: list, vectors: dict, shuffle: int | None = None) -> np.ndarray:
    """Blend two estimates, using the mixing weight chosen on validation."""
    features = design(rows, vectors, head["tfidf"], head["weight"], shuffle)
    linear = head["head"].predict_proba(features)
    affect = np.stack([vectors[e.turns[-1][1]][384:] for e in rows])
    return (1 - head["blend"]) * linear + head["blend"] * affect


def labels(probs: np.ndarray) -> list[str]:
    """Decode columns in the fixed seven-class order."""
    return [LABELS[i] for i in probs.argmax(axis=1)]


def candidates(e: Example, vectors: dict) -> list:
    """Compare each source to the target and the intervening turns.

    The strongest competing similarity and any change in affect can revise an
    older source's score when a new message is inserted between it and the target.
    """
    x = np.stack([vectors[t] for _, t in e.turns])
    meaning, affect = x[:, :384], x[:, 384:]
    similarity = (meaning * meaning[-1]).sum(axis=1)
    words = [{m.group().lower() for m in tokens(t)} for _, t in e.turns]
    rows = []
    for i, (speaker, text) in enumerate(e.turns):
        gap = len(e.turns) - 1 - i
        overlap = len(words[i] & words[-1]) / max(1, len(words[i] | words[-1]))
        middle = meaning[i+1:-1]
        competition = max(similarity[i+1:-1], default=0)
        revision = max((middle * meaning[i]).sum(axis=1), default=0)
        shift = max(abs(affect[i+1:-1] - affect[i]).max(axis=1), default=0)
        rows.append([gap, i, speaker == e.turns[-1][0], overlap, len(words[i]),
                     '?' in text, '!' in text, len(words[-1]), similarity[i],
                     competition, revision, shift, *affect[i], *affect[-1]])
    return np.round(rows, 4).tolist()


def fit_ranker(train: list, vectors: dict, seed: int) -> HistGradientBoostingClassifier:
    """Learn link membership on emotional targets, including implicit-only negatives."""
    features, targets = [], []
    for e in train:
        if e.emotion != "neutral":
            features.extend(candidates(e, vectors))
            targets.extend(i in e.evidence for i in range(len(e.turns)))
    ranker = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                            l2_regularization=2, early_stopping=False,
                                            random_state=seed)
    return ranker.fit(features, targets)


def link_scores(model, rows: list, vectors: dict) -> list:
    """Score all source candidates in one pass and restore dialogue boundaries."""
    features = [x for e in rows for x in candidates(e, vectors)]
    scores = model.predict_proba(features)[:, 1]
    return np.split(scores, np.cumsum([len(e.turns) for e in rows])[:-1])


def choose(label: str, confidence: float, scores: np.ndarray, policy: tuple) -> set[int]:
    """Allow no link for a low-confidence emotion or insufficient evidence."""
    near, far, minimum = policy
    if label == "neutral" or confidence < minimum:
        return set()
    return {i for i, score in enumerate(scores)
            if score >= (near if i >= len(scores) - 2 else far)}


def polarity_scores(e: Example, vectors: dict, links: np.ndarray) -> np.ndarray:
    """Exploratory reranker for strongly valenced reactions, with no phrase exceptions.

    Negative signals include anger, disgust, fear and sadness. Downweight earlier
    candidates of mismatched tone, leaving the self-link unchanged.
    """
    probs = np.stack([vectors[t][384:] for _, t in e.turns])
    positive = probs[:, 3]
    negative = probs[:, [0, 1, 2, 5]].sum(axis=1)
    same = positive if positive[-1] > negative[-1] else negative
    strength = max(0.0, 2 * float(same[-1]) - 1)
    result = links.copy()
    result[:-1] += 0.6 * strength * (same[:-1] - 0.5)
    return np.clip(result, 0, 1)


def distant_features(rows: list, pairs: dict) -> tuple:
    """Combine the single-sequence pair vector with coarse position indicators."""
    from models.encoder import pair_text

    features, positions = [], []
    for j, e in enumerate(rows):
        for i, (_, text) in enumerate(e.turns[:-2]):
            gap = len(e.turns) - i - 1
            vec = pairs[pair_text(text, e.turns[-1][1])]
            features.append(np.r_[vec, gap == 2, gap == 3, gap == 4, 1/gap])
            positions.append((j, i))
    return features, positions


def fit_distant(rows: list, pairs: dict, seed: int) -> LogisticRegression:
    """Train a separate binary head only on sources at least two turns away."""
    rows = [e for e in rows if e.emotion != "neutral"]
    features, positions = distant_features(rows, pairs)
    gold = [i in rows[j].evidence for j, i in positions]
    return LogisticRegression(C=2, random_state=seed, solver="liblinear").fit(features, gold)


def rerank(model, rows: list, pairs: dict, links: list) -> list:
    """Keep local decisions fixed. Average the two estimates for each distant link."""
    features, positions = distant_features(rows, pairs)
    output = [p.copy() for p in links]
    if features:
        estimates = model.predict_proba(csr_matrix(features))[:, 1]
        if not np.isfinite(estimates).all():
            raise ValueError("Non-finite distant link estimate")
        for (j, i), score in zip(positions, estimates, strict=True):
            output[j][i] = (links[j][i] + score) / 2
    return output
