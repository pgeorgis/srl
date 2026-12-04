"""Decoding of the model's label scores into a valid BIO label sequence."""
from functools import lru_cache

import numpy as np

from .constants import BEGINNING_TAG, INSIDE_TAG

FORBIDDEN = -np.inf


@lru_cache
def transition_constraints(labels: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Scores (0 = allowed, -inf = forbidden) of each label at the start of a sequence and after each other label
    (rows: previous label, columns: next label). An inside label (I-x) is only allowed after B-x or I-x."""
    start = np.zeros(len(labels))
    transitions = np.zeros((len(labels), len(labels)))
    for j, label in enumerate(labels):
        prefix, _, role = label.partition("-")
        if prefix != INSIDE_TAG:
            continue
        start[j] = FORBIDDEN
        allowed_previous = {f"{BEGINNING_TAG}-{role}", label}
        for i, previous in enumerate(labels):
            if previous not in allowed_previous:
                transitions[i, j] = FORBIDDEN
    return start, transitions


def viterbi_decode(logits: np.ndarray, id2label: dict[int, str]) -> list[str]:
    """Highest-scoring valid BIO label sequence (Viterbi algorithm).

    logits: label scores of each word, shape (words, labels).
    """
    if len(logits) == 0:
        return []
    logits = np.asarray(logits, dtype=np.float64)
    labels = tuple(id2label[i] for i in range(logits.shape[1]))
    start, transitions = transition_constraints(labels)
    # Log-probabilities (log-softmax)
    log_probs = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)

    scores = start + log_probs[0]
    best_previous = []
    for word_log_probs in log_probs[1:]:
        path_scores = scores[:, None] + transitions
        best_previous.append(path_scores.argmax(axis=0))
        scores = path_scores.max(axis=0) + word_log_probs

    path = [int(scores.argmax())]
    for previous in reversed(best_previous):
        path.append(int(previous[path[-1]]))
    return [labels[i] for i in reversed(path)]
