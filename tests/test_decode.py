"""Tests of the decoding of label scores into valid BIO sequences."""
import numpy as np
import pytest

from srl.decode import viterbi_decode

LABELS = ["O", "B-A0", "I-A0", "B-A1", "I-A1"]
ID2LABEL = dict(enumerate(LABELS))


def decode(*word_scores: dict) -> list[str]:
    """Decode words given as {label: score}, with a score of 0 for all other labels."""
    return viterbi_decode(np.array([[scores.get(label, 0) for label in LABELS] for scores in word_scores]), ID2LABEL)


@pytest.mark.parametrize("word_scores, expected", [
    # valid sequence of the highest-scoring labels: unchanged
    ([{"B-A0": 5}, {"I-A0": 5}, {"O": 5}, {"B-A1": 5}], ["B-A0", "I-A0", "O", "B-A1"]),
    # inside label at the start
    ([{"I-A0": 5, "B-A0": 4}, {"I-A0": 5}], ["B-A0", "I-A0"]),
    # role changes within a span: the role with the higher total score is used for the whole span
    ([{"B-A0": 5}, {"I-A1": 5, "I-A0": 4}, {"I-A0": 5}], ["B-A0", "I-A0", "I-A0"]),
    ([{"B-A0": 5, "B-A1": 4}, {"I-A1": 5}, {"I-A1": 5}], ["B-A1", "I-A1", "I-A1"]),
    # inside label after a gap
    ([{"B-A0": 5}, {"O": 5}, {"I-A0": 5, "O": 4}], ["B-A0", "O", "O"]),
])
def test_viterbi_decode(word_scores, expected):
    assert decode(*word_scores) == expected


def test_viterbi_decode_always_returns_valid_bio():
    rng = np.random.default_rng(0)
    for _ in range(50):
        labels = viterbi_decode(rng.normal(size=(12, len(LABELS))) * 5, ID2LABEL)
        for previous, label in zip(["O"] + labels, labels):
            if label.startswith("I-"):
                assert previous[2:] == label[2:]


def test_viterbi_decode_empty():
    assert viterbi_decode(np.zeros((0, len(LABELS))), ID2LABEL) == []
