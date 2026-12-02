import pytest

pytest.importorskip("seqeval")

from srl.constants import NULL_SRL_TAG
from srl.metrics import (extract_spans, head_metrics, ignore_predicate,
                         srl_metrics)
from tests import GOLD_EXAMPLES


def test_ignore_predicate():
    assert ignore_predicate(["B-A0", "B-V", "B-A1"]) == ["B-A0", "O", "B-A1"]


def test_predicate_is_not_scored_as_argument():
    gold = [["B-A0", "I-A0", "B-V", "B-A1", "O"]]
    # the predicate is wrong, but it is not an argument: all argument spans are right
    pred = [["B-A0", "I-A0", "O", "B-A1", "O"]]
    metrics = srl_metrics(gold, pred)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1.0
    assert metrics["accuracy"] == 1.0


def test_argument_spans_must_match_exactly():
    gold = [["B-A0", "I-A0", "B-V", "B-A1", "O"]]
    pred = [["B-A0", "O", "B-V", "B-A1", "O"]]  # A0 span too short: wrong; A1 right
    metrics = srl_metrics(gold, pred)
    assert metrics["precision"] == metrics["recall"] == 0.5
    assert metrics["accuracy"] == pytest.approx(4 / 5)


def test_word_level_counts_each_argument_once():
    gold = [["B-A0", "I-A0", "B-V", "B-AM-DIS", "B-A1", "O"]]
    metrics = srl_metrics(gold, gold, per_role=True)
    assert metrics["f1"] == 1.0
    assert {role: scores["support"] for role, scores in metrics["roles"].items()} == {"A0": 1, "AM-DIS": 1, "A1": 1}


def test_empty_predictions_score_zero():
    gold = [["B-A0", "B-V", "B-A1"]]
    pred = [["O", "B-V", "O"]]
    metrics = srl_metrics(gold, pred)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.0


# Head-based scores
# "Das ist seit nunmehr 20 Stunden noch nicht passiert .": gold A1 "Das", AM-TMP "Stunden" (an original partial span
# of "seit nunmehr 20 Stunden"), AM-NEG "nicht"
STUNDEN = GOLD_EXAMPLES["das_ist_seit_20_stunden_passiert"]
STUNDEN_GOLD_ARGS = [{"role": "A1", "head": 0}, {"role": "AM-TMP", "head": 5}, {"role": "AM-NEG", "head": 7}]


def stunden_labels(am_tmp: tuple[int, int], role: str = "AM-TMP") -> list[str]:
    """The gold labels, with the AM-TMP replaced by the given span (first, last word) and role."""
    labels = [NULL_SRL_TAG if label.endswith("-AM-TMP") else label for label in STUNDEN.labels(STUNDEN.pred_idx)]
    start, end = am_tmp
    labels[start] = f"B-{role}"
    for i in range(start + 1, end + 1):
        labels[i] = f"I-{role}"
    return labels


def test_stunden_gold_labels():
    assert stunden_labels((5, 5)) == STUNDEN.labels(STUNDEN.pred_idx)


@pytest.mark.parametrize("am_tmp, role, correct", [
    ((4, 5), "AM-TMP", True),  # current model: "20 Stunden"
    ((2, 5), "AM-TMP", True),  # a subtree model: "seit nunmehr 20 Stunden"
    ((5, 5), "AM-TMP", True),  # the original gold span: "Stunden"
    ((2, 5), "A1", False),  # the right span with the wrong role
])
def test_head_metrics_walkthrough(am_tmp, role, correct):
    metrics = head_metrics([STUNDEN_GOLD_ARGS], [stunden_labels(am_tmp, role)], [STUNDEN.pred_idx])
    # "Das" A1 and "nicht" AM-NEG are always right
    expected = 1.0 if correct else pytest.approx(2 / 3)
    assert metrics["precision"] == metrics["recall"] == expected
    assert metrics["roles"]["AM-TMP"]["recall"] == (1.0 if correct else 0.0)


def test_head_metrics_independent_of_span_convention():
    """Exact-span scores differ between the original and the subtree gold span; head-based scores don't."""
    pred = [stunden_labels((4, 5))]
    original_gold = [stunden_labels((5, 5))]
    subtree_gold = [stunden_labels((2, 5))]
    assert srl_metrics(original_gold, pred)["recall"] == srl_metrics(subtree_gold, pred)["recall"] == pytest.approx(2 / 3)
    assert srl_metrics(subtree_gold, subtree_gold)["recall"] == 1.0
    assert head_metrics([STUNDEN_GOLD_ARGS], pred, [STUNDEN.pred_idx])["recall"] == 1.0


def test_head_metrics_span_with_two_gold_heads_counts_once():
    # "Der Hund und die Katze jagen": gold A0 "Hund" and A0 "Katze" (two arguments), predicted as one A0 span
    gold_args = [[{"role": "A0", "head": 1}, {"role": "A0", "head": 4}]]
    pred = [["B-A0", "I-A0", "I-A0", "I-A0", "I-A0", "B-V"]]
    metrics = head_metrics(gold_args, pred, [5])
    assert metrics["precision"] == 1.0  # the one predicted span is correct
    assert metrics["recall"] == 0.5  # but it finds only one of the two arguments


def test_head_metrics_span_without_gold_head_is_false_positive():
    gold_args = [[{"role": "A0", "head": 0}]]
    pred = [["B-A0", "B-V", "B-A1"]]  # A1 contains no gold head
    metrics = head_metrics(gold_args, pred, [1])
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["roles"]["A1"] == {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0}


def test_head_metrics_missing_argument():
    gold_args = [[{"role": "A0", "head": 0}, {"role": "A1", "head": 2}]]
    pred = [["B-A0", "B-V", "O"]]
    metrics = head_metrics(gold_args, pred, [1])
    assert (metrics["precision"], metrics["recall"]) == (1.0, 0.5)
    assert metrics["f1"] == pytest.approx(2 / 3)


def test_head_metrics_ignores_arguments_headed_by_the_predicate():
    gold_args = [[{"role": "A0", "head": 0}, {"role": "AM-NEG", "head": 1}]]
    pred = [["B-A0", "B-V"]]
    assert head_metrics(gold_args, pred, [1])["recall"] == 1.0
    # without the predicate indices, every gold argument is scored
    assert head_metrics(gold_args, pred)["recall"] == 0.5


def test_head_metrics_no_arguments():
    metrics = head_metrics([[]], [["B-V", "O"]], [0])
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.0
    assert metrics["roles"] == {}


@pytest.mark.parametrize("labels, spans", [
    (["B-A0", "I-A0", "B-V", "B-A1", "I-A1"], [("A0", 0, 1), ("A1", 3, 4)]),
    # adjacent spans of the same role
    (["B-A1", "B-A1", "I-A1"], [("A1", 0, 0), ("A1", 1, 2)]),
    # an I- label without its B- label starts a span, as in seqeval
    (["O", "I-A1", "I-A1", "I-A2"], [("A1", 1, 2), ("A2", 3, 3)]),
    # the predicate splits and is not a span
    (["I-A1", "B-V", "I-A1"], [("A1", 0, 0), ("A1", 2, 2)]),
    (["B-AM-TMP", "I-AM-TMP", "B-R-A0"], [("AM-TMP", 0, 1), ("R-A0", 2, 2)]),
])
def test_extract_spans(labels, spans):
    assert extract_spans(labels) == spans
