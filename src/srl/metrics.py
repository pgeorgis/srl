"""Word-level evaluation metrics of predicted argument spans."""
from collections import Counter

from seqeval.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)

from .constants import BEGINNING_TAG, NULL_SRL_TAG

PREDICATE_TAG = f"{BEGINNING_TAG}-V"


def ignore_predicate(labels: list[str]) -> list[str]:
    """Replace the predicate's label by the outside label.

    Reasoning: The predicate is marked in the model's input,
    so scoring it as an argument would inflate the metrics.
    """
    return [NULL_SRL_TAG if label == PREDICATE_TAG else label for label in labels]


def srl_metrics(true_labels: list[list[str]],
                pred_labels: list[list[str]],
                per_role: bool = False,
                ) -> dict:
    """Word-level metrics of argument spans, from one BIO label per word for each predicate example.

    accuracy: share of words with the correct label (the predicate counts as "O").
    precision, recall, f1: micro-averaged over argument spans (seqeval, exact span and role match);
        the predicate itself (B-V) is not evaluated as an argument.
    per_role: also return precision, recall, f1, and support per role under "roles".
    """
    true_labels = [ignore_predicate(seq) for seq in true_labels]
    pred_labels = [ignore_predicate(seq) for seq in pred_labels]
    metrics = {
        "accuracy": accuracy_score(true_labels, pred_labels),
        "precision": precision_score(true_labels, pred_labels, zero_division=0),
        "recall": recall_score(true_labels, pred_labels, zero_division=0),
        "f1": f1_score(true_labels, pred_labels, zero_division=0),
    }
    if per_role:
        report = classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)
        metrics["roles"] = {
            role: {key: float(value) for key, value in scores.items()}
            for role, scores in report.items() if not role.endswith(" avg")
        }
    return metrics


def extract_spans(labels: list[str]) -> list[tuple[str, int, int]]:
    """Extract argument spans (role, first word, last word) of one example's BIO labels, without the predicate.

    As in seqeval, an I- label that doesn't continue a span of its role starts a new span.
    """
    spans = []
    for i, label in enumerate(ignore_predicate(labels)):
        if label == NULL_SRL_TAG:
            continue
        prefix, role = label.split("-", 1)
        if prefix == BEGINNING_TAG or not spans or spans[-1][0] != role or spans[-1][2] != i - 1:
            spans.append((role, i, i))
        else:
            spans[-1] = (role, spans[-1][1], i)
    return spans


def head_metrics(gold_args: list[list[dict]],
                 pred_labels: list[list[str]],
                 pred_indices: list[int] = None,
                 ) -> dict:
    """Head-based scores of argument roles, independent of the gold span convention.

    gold_args: for each predicate example, its gold arguments as {"role": ..., "head": word index}.
    pred_labels: for each example, one predicted BIO label per word.
    pred_indices: for each example, the index of the predicate; gold arguments headed by the predicate itself
        are not scored, since the predicate is not scored as an argument.

    A gold argument is found if the predicted span that contains its head has the gold role.
    Each predicted span is counted once for precision: it is correct if it contains the head of a gold argument
    with its role; a span containing the heads of several gold arguments is correct for at most one of them,
    and a span containing no gold head is a false positive.
    Spans that are too long are not penalized as long as they contain the right head.

    Returns precision, recall, f1 (micro-averaged), and per role precision, recall, f1-score, support under "roles".
    """
    gold_count, pred_count, correct = Counter(), Counter(), Counter()
    for i, (arguments, labels) in enumerate(zip(gold_args, pred_labels)):
        pred_idx = pred_indices[i] if pred_indices is not None else None
        arguments = [arg for arg in arguments if arg["head"] != pred_idx]
        gold_count.update(arg["role"] for arg in arguments)
        for role, start, end in extract_spans(labels):
            pred_count[role] += 1
            if any(arg["role"] == role and start <= arg["head"] <= end for arg in arguments):
                correct[role] += 1

    def scores(n_correct: int, n_pred: int, n_gold: int) -> dict:
        precision = n_correct / n_pred if n_pred else 0.0
        recall = n_correct / n_gold if n_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"precision": precision, "recall": recall, "f1-score": f1, "support": n_gold}

    total = scores(sum(correct.values()), sum(pred_count.values()), sum(gold_count.values()))
    return {
        "precision": total["precision"],
        "recall": total["recall"],
        "f1": total["f1-score"],
        "roles": {
            role: scores(correct[role], pred_count[role], gold_count[role])
            for role in sorted(set(gold_count) | set(pred_count))
        },
    }
