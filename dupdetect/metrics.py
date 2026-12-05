"""Evaluation measures from the assignment.

Comparisons are the candidate pairs that LSH hands to the classifier.

* pair quality      PQ  = duplicates among candidates / number of candidates
* pair completeness PC  = duplicates among candidates / all duplicates
* F1*               harmonic mean of PQ and PC (quality of the LSH step)
* F1                harmonic mean of precision and recall of the final
                    duplicate predictions over *all* pairs of the test set:
                    a true duplicate that LSH never proposed is a false negative.
* fraction of comparisons = candidates / (n choose 2)
"""

from __future__ import annotations


def _hm(a: float, b: float) -> float:
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def evaluate(
    n_items: int,
    candidates: set[tuple[int, int]],
    predicted: set[tuple[int, int]],
    gold: set[tuple[int, int]],
) -> dict[str, float]:
    total = n_items * (n_items - 1) / 2
    found = len(candidates & gold)
    pq = found / len(candidates) if candidates else 0.0
    pc = found / len(gold) if gold else 0.0
    tp = len(predicted & gold)
    fp = len(predicted) - tp
    fn = len(gold) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "comparisons": len(candidates),
        "fraction": len(candidates) / total if total else 0.0,
        "dups_found": found,
        "n_gold": len(gold),
        "PQ": pq,
        "PC": pc,
        "F1star": _hm(pq, pc),
        "precision": precision,
        "recall": recall,
        "F1": _hm(precision, recall),
    }
