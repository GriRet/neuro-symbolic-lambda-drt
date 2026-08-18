from __future__ import annotations

import math
from typing import Dict, List, Sequence, Set, Tuple


def empty_decision_metrics() -> Dict[str, float]:
    return {
        "top1_accuracy": 0.0,
        "macro_precision": 0.0,
        "macro_recall": 0.0,
        "macro_f1": 0.0,
        "random_top1_expected": 0.0,
        "first_action_top1_accuracy": 0.0,
        "num_candidates_mean": 0.0,
        "gold_size_mean": 0.0,
        "kind_top1_accuracy": 0.0,
        "kind_macro_precision": 0.0,
        "kind_macro_recall": 0.0,
        "kind_macro_f1": 0.0,
        "first_action_kind_top1_accuracy": 0.0,
        "family_top1_accuracy": 0.0,
        "family_macro_precision": 0.0,
        "family_macro_recall": 0.0,
        "family_macro_f1": 0.0,
        "first_action_family_top1_accuracy": 0.0,
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }


def empty_trajectory_metrics() -> Dict[str, float]:
    return {
        "trajectory_accuracy": 0.0,
        "semantic_equivalence_accuracy": 0.0,
        "semantic_signature_precision": 0.0,
        "semantic_signature_recall": 0.0,
        "semantic_signature_f1": 0.0,
        "well_formedness_rate": 0.0,
        "avg_trajectory_length": 0.0,
        "legality_pass_rate": 0.0,
        "avg_backtracks": 0.0,
        "avg_backtracks_forward": 0.0,
        "avg_backtracks_lambda": 0.0,
        "evaluated_examples": 0.0,
        "gold_replay_success_rate": 0.0,
        "gold_replay_failures": 0.0,
        "decode_complete_rate": 0.0,
        "decode_emergency_cap_rate": 0.0,
        "avg_pruned_revisits": 0.0,
    }


def macro_multilabel_scores(rows: Sequence[Tuple[str, Set[str]]]) -> Tuple[float, float, float]:
    if not rows:
        return 0.0, 0.0, 0.0
    label_universe: Set[str] = set()
    for pred_label, gold_labels in rows:
        if pred_label:
            label_universe.add(pred_label)
        label_universe.update([str(x) for x in gold_labels if str(x)])
    if not label_universe:
        return 0.0, 0.0, 0.0

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    for label in sorted(label_universe):
        tp = fp = fn = 0
        for pred_label, gold_labels in rows:
            predicted = str(pred_label) == label
            actual = label in {str(x) for x in gold_labels if str(x)}
            if predicted and actual:
                tp += 1
            elif predicted and not actual:
                fp += 1
            elif actual and not predicted:
                fn += 1
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return (
        float(sum(precisions) / len(precisions)) if precisions else 0.0,
        float(sum(recalls) / len(recalls)) if recalls else 0.0,
        float(sum(f1s) / len(f1s)) if f1s else 0.0,
    )


def summarize_numeric(values: List[float]) -> Dict[str, float]:
    vals = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not vals:
        return {"count": 0.0, "mean": 0.0, "min": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}

    def _q(q: float) -> float:
        if len(vals) == 1:
            return vals[0]
        pos = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
        return vals[pos]

    return {
        "count": float(len(vals)),
        "mean": float(sum(vals) / len(vals)),
        "min": float(vals[0]),
        "p50": float(_q(0.50)),
        "p90": float(_q(0.90)),
        "max": float(vals[-1]),
    }

