"""Diagnostic metrics for the Shallow-Router Paradox: PTKR, ACWR, RTER, ECE, and 4-outcome audit."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scorers import route_samples, softmax_np

SUBGROUP_HEAD = 0
SUBGROUP_MEDIUM = 1
SUBGROUP_TAIL = 2
SUBGROUP_ALEATORIC = 3


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Standard L1 Expected Calibration Error over labeled samples (labels >= 0)."""
    valid = labels >= 0
    if not np.any(valid):
        return float("nan")
    p = probs[valid]
    y = labels[valid]
    conf = np.max(p, axis=-1)
    preds = np.argmax(p, axis=-1)
    correct = (preds == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        in_bin = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            acc_b = float(np.mean(correct[in_bin]))
            conf_b = float(np.mean(conf[in_bin]))
            ece += (cnt / n) * abs(acc_b - conf_b)
    return float(ece)


def evaluate_routed_predictions(
    chosen_depths: np.ndarray,
    chosen_preds: np.ndarray,
    chosen_probs: np.ndarray,
    logits_by_depth: Dict[int, np.ndarray],
    labels: np.ndarray,
    subgroups: np.ndarray,
    exit_depths: Sequence[int],
    rel_compute_map: Dict[int, float],
) -> Dict[str, float]:
    """Compute full diagnostic metric suite for one threshold operating point."""
    shallow_depth = int(exit_depths[0])
    final_depth = int(exit_depths[-1])

    shallow_preds = np.argmax(logits_by_depth[shallow_depth], axis=-1)
    full_preds = np.argmax(logits_by_depth[final_depth], axis=-1)

    rel_compute = np.array([rel_compute_map[int(d)] for d in chosen_depths], dtype=np.float64)
    avg_compute = float(np.mean(rel_compute))

    # Clean labeled evaluation subset (excludes unlabeled aleatoric frames where label == -1)
    clean_mask = (labels >= 0) & (subgroups != SUBGROUP_ALEATORIC)
    head_mask = (labels >= 0) & (subgroups == SUBGROUP_HEAD)
    med_mask = (labels >= 0) & (subgroups == SUBGROUP_MEDIUM)
    tail_mask = (labels >= 0) & (subgroups == SUBGROUP_TAIL)
    aleatoric_mask = subgroups == SUBGROUP_ALEATORIC

    def safe_acc(mask: np.ndarray, preds: np.ndarray) -> float:
        return float(np.mean(preds[mask] == labels[mask])) if np.any(mask) else float("nan")

    overall_acc = safe_acc(clean_mask, chosen_preds)
    full_overall_acc = safe_acc(clean_mask, full_preds)
    head_recall = safe_acc(head_mask, chosen_preds)
    medium_recall = safe_acc(med_mask, chosen_preds)
    tail_recall = safe_acc(tail_mask, chosen_preds)
    full_tail_recall = safe_acc(tail_mask, full_preds)

    # Marginal consistency disagreement rate (matches Jazbec et al. 2024 metric)
    marginal_disagreement = (
        float(np.mean(chosen_preds[clean_mask] != full_preds[clean_mask]))
        if np.any(clean_mask)
        else float("nan")
    )

    # Metric 1: Premature Tail-Kill Rate (PTKR)
    # Fraction of tail samples that f_L gets RIGHT, which exited early (< L) and got WRONG.
    full_right_tail = tail_mask & (full_preds == labels)
    if np.any(full_right_tail):
        killed_early = (chosen_depths < final_depth) & (chosen_preds != labels)
        ptkr = float(np.mean(killed_early[full_right_tail]))
    else:
        ptkr = float("nan")

    # Metric 2: Recoverable Tail Escalation Recall (RTER)
    # Among tail samples where shallowest exit was WRONG and full depth L is RIGHT,
    # what fraction were NOT killed early (i.e. routed deep enough to recover)?
    recoverable_tail = tail_mask & (shallow_preds != labels) & (full_preds == labels)
    if np.any(recoverable_tail):
        rter = float(np.mean((chosen_preds == labels)[recoverable_tail]))
        rter_full_depth = float(np.mean((chosen_depths == final_depth)[recoverable_tail]))
    else:
        rter = float("nan")
        rter_full_depth = float("nan")

    # Metric 3: Aleatoric Compute Waste Ratio (ACWR)
    # (a) Among labeled full-depth escalations (clean + labeled CIFAR-C), fraction where BOTH shallow & full fail
    labeled_escalated = (labels >= 0) & (chosen_depths == final_depth)
    if np.any(labeled_escalated):
        both_wrong = (shallow_preds != labels) & (full_preds != labels)
        acwr_labeled = float(np.mean(both_wrong[labeled_escalated]))
    else:
        acwr_labeled = float("nan")

    # (b) Direct escalation rate on explicit Aleatoric Probe frames (CIFAR-100-C / Reduced mucosal view)
    if np.any(aleatoric_mask):
        aleatoric_full_rate = float(np.mean(chosen_depths[aleatoric_mask] == final_depth))
        aleatoric_avg_compute = float(np.mean(rel_compute[aleatoric_mask]))
        # Check if aleatoric frames have ground-truth labels (true for CIFAR-100-C, false for Kvasir RMV)
        aleatoric_labeled = aleatoric_mask & (labels >= 0)
        aleatoric_full_acc = safe_acc(aleatoric_labeled, full_preds)
    else:
        aleatoric_full_rate = float("nan")
        aleatoric_avg_compute = float("nan")
        aleatoric_full_acc = float("nan")

    # Mean exit depth per subgroup (for Figure 2)
    def mean_compute(mask: np.ndarray) -> float:
        return float(np.mean(rel_compute[mask])) if np.any(mask) else float("nan")

    return {
        "avg_compute": avg_compute,
        "overall_acc": overall_acc,
        "full_overall_acc": full_overall_acc,
        "acc_drop": full_overall_acc - overall_acc,
        "marginal_disagreement": marginal_disagreement,
        "head_recall": head_recall,
        "medium_recall": medium_recall,
        "tail_recall": tail_recall,
        "full_tail_recall": full_tail_recall,
        "tail_recall_drop": full_tail_recall - tail_recall,
        "ptkr": ptkr,
        "rter": rter,
        "rter_full_depth": rter_full_depth,
        "acwr_labeled": acwr_labeled,
        "aleatoric_full_rate": aleatoric_full_rate,
        "aleatoric_avg_compute": aleatoric_avg_compute,
        "aleatoric_full_acc": aleatoric_full_acc,
        "head_avg_compute": mean_compute(head_mask),
        "tail_avg_compute": mean_compute(tail_mask),
        "ece_clean": compute_ece(chosen_probs[clean_mask], labels[clean_mask]),
        "ece_head": compute_ece(chosen_probs[head_mask], labels[head_mask]),
        "ece_tail": compute_ece(chosen_probs[tail_mask], labels[tail_mask]),
    }


def sweep_router_curve(
    scores_by_depth: Dict[int, np.ndarray],
    logits_by_depth: Dict[int, np.ndarray],
    labels: np.ndarray,
    subgroups: np.ndarray,
    exit_depths: Sequence[int],
    rel_compute_map: Dict[int, float],
    thresholds: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    """Evaluate a routing method across a dense uniform + score-quantile threshold sweep."""
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0001, 101)
    # Add empirical score quantiles so sharp/concentrated gates (e.g. near 0.95-1.0) resolve smoothly
    all_scores = np.concatenate([scores_by_depth[int(d)].ravel() for d in exit_depths[:-1]])
    q_grid = np.quantile(all_scores, np.linspace(0.0, 1.0, 81))
    merged = np.unique(np.concatenate([thresholds, q_grid, [0.0, 1.0001]]))

    rows: List[Dict[str, float]] = []
    for tau in merged:
        depths, preds, probs = route_samples(scores_by_depth, logits_by_depth, exit_depths, float(tau))
        m = evaluate_routed_predictions(
            depths, preds, probs, logits_by_depth, labels, subgroups, exit_depths, rel_compute_map
        )
        m["threshold"] = float(tau)
        rows.append(m)
    return rows


def compute_four_outcome_audit(
    chosen_depths: np.ndarray,
    logits_by_depth: Dict[int, np.ndarray],
    labels: np.ndarray,
    subgroups: np.ndarray,
    exit_depths: Sequence[int],
) -> Dict[str, float]:
    """Partition escalated compute (chosen_depth > shallowest) into 4 Figure-3 outcome buckets.

    Buckets:
      1. `tail_recovered`:       Tail sample where shallow was wrong, full was right
      2. `head_med_recovered`:   Head/Medium sample where shallow was wrong, full was right
      3. `aleatoric_both_wrong`: Explicit aleatoric probe OR labeled sample where BOTH shallow & full fail
      4. `redundant_or_overthink`: Sample where shallow was already right (redundant or overthinking)
    """
    shallow_depth = int(exit_depths[0])
    final_depth = int(exit_depths[-1])
    shallow_preds = np.argmax(logits_by_depth[shallow_depth], axis=-1)
    full_preds = np.argmax(logits_by_depth[final_depth], axis=-1)

    escalated = chosen_depths > shallow_depth
    n_esc = int(np.sum(escalated))
    if n_esc == 0:
        return {
            "n_escalated": 0,
            "tail_recovered": 0.0,
            "head_med_recovered": 0.0,
            "aleatoric_both_wrong": 0.0,
            "redundant_or_overthink": 0.0,
        }

    is_aleatoric = subgroups == SUBGROUP_ALEATORIC
    is_labeled = (labels >= 0) & (~is_aleatoric)

    shallow_right = is_labeled & (shallow_preds == labels)
    shallow_wrong = is_labeled & (shallow_preds != labels)
    full_right = is_labeled & (full_preds == labels)
    full_wrong = is_labeled & (full_preds != labels)

    b_tail_rec = escalated & (subgroups == SUBGROUP_TAIL) & shallow_wrong & full_right
    b_hm_rec = escalated & np.isin(subgroups, [SUBGROUP_HEAD, SUBGROUP_MEDIUM]) & shallow_wrong & full_right
    b_aleatoric_waste = escalated & (is_aleatoric | (shallow_wrong & full_wrong))
    b_redundant = escalated & shallow_right

    return {
        "n_escalated": n_esc,
        "tail_recovered": float(np.sum(b_tail_rec) / n_esc),
        "head_med_recovered": float(np.sum(b_hm_rec) / n_esc),
        "aleatoric_both_wrong": float(np.sum(b_aleatoric_waste) / n_esc),
        "redundant_or_overthink": float(np.sum(b_redundant) / n_esc),
    }


def bootstrap_metric_ci(
    metric_fn: Callable[[np.ndarray], float],
    group_ids: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Cluster/video-level (or sample-level if group_ids unique) bootstrap 95% CI.

    Resampling by `group_id` respects temporal autocorrelation in Kvasir-Capsule videos!
    """
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(group_ids)
    # Fast index lookup per group
    group_to_indices = {int(g): np.where(group_ids == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)

    all_idx = np.arange(len(group_ids))
    point = float(metric_fn(all_idx))
    samples = []
    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        boot_idx = np.concatenate([group_to_indices[int(g)] for g in sampled_groups])
        val = float(metric_fn(boot_idx))
        if not np.isnan(val):
            samples.append(val)

    if not samples:
        return point, float("nan"), float("nan")
    lo = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return point, lo, hi
