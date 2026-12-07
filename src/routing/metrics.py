"""Diagnostic metrics: PTKR, ACWR, RTER, Stratified ECE, LT prevalence weighting, & 4-outcome audit."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scorers import route_samples

SUBGROUP_HEAD = 0
SUBGROUP_MEDIUM = 1
SUBGROUP_TAIL = 2
SUBGROUP_ALEATORIC = 3


def compute_lt_prevalence_weights(
    labels: np.ndarray,
    subgroups: np.ndarray,
    class_counts: Sequence[int],
    aleatoric_weight_ratio: float = 0.15,
) -> np.ndarray:
    """Compute sample weights matching realistic long-tail test prevalence (proportional to train priors).

    On CIFAR-100-LT (rho=100), balanced test puts 30% mass on Tail classes; re-weighting by train
    priors puts ~75% mass on Head, ~21% on Medium, and ~3.4% on Tail — matching true rare-event streams.
    Clean sample weights sum to 1.0; aleatoric probes receive total mass `aleatoric_weight_ratio`.
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    priors = counts / max(float(counts.sum()), 1.0)
    weights = np.zeros(len(labels), dtype=np.float64)

    clean_mask = (labels >= 0) & (subgroups != SUBGROUP_ALEATORIC)
    for c in range(len(counts)):
        c_mask = clean_mask & (labels == c)
        cnt_c = int(np.sum(c_mask))
        if cnt_c > 0:
            weights[c_mask] = priors[c] / float(cnt_c)

    # Normalize clean weights to sum to 1.0
    clean_sum = float(np.sum(weights[clean_mask]))
    if clean_sum > 0:
        weights[clean_mask] /= clean_sum

    aleat_mask = subgroups == SUBGROUP_ALEATORIC
    n_aleat = int(np.sum(aleat_mask))
    if n_aleat > 0:
        weights[aleat_mask] = aleatoric_weight_ratio / float(n_aleat)
    return weights


def _wmean(values: np.ndarray, mask: np.ndarray, weights: Optional[np.ndarray]) -> float:
    if not np.any(mask):
        return float("nan")
    if weights is None:
        return float(np.mean(values[mask]))
    w = weights[mask]
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return float("nan")
    return float(np.sum(values[mask] * w) / w_sum)


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Standard (or prevalence-weighted) L1 Expected Calibration Error over labeled samples."""
    valid = labels >= 0
    if not np.any(valid):
        return float("nan")
    p = probs[valid]
    y = labels[valid]
    w = np.ones(len(y), dtype=np.float64) if weights is None else weights[valid].astype(np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return float("nan")
    w = w / w_sum

    conf = np.max(p, axis=-1)
    preds = np.argmax(p, axis=-1)
    correct = (preds == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        in_bin = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        wb = float(np.sum(w[in_bin]))
        if wb > 0:
            acc_b = float(np.sum(correct[in_bin] * w[in_bin]) / wb)
            conf_b = float(np.sum(conf[in_bin] * w[in_bin]) / wb)
            ece += wb * abs(acc_b - conf_b)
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
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute full diagnostic metric suite (supports both balanced and LT-prevalence-weighted eval)."""
    shallow_depth = int(exit_depths[0])
    final_depth = int(exit_depths[-1])

    shallow_preds = np.argmax(logits_by_depth[shallow_depth], axis=-1)
    full_preds = np.argmax(logits_by_depth[final_depth], axis=-1)

    rel_compute = np.array([rel_compute_map[int(d)] for d in chosen_depths], dtype=np.float64)
    all_mask = np.ones(len(labels), dtype=bool)
    avg_compute = _wmean(rel_compute, all_mask, sample_weights)

    clean_mask = (labels >= 0) & (subgroups != SUBGROUP_ALEATORIC)
    head_mask = (labels >= 0) & (subgroups == SUBGROUP_HEAD)
    med_mask = (labels >= 0) & (subgroups == SUBGROUP_MEDIUM)
    tail_mask = (labels >= 0) & (subgroups == SUBGROUP_TAIL)
    aleatoric_mask = subgroups == SUBGROUP_ALEATORIC

    is_correct = (chosen_preds == labels).astype(np.float64)
    full_correct = (full_preds == labels).astype(np.float64)
    disagree = (chosen_preds != full_preds).astype(np.float64)

    overall_acc = _wmean(is_correct, clean_mask, sample_weights)
    full_overall_acc = _wmean(full_correct, clean_mask, sample_weights)
    # Keep subgroup recalls unweighted per-class average inside each subgroup (standard macro subgroup recall)
    head_recall = _wmean(is_correct, head_mask, None)
    medium_recall = _wmean(is_correct, med_mask, None)
    tail_recall = _wmean(is_correct, tail_mask, None)
    full_tail_recall = _wmean(full_correct, tail_mask, None)

    marginal_disagreement = _wmean(disagree, clean_mask, sample_weights)

    # Metric 1: Premature Tail-Kill Rate (PTKR)
    full_right_tail = tail_mask & (full_preds == labels)
    killed_early = ((chosen_depths < final_depth) & (chosen_preds != labels)).astype(np.float64)
    ptkr = _wmean(killed_early, full_right_tail, None)

    # Metric 2: Recoverable Tail Escalation Recall (RTER)
    recoverable_tail = tail_mask & (shallow_preds != labels) & (full_preds == labels)
    rter = _wmean(is_correct, recoverable_tail, None)
    rter_full_depth = _wmean((chosen_depths == final_depth).astype(np.float64), recoverable_tail, None)

    # Metric 3: Aleatoric Compute Waste Ratio (ACWR)
    labeled_escalated = (labels >= 0) & (chosen_depths == final_depth)
    both_wrong = ((shallow_preds != labels) & (full_preds != labels)).astype(np.float64)
    acwr_labeled = _wmean(both_wrong, labeled_escalated, sample_weights)

    aleatoric_full_rate = _wmean((chosen_depths == final_depth).astype(np.float64), aleatoric_mask, None)
    aleatoric_avg_compute = _wmean(rel_compute, aleatoric_mask, None)
    aleatoric_labeled = aleatoric_mask & (labels >= 0)
    aleatoric_full_acc = _wmean(full_correct, aleatoric_labeled, None)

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
        "head_avg_compute": _wmean(rel_compute, head_mask, None),
        "tail_avg_compute": _wmean(rel_compute, tail_mask, None),
        "ece_clean": compute_ece(
            chosen_probs[clean_mask],
            labels[clean_mask],
            weights=None if sample_weights is None else sample_weights[clean_mask],
        ),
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
    sample_weights: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    """Evaluate a routing method across a dense uniform + score-quantile threshold sweep."""
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0001, 101)
    all_scores = np.concatenate([scores_by_depth[int(d)].ravel() for d in exit_depths[:-1]])
    q_grid = np.quantile(all_scores, np.linspace(0.0, 1.0, 81))
    merged = np.unique(np.concatenate([thresholds, q_grid, [0.0, 1.0001]]))

    rows: List[Dict[str, float]] = []
    for tau in merged:
        depths, preds, probs = route_samples(scores_by_depth, logits_by_depth, exit_depths, float(tau))
        m = evaluate_routed_predictions(
            depths,
            preds,
            probs,
            logits_by_depth,
            labels,
            subgroups,
            exit_depths,
            rel_compute_map,
            sample_weights=sample_weights,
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
    """Partition escalated compute (chosen_depth > shallowest) into 4 Figure-3 outcome buckets."""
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
    """Cluster/video-level (or sample-level if group_ids unique) bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(group_ids)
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
