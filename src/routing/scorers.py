"""Unified early-exit and cascade routing scorers (higher s_l(x) in [0, 1] => safer to exit early)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

SUBGROUP_ALEATORIC = 3


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_msp_scores(
    logits_by_depth: Dict[int, np.ndarray], exit_depths: Sequence[int]
) -> Dict[int, np.ndarray]:
    """Max Softmax Probability (MSP) exit score at each intermediate depth."""
    scores: Dict[int, np.ndarray] = {}
    for d in exit_depths[:-1]:
        probs = softmax_np(logits_by_depth[int(d)])
        scores[int(d)] = np.max(probs, axis=-1)
    return scores


def compute_entropy_scores(
    logits_by_depth: Dict[int, np.ndarray], exit_depths: Sequence[int]
) -> Dict[int, np.ndarray]:
    """1 - Normalized Shannon Entropy (in [0, 1]; higher = more confident)."""
    scores: Dict[int, np.ndarray] = {}
    for d in exit_depths[:-1]:
        probs = softmax_np(logits_by_depth[int(d)])
        num_classes = probs.shape[-1]
        ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)
        scores[int(d)] = 1.0 - (ent / math.log(max(num_classes, 2)))
    return scores


def fit_exit_temperatures(
    cal_logits_by_depth: Dict[int, np.ndarray],
    cal_labels: np.ndarray,
    exit_depths: Sequence[int],
    cal_subgroups: Optional[np.ndarray] = None,
) -> Dict[int, float]:
    """Fit exact per-exit temperature T_l > 0 minimizing NLL strictly on CLEAN labeled Cal_Fit samples.

    Explicitly excludes `SUBGROUP_ALEATORIC` (3) so corrupted probes cannot distort T_l.
    """
    valid_mask = cal_labels >= 0
    if cal_subgroups is not None:
        valid_mask = valid_mask & (cal_subgroups != SUBGROUP_ALEATORIC)

    if not np.any(valid_mask):
        raise ValueError("No clean labeled samples available for temperature fitting!")

    y_valid = cal_labels[valid_mask].astype(np.int64)
    temps: Dict[int, float] = {}

    for d in exit_depths:
        d_int = int(d)
        z = cal_logits_by_depth[d_int][valid_mask].astype(np.float64)

        def nll(log_t: float) -> float:
            t = math.exp(log_t)
            scaled = z / t
            shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
            log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
            return float(-np.mean(log_probs[np.arange(len(y_valid)), y_valid]))

        res = minimize_scalar(nll, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
        temps[d_int] = float(math.exp(res.x))
    return temps


def compute_temp_scaled_msp_scores(
    logits_by_depth: Dict[int, np.ndarray],
    temperatures: Dict[int, float],
    exit_depths: Sequence[int],
) -> Dict[int, np.ndarray]:
    """Post-hoc temperature-scaled MSP exit score at each intermediate depth."""
    scores: Dict[int, np.ndarray] = {}
    for d in exit_depths[:-1]:
        d_int = int(d)
        probs = softmax_np(logits_by_depth[d_int] / temperatures[d_int])
        scores[d_int] = np.max(probs, axis=-1)
    return scores


def compute_oracle_scores(
    logits_by_depth: Dict[int, np.ndarray], exit_depths: Sequence[int]
) -> Dict[int, np.ndarray]:
    """Oracle counterfactual exit score: exits whenever f_l agrees with f_L."""
    final_preds = np.argmax(logits_by_depth[int(exit_depths[-1])], axis=-1)
    msp = compute_msp_scores(logits_by_depth, exit_depths)
    scores: Dict[int, np.ndarray] = {}
    for d in exit_depths[:-1]:
        d_int = int(d)
        agree = (np.argmax(logits_by_depth[d_int], axis=-1) == final_preds).astype(np.float64)
        scores[d_int] = agree * (0.5 + 0.5 * msp[d_int])
    return scores


def route_samples(
    scores_by_depth: Dict[int, np.ndarray],
    logits_by_depth: Dict[int, np.ndarray],
    exit_depths: Sequence[int],
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Route every sample to earliest depth l < L with s_l(x) >= threshold, else full depth L."""
    final_depth = int(exit_depths[-1])
    final_logits = logits_by_depth[final_depth]
    n_samples = final_logits.shape[0]

    chosen_depths = np.full(n_samples, final_depth, dtype=np.int64)
    chosen_logits = final_logits.copy()
    exited = np.zeros(n_samples, dtype=bool)

    for d in exit_depths[:-1]:
        d_int = int(d)
        can_exit = (~exited) & (scores_by_depth[d_int] >= threshold)
        if np.any(can_exit):
            chosen_depths[can_exit] = d_int
            chosen_logits[can_exit] = logits_by_depth[d_int][can_exit]
            exited[can_exit] = True

    chosen_probs = softmax_np(chosen_logits)
    chosen_preds = np.argmax(chosen_logits, axis=-1)
    return chosen_depths, chosen_preds, chosen_probs
