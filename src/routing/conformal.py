"""Marginal Conformal Risk Control for Early-Exit & Cascade Networks.

Implements finite-sample Conformal Risk Control (Angelopoulos et al., ICLR 2024;
Jazbec et al., NeurIPS 2024) strictly on CLEAN, untouched `cal_crc` samples using the
monotone upper-envelope loss. Also reports cluster-level conformal resolution 1/(M+1)
explicitly when samples belong to correlated clusters (e.g., patient videos).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence

import numpy as np

from .scorers import SUBGROUP_ALEATORIC, route_samples


@dataclass
class CRCResult:
    alpha: float
    tau: float
    cal_empirical_risk: float
    cal_crc_upper_bound: float
    loss_mode: str
    n_cal: int
    n_clusters: int
    cluster_resolution_floor: float
    weighted: bool


def calibrate_marginal_crc(
    cal_scores_by_depth: Dict[int, np.ndarray],
    cal_logits_by_depth: Dict[int, np.ndarray],
    exit_depths: Sequence[int],
    alpha: float,
    cal_labels: Optional[np.ndarray] = None,
    cal_subgroups: Optional[np.ndarray] = None,
    cal_group_ids: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
    loss_mode: Literal["consistency", "excess_error"] = "consistency",
    num_grid: int = 201,
) -> CRCResult:
    """Find smallest threshold tau satisfying the CRC bound <= alpha strictly on clean `cal_crc`.

    Explicitly filters out `SUBGROUP_ALEATORIC` (3) so corrupted probes cannot pollute calibration.
    If `sample_weights` are provided (e.g., prevalence-matched long-tail test weights), computes
    importance-weighted empirical risk using effective sample size n_eff = (sum w)^2 / sum(w^2).
    """
    final_depth = int(exit_depths[-1])
    final_preds_all = np.argmax(cal_logits_by_depth[final_depth], axis=-1)

    valid_mask = np.ones(len(final_preds_all), dtype=bool)
    if cal_labels is not None:
        valid_mask &= cal_labels >= 0
    if cal_subgroups is not None:
        valid_mask &= cal_subgroups != SUBGROUP_ALEATORIC

    idx = np.where(valid_mask)[0]
    n = len(idx)
    if n == 0:
        raise ValueError("No clean calibration samples found for CRC!")

    sub_scores = {int(d): arr[idx] for d, arr in cal_scores_by_depth.items()}
    sub_logits = {int(d): arr[idx] for d, arr in cal_logits_by_depth.items()}
    final_preds = final_preds_all[idx]
    y_true = cal_labels[idx] if cal_labels is not None else None

    if cal_group_ids is not None:
        n_clusters = int(len(np.unique(cal_group_ids[idx])))
    else:
        n_clusters = n
    cluster_floor = 1.0 / float(n_clusters + 1)

    if sample_weights is not None:
        w = sample_weights[idx].astype(np.float64)
        w = w / max(float(np.sum(w)), 1e-12)
        n_eff = float((np.sum(w) ** 2) / max(float(np.sum(w**2)), 1e-12))
        is_weighted = True
    else:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
        n_eff = float(n)
        is_weighted = False

    # Dense uniform + quantile grid descending from 1.0001 (full depth => loss 0) to 0.0
    all_s = np.concatenate([sub_scores[int(d)].ravel() for d in exit_depths[:-1]])
    q_grid = np.quantile(all_s, np.linspace(0.0, 1.0, 101))
    u_grid = np.linspace(0.0, 1.0, num_grid)
    taus_desc = np.sort(np.unique(np.concatenate([[1.0 + 1e-6], u_grid, q_grid])))[::-1]

    raw_losses = np.zeros((len(taus_desc), n), dtype=np.float64)
    for m, tau in enumerate(taus_desc):
        _, preds, _ = route_samples(sub_scores, sub_logits, exit_depths, float(tau))
        if loss_mode == "consistency":
            raw_losses[m] = (preds != final_preds).astype(np.float64)
        elif loss_mode == "excess_error":
            if y_true is None:
                raise ValueError("cal_labels required for loss_mode='excess_error'")
            exit_err = (preds != y_true).astype(np.float64)
            full_err = (final_preds != y_true).astype(np.float64)
            raw_losses[m] = np.clip(exit_err - full_err, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown loss_mode: {loss_mode}")

    # Monotone upper envelope as tau decreases (ensures exact CRC validity across multi-exit paths)
    monotone_losses = np.maximum.accumulate(raw_losses, axis=0)
    emp_risks = monotone_losses @ w
    crc_bounds = (n_eff / (n_eff + 1.0)) * emp_risks + (1.0 / (n_eff + 1.0))

    feasible = np.where(crc_bounds <= alpha)[0]
    best_idx = 0 if len(feasible) == 0 else int(feasible[-1])

    return CRCResult(
        alpha=float(alpha),
        tau=float(taus_desc[best_idx]),
        cal_empirical_risk=float(emp_risks[best_idx]),
        cal_crc_upper_bound=float(crc_bounds[best_idx]),
        loss_mode=loss_mode,
        n_cal=n,
        n_clusters=n_clusters,
        cluster_resolution_floor=cluster_floor,
        weighted=is_weighted,
    )
