"""Marginal Conformal Risk Control for Early-Exit Networks.

Implements the finite-sample Conformal Risk Control (CRC) calibration rule
(Angelopoulos et al., ICLR 2024; Jazbec et al., NeurIPS 2024) using the exact
monotone upper-envelope loss so guarantees remain valid across multi-exit networks
where intermediate predictions can oscillate non-monotonically with depth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence

import numpy as np

from .scorers import route_samples


@dataclass
class CRCResult:
    alpha: float
    tau: float
    cal_empirical_risk: float
    cal_crc_upper_bound: float
    loss_mode: str
    n_cal: int


def calibrate_marginal_crc(
    cal_scores_by_depth: Dict[int, np.ndarray],
    cal_logits_by_depth: Dict[int, np.ndarray],
    exit_depths: Sequence[int],
    alpha: float,
    cal_labels: Optional[np.ndarray] = None,
    loss_mode: Literal["consistency", "excess_error"] = "consistency",
    num_grid: int = 201,
) -> CRCResult:
    """Find the smallest (most compute-saving) threshold tau satisfying the CRC bound <= alpha.

    Loss definitions (bounded in [0, 1]):
      - `consistency`:  L_i(tau) = 1[y_hat_exit(x_i; tau) != y_hat_L(x_i)]
      - `excess_error`: L_i(tau) = max(0, 1[y_hat_exit != y_i] - 1[y_hat_L != y_i])

    To enforce strict non-increasing monotonicity in tau required by CRC when multiple
    intermediate exits exist, we apply the monotone upper envelope:
        L_tilde_i(tau_m) = max_{tau' >= tau_m} L_i(tau')
    and select:
        tau_hat = inf { tau : (n / (n + 1)) * mean(L_tilde(tau)) + 1 / (n + 1) <= alpha }.
    """
    final_depth = int(exit_depths[-1])
    final_preds_all = np.argmax(cal_logits_by_depth[final_depth], axis=-1)

    if cal_labels is not None:
        valid_mask = cal_labels >= 0
    else:
        valid_mask = np.ones(len(final_preds_all), dtype=bool)

    idx = np.where(valid_mask)[0]
    n = len(idx)
    if n == 0:
        raise ValueError("No valid calibration samples found for CRC!")

    sub_scores = {d: arr[idx] for d, arr in cal_scores_by_depth.items()}
    sub_logits = {d: arr[idx] for d, arr in cal_logits_by_depth.items()}
    final_preds = final_preds_all[idx]
    y_true = cal_labels[idx] if cal_labels is not None else None

    # Grid descending from 1.0001 (always full depth => loss 0) down to 0.0 (always shallowest exit)
    taus_desc = np.concatenate([[1.0 + 1e-6], np.linspace(1.0, 0.0, num_grid)])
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

    # Exact monotone upper envelope as tau decreases from 1 -> 0
    monotone_losses = np.maximum.accumulate(raw_losses, axis=0)
    emp_risks = np.mean(monotone_losses, axis=1)
    crc_bounds = (n / (n + 1.0)) * emp_risks + (1.0 / (n + 1.0))

    # Pick the smallest tau whose CRC upper bound is <= alpha
    feasible = np.where(crc_bounds <= alpha)[0]
    if len(feasible) == 0:
        # Fallback to safest threshold (full depth)
        best_idx = 0
    else:
        best_idx = int(feasible[-1])

    return CRCResult(
        alpha=float(alpha),
        tau=float(taus_desc[best_idx]),
        cal_empirical_risk=float(emp_risks[best_idx]),
        cal_crc_upper_bound=float(crc_bounds[best_idx]),
        loss_mode=loss_mode,
        n_cal=n,
    )
