"""Routing scorers, clean-only Marginal CRC, and tail-collapse diagnostic metrics."""

from .conformal import CRCResult, calibrate_marginal_crc
from .metrics import (
    bootstrap_metric_ci,
    compute_ece,
    compute_four_outcome_audit,
    compute_lt_prevalence_weights,
    evaluate_routed_predictions,
    sweep_router_curve,
)
from .scorers import (
    compute_entropy_scores,
    compute_msp_scores,
    compute_oracle_scores,
    compute_temp_scaled_msp_scores,
    fit_exit_temperatures,
    route_samples,
)

__all__ = [
    "CRCResult",
    "calibrate_marginal_crc",
    "bootstrap_metric_ci",
    "compute_ece",
    "compute_four_outcome_audit",
    "compute_lt_prevalence_weights",
    "evaluate_routed_predictions",
    "sweep_router_curve",
    "compute_entropy_scores",
    "compute_msp_scores",
    "compute_oracle_scores",
    "compute_temp_scaled_msp_scores",
    "fit_exit_temperatures",
    "route_samples",
]
