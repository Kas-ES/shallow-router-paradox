"""Unit tests verifying routing invariants, PTKR/ACWR/RTER math, and Marginal CRC bounds.

Run on Google Colab (or locally once numpy/scipy/pytest are installed):
    pytest -q tests/test_routing_math.py
"""

from __future__ import annotations

import numpy as np

from src.routing.conformal import calibrate_marginal_crc
from src.routing.metrics import (
    SUBGROUP_ALEATORIC,
    SUBGROUP_HEAD,
    SUBGROUP_TAIL,
    compute_four_outcome_audit,
    evaluate_routed_predictions,
)
from src.routing.scorers import compute_msp_scores, compute_oracle_scores, route_samples


def _make_synthetic_paradox_logits(n_head: int = 900, n_tail: int = 100, n_aleat: int = 100):
    """Construct an exact synthetic instance of the Shallow-Router Paradox:
      - Head samples: shallow & full both confidently predict class 0 (right)
      - Tail samples: shallow overconfidently predicts class 0 (WRONG!), full flips to class 1 (RIGHT!)
      - Aleatoric probe: shallow & full are both low-confidence & wrong
    """
    n = n_head + n_tail + n_aleat
    labels = np.array([0] * n_head + [1] * n_tail + [1] * n_aleat, dtype=np.int64)
    subgroups = np.array(
        [SUBGROUP_HEAD] * n_head + [SUBGROUP_TAIL] * n_tail + [SUBGROUP_ALEATORIC] * n_aleat,
        dtype=np.int64,
    )

    logits_shallow = np.zeros((n, 2), dtype=np.float64)
    logits_full = np.zeros((n, 2), dtype=np.float64)

    # Head: confident class 0 everywhere
    logits_shallow[:n_head] = [5.0, -5.0]
    logits_full[:n_head] = [6.0, -6.0]

    # Tail: shallow is OVERCONFIDENTLY WRONG (predicts class 0 with ~0.95 prob), full is RIGHT (class 1)
    s, e = n_head, n_head + n_tail
    logits_shallow[s:e] = [3.0, 0.0]
    logits_full[s:e] = [-4.0, 4.0]

    # Aleatoric probe: low confidence near 0.5 and BOTH shallow & full get class 0 (wrong)
    logits_shallow[e:] = [0.1, 0.0]
    logits_full[e:] = [0.1, 0.0]

    return {3: logits_shallow, 12: logits_full}, labels, subgroups


def test_shallow_router_paradox_metrics():
    logits, labels, subgroups = _make_synthetic_paradox_logits()
    depths_list = [3, 12]
    rel_map = {3: 0.25, 12: 1.0}

    msp = compute_msp_scores(logits, depths_list)
    # At tau=0.90: Head exits early (right), Tail exits early (KILLED!), Aleatoric escalates to 12 (WASTE!)
    chosen_d, chosen_p, chosen_probs = route_samples(msp, logits, depths_list, threshold=0.90)
    m = evaluate_routed_predictions(
        chosen_d, chosen_p, chosen_probs, logits, labels, subgroups, depths_list, rel_map
    )

    assert np.isclose(m["head_recall"], 1.0)
    assert np.isclose(m["full_tail_recall"], 1.0)
    assert np.isclose(m["tail_recall"], 0.0), "Overconfident shallow exit should kill all tail samples"
    assert np.isclose(m["ptkr"], 1.0), "PTKR must be 1.0 when every full-right tail sample is killed early"
    assert np.isclose(m["aleatoric_full_rate"], 1.0), "Low-confidence aleatoric probes escalate to full depth"

    audit = compute_four_outcome_audit(chosen_d, logits, labels, subgroups, depths_list)
    assert np.isclose(audit["aleatoric_both_wrong"], 1.0)
    assert np.isclose(audit["tail_recovered"], 0.0)


def test_oracle_counterfactual_zero_ptkr():
    logits, labels, subgroups = _make_synthetic_paradox_logits()
    depths_list = [3, 12]
    rel_map = {3: 0.25, 12: 1.0}

    oracle = compute_oracle_scores(logits, depths_list)
    chosen_d, chosen_p, chosen_probs = route_samples(oracle, logits, depths_list, threshold=0.50)
    m = evaluate_routed_predictions(
        chosen_d, chosen_p, chosen_probs, logits, labels, subgroups, depths_list, rel_map
    )
    assert np.isclose(m["ptkr"], 0.0)
    assert np.isclose(m["tail_recall"], 1.0)
    assert np.isclose(m["rter"], 1.0)


def test_marginal_crc_respects_alpha_bound():
    logits, labels, _ = _make_synthetic_paradox_logits(n_head=950, n_tail=50, n_aleat=0)
    depths_list = [3, 12]
    msp = compute_msp_scores(logits, depths_list)

    # At alpha=0.06, marginal CRC allows ~5% tail errors to pass while certifying global consistency <= 6%!
    res = calibrate_marginal_crc(
        msp, logits, depths_list, alpha=0.06, cal_labels=labels, loss_mode="consistency"
    )
    assert res.cal_crc_upper_bound <= 0.06
    assert res.tau <= 0.96
