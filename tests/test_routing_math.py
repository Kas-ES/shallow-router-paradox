"""Unit tests verifying routing invariants, clean-only T_l/CRC filtering, LT weights, and cascades.

Run via:
    python -m pytest -q tests/test_routing_math.py
"""

from __future__ import annotations

import numpy as np

from src.routing.conformal import calibrate_marginal_crc
from src.routing.metrics import (
    SUBGROUP_ALEATORIC,
    SUBGROUP_HEAD,
    SUBGROUP_TAIL,
    compute_four_outcome_audit,
    compute_lt_prevalence_weights,
    evaluate_routed_predictions,
)
from src.routing.scorers import (
    compute_msp_scores,
    compute_oracle_scores,
    fit_exit_temperatures,
    route_samples,
)


def _make_synthetic_paradox_logits(n_head: int = 900, n_tail: int = 100, n_aleat: int = 100):
    """Exact synthetic instance of the Shallow-Router Paradox."""
    n = n_head + n_tail + n_aleat
    labels = np.array([0] * n_head + [1] * n_tail + [1] * n_aleat, dtype=np.int64)
    subgroups = np.array(
        [SUBGROUP_HEAD] * n_head + [SUBGROUP_TAIL] * n_tail + [SUBGROUP_ALEATORIC] * n_aleat,
        dtype=np.int64,
    )

    logits_shallow = np.zeros((n, 2), dtype=np.float64)
    logits_full = np.zeros((n, 2), dtype=np.float64)

    logits_shallow[:n_head] = [5.0, -5.0]
    logits_full[:n_head] = [6.0, -6.0]

    s, e = n_head, n_head + n_tail
    logits_shallow[s:e] = [3.0, 0.0]
    logits_full[s:e] = [-4.0, 4.0]

    logits_shallow[e:] = [0.1, 0.0]
    logits_full[e:] = [0.1, 0.0]

    return {3: logits_shallow, 12: logits_full}, labels, subgroups


def test_shallow_router_paradox_metrics():
    logits, labels, subgroups = _make_synthetic_paradox_logits()
    depths_list = [3, 12]
    rel_map = {3: 0.25, 12: 1.0}

    msp = compute_msp_scores(logits, depths_list)
    chosen_d, chosen_p, chosen_probs = route_samples(msp, logits, depths_list, threshold=0.90)
    m = evaluate_routed_predictions(
        chosen_d, chosen_p, chosen_probs, logits, labels, subgroups, depths_list, rel_map
    )

    assert np.isclose(m["head_recall"], 1.0)
    assert np.isclose(m["full_tail_recall"], 1.0)
    assert np.isclose(m["tail_recall"], 0.0)
    assert np.isclose(m["ptkr"], 1.0)
    assert np.isclose(m["aleatoric_full_rate"], 1.0)

    audit = compute_four_outcome_audit(chosen_d, logits, labels, subgroups, depths_list)
    assert np.isclose(audit["aleatoric_both_wrong"], 1.0)
    assert np.isclose(audit["tail_recovered"], 0.0)


def test_clean_only_filtering_protects_temperature_and_crc():
    """Verify aleatoric probes with labels >= 0 CANNOT distort T_l or Marginal CRC."""
    logits_clean, labels_clean, sg_clean = _make_synthetic_paradox_logits(n_head=950, n_tail=50, n_aleat=0)
    logits_mix, labels_mix, sg_mix = _make_synthetic_paradox_logits(n_head=950, n_tail=50, n_aleat=500)
    # Give aleatoric probes extreme wrong confident logits to ensure they would corrupt T_l if leaked
    logits_mix[3][1000:] = [10.0, -10.0]
    logits_mix[12][1000:] = [-10.0, 10.0]

    depths_list = [3, 12]
    t_clean = fit_exit_temperatures(logits_clean, labels_clean, depths_list, cal_subgroups=sg_clean)
    t_mix = fit_exit_temperatures(logits_mix, labels_mix, depths_list, cal_subgroups=sg_mix)
    assert np.isclose(t_clean[3], t_mix[3], atol=1e-6)
    assert np.isclose(t_clean[12], t_mix[12], atol=1e-6)

    msp_clean = compute_msp_scores(logits_clean, depths_list)
    msp_mix = compute_msp_scores(logits_mix, depths_list)
    crc_clean = calibrate_marginal_crc(
        msp_clean, logits_clean, depths_list, alpha=0.06, cal_labels=labels_clean, cal_subgroups=sg_clean
    )
    crc_mix = calibrate_marginal_crc(
        msp_mix, logits_mix, depths_list, alpha=0.06, cal_labels=labels_mix, cal_subgroups=sg_mix
    )
    assert crc_clean.n_cal == crc_mix.n_cal == 1000
    assert np.isclose(crc_clean.tau, crc_mix.tau, atol=1e-6)
    assert crc_mix.cal_crc_upper_bound <= 0.06


def test_cluster_resolution_floor_reported():
    logits, labels, sg = _make_synthetic_paradox_logits(n_head=950, n_tail=50, n_aleat=0)
    # Simulate 10 patient video clusters
    cluster_ids = np.repeat(np.arange(10), 100)
    msp = compute_msp_scores(logits, [3, 12])
    res = calibrate_marginal_crc(
        msp, logits, [3, 12], alpha=0.06, cal_labels=labels, cal_subgroups=sg, cal_group_ids=cluster_ids
    )
    assert res.n_clusters == 10
    assert np.isclose(res.cluster_resolution_floor, 1.0 / 11.0)


def test_lt_prevalence_weights_sum_to_one_on_clean():
    labels = np.array([0] * 10 + [1] * 10 + [0] * 5, dtype=np.int64)
    subgroups = np.array([SUBGROUP_HEAD] * 10 + [SUBGROUP_TAIL] * 10 + [SUBGROUP_ALEATORIC] * 5)
    w = compute_lt_prevalence_weights(labels, subgroups, class_counts=[99, 1], aleatoric_weight_ratio=0.10)
    clean = subgroups != SUBGROUP_ALEATORIC
    assert np.isclose(np.sum(w[clean]), 1.0)
    assert np.isclose(np.sum(w[subgroups == SUBGROUP_TAIL]), 0.01)
    assert np.isclose(np.sum(w[subgroups == SUBGROUP_ALEATORIC]), 0.10)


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
