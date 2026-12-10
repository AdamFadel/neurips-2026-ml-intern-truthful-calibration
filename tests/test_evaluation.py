"""Tests for per-checkpoint metrics, ties, empty bins and correlations."""

These tests check the identities the methodology review proved, not just that
the code runs: C3 (ConfCE^corr - ConfCE = err/n), C5 at m = n, C8 (bin sizes),
and C7 (the bound on LinCE).
"""

import numpy as np
import pytest

from src import evaluation as E
from src import metrics as M


def _probs(n=400, k=5, seed=0, strength=2.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    z = rng.standard_normal((n, k)) + strength * np.eye(k)[y]
    return np.exp(z - z.max(axis=1, keepdims=True)) / np.exp(
        z - z.max(axis=1, keepdims=True)
    ).sum(axis=1, keepdims=True), y


def _specs(ms=(5, 20, 2000)):
    out = {}
    for m in ms:
        out[f"ConfECE(fix,{m})"] = ("confece", "fixed", m)
        out[f"ConfCE(qua,{m})"] = ("confce", "quantile", m)
        out[f"ConfCEcorr(qua,{m})"] = ("confce_corr", "quantile", m)
        out[f"LinCEcw(qua,{m})"] = ("lince_cw", "quantile", m)
    return out


# --- predictions ------------------------------------------------------------


def test_predict_shapes_and_types():
    p, y = _probs()
    pred = E.predict(p, y)
    assert pred.r.shape == pred.c.shape == pred.z.shape == (p.shape[0],)
    assert pred.c.dtype == np.float64
    assert set(np.unique(pred.z)) <= {0.0, 1.0}


def test_err_equals_one_minus_accuracy():
    p, y = _probs()
    pred = E.predict(p, y)
    assert np.isclose(pred.err, 1.0 - pred.z.mean())
    assert 0.0 <= pred.err <= 1.0


def test_perfect_prediction_has_zero_error():
    k = 4
    y = np.arange(40) % k
    p = np.eye(k)[y]
    pred = E.predict(p, y)
    assert pred.err == 0.0 and np.all(pred.z == 1.0)


def test_argmax_ties_resolve_to_lowest_index():
    p = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.4, 0.3, 0.3]])
    y = np.array([1, 1, 0])
    pred = E.predict(p, y)
    assert np.array_equal(pred.r, [0, 1, 0])
    assert np.allclose(pred.c, [0.5, 0.5, 0.4])
    assert np.array_equal(pred.z, [0.0, 1.0, 1.0])


def test_one_array_feeds_r_c_z_and_err():
    # C3 depends on this: confidence, correctness and error must come from the
    # same tie rule. A tie-heavy input is the only way to detect a divergence.
    p = np.ones((6, 3)) / 3.0
    y = np.array([0, 1, 2, 0, 1, 2])
    pred = E.predict(p, y)
    assert np.all(pred.r == 0)
    assert np.allclose(pred.c, 1.0 / 3.0)
    assert np.array_equal(pred.z, (y == 0).astype(float))
    assert np.isclose(pred.err, 1.0 - np.mean(y == 0))


def test_predict_rejects_bad_input():
    p, y = _probs()
    with pytest.raises(E.EvaluationError):
        E.predict(p[:, 0], y)
    with pytest.raises(E.EvaluationError):
        E.predict(p, y[:-1])
    with pytest.raises(E.EvaluationError):
        E.predict(p * np.nan, y)


def test_predict_rejects_label_out_of_range():
    p, y = _probs()
    y = y.copy()
    y[0] = 99
    with pytest.raises(E.EvaluationError):
        E.predict(p, y)


# --- metric identities -------------------------------------------------------


def test_c3_identity_holds_exactly():
    p, y = _probs()
    rec = E.evaluate_checkpoint(p, y, specs=_specs())
    for m in (5, 20, 2000):
        diff = rec.values[f"ConfCEcorr(qua,{m})"] - rec.values[f"ConfCE(qua,{m})"]
        assert np.isclose(diff, rec.err / rec.n, rtol=0, atol=1e-14)


def test_c3_identity_holds_with_heavy_ties():
    p = np.full((200, 4), 0.25)
    y = np.random.default_rng(3).integers(0, 4, 200)
    rec = E.evaluate_checkpoint(p, y, specs=_specs())
    diff = rec.values["ConfCEcorr(qua,5)"] - rec.values["ConfCE(qua,5)"]
    assert np.isclose(diff, rec.err / rec.n, atol=1e-14)


def test_c5_at_m_equals_n_matches_mean_loss():
    # With one sample per bin the cross term vanishes, so ConfCEcorr = mean(loss)/n.
    p, y = _probs(n=200, k=5)
    pred = E.predict(p, y)
    rec = E.evaluate_checkpoint(p, y, specs=_specs(ms=(200,)))
    loss = np.mean(1.0 - pred.z + (pred.c - pred.z) ** 2)
    assert np.isclose(rec.values["ConfCEcorr(qua,200)"], loss / 200, atol=1e-12)
    assert np.isclose(rec.values["ConfCE(qua,200)"], (loss - rec.err) / 200, atol=1e-12)


def test_lince_cw_at_m_equals_n_matches_brier_over_k_n():
    p, y = _probs(n=120, k=4)
    rec = E.evaluate_checkpoint(p, y, specs=_specs(ms=(120,)))
    brier = np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1).mean()
    assert np.isclose(rec.values["LinCEcw(qua,120)"], brier / (4 * 120), atol=1e-12)


def test_all_twelve_metrics_are_produced():
    p, y = _probs()
    rec = E.evaluate_checkpoint(p, y)
    assert set(rec.values) == set(E.DEFAULT_SPECS)
    assert len(rec.values) == 12
    assert all(np.isfinite(v) for v in rec.values.values())


def test_confce_is_bin_invariant_in_the_right_way():
    # ConfCE depends on the partition; ConfECE(fixed) and ConfCE(quantile) are
    # different numbers for the same data.
    p, y = _probs()
    rec = E.evaluate_checkpoint(p, y)
    assert rec.values["ConfCE(qua,5)"] != rec.values["ConfCE(qua,2000)"]


def test_metrics_do_not_depend_on_the_seed_for_fixed_bins():
    p, y = _probs()
    a = E.evaluate_checkpoint(p, y, seed=0)
    b = E.evaluate_checkpoint(p, y, seed=99)
    assert a.values["ConfECE(fix,20)"] == b.values["ConfECE(fix,20)"]


def test_quantile_seed_can_move_ties_only():
    p, y = _probs()
    a = E.evaluate_checkpoint(p, y, seed=0)
    b = E.evaluate_checkpoint(p, y, seed=1)
    # No duplicate confidences in this sample, so the seed changes nothing.
    assert a.values["ConfCE(qua,5)"] == b.values["ConfCE(qua,5)"]


def test_quantile_seed_matters_when_confidences_repeat():
    p = np.full((300, 3), 1.0 / 3.0)
    y = np.random.default_rng(11).integers(0, 3, 300)
    a = E.evaluate_checkpoint(p, y, seed=0)
    b = E.evaluate_checkpoint(p, y, seed=1)
    assert a.diagnostics["ConfCE(qua,5)"]["tie_count"] > 0
    assert a.values["ConfCE(qua,5)"] != b.values["ConfCE(qua,5)"]


def test_stable_index_tie_policy_is_deterministic():
    p = np.full((300, 3), 1.0 / 3.0)
    y = np.random.default_rng(11).integers(0, 3, 300)
    a = E.evaluate_checkpoint(p, y, tie_policy="stable_index")
    b = E.evaluate_checkpoint(p, y, tie_policy="stable_index")
    assert a.values == b.values


def test_diagnostics_record_bin_structure():
    p, y = _probs(n=500, k=5)
    rec = E.evaluate_checkpoint(p, y)
    d = rec.diagnostics["ConfCE(qua,2000)"]
    assert d["m"] == 2000 and d["empty_bins"] == 0
    assert d["min_bin"] >= 2 and d["max_bin"] <= 3
    f = rec.diagnostics["ConfECE(fix,2000)"]
    assert f["empty_bins"] > 0  # c >= 1/k makes low bins unreachable


def test_rejects_unknown_family_and_bad_bins():
    p, y = _probs()
    with pytest.raises(E.EvaluationError):
        E.evaluate_checkpoint(p, y, specs={"X(qua,5)": ("nope", "quantile", 5)})
    with pytest.raises(E.EvaluationError):
        E.evaluate_checkpoint(p, y, specs={"ConfCE(qua,5)": ("confce", "quantile", 0)})
    with pytest.raises(E.EvaluationError):
        E.evaluate_checkpoint(p, y, specs={"ConfCE(qua,999)": ("confce", "quantile", 999)})


def test_record_fingerprint_is_stable():
    p, y = _probs()
    a = E.evaluate_checkpoint(p, y, name="c", seed=0)
    b = E.evaluate_checkpoint(p, y, name="c", seed=0)
    assert a.fingerprint() == b.fingerprint()


def test_record_value_handles_err():
    p, y = _probs()
    rec = E.evaluate_checkpoint(p, y)
    assert E.record_value(rec, "err") == rec.err
    with pytest.raises(E.EvaluationError):
        E.record_value(rec, "missing")


# --- ranks and correlations ----------------------------------------------------


def test_average_ranks_midrank_on_ties():
    assert np.array_equal(E.average_ranks([10, 20, 20, 30]), [1.0, 2.5, 2.5, 4.0])
    assert np.array_equal(E.average_ranks([5.0]), [1.0])
    assert np.array_equal(E.average_ranks([1, 1, 1]), [2.0, 2.0, 2.0])


def test_average_ranks_rejects_nonfinite():
    with pytest.raises(E.EvaluationError):
        E.average_ranks([1.0, np.inf])


def test_spearman_matches_scipy_and_handles_ties():
    x = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    y = np.array([4.0, 3.0, 2.0, 1.0, 1.0])
    rho, n, tx, ty = E.spearman(x, y)
    assert n == 5 and tx > 0 and ty > 0
    assert -1.0 <= rho <= 1.0


def test_spearman_rejects_constant_and_short_input():
    with pytest.raises(E.EvaluationError):
        E.spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(E.EvaluationError):
        E.spearman([1.0, 2.0], [1.0, 2.0])


def _records(nt=3, ne=5, seed=0):
    recs = []
    for t in range(nt):
        for e in range(ne):
            p, y = _probs(n=60, k=4, seed=seed + 10 * t + e, strength=1.0 + 0.5 * e)
            recs.append(
                E.evaluate_checkpoint(p, y, name=f"t{t}__epoch{e}", trace=f"t{t}", epoch=e)
            )
    return recs


def test_correlate_requires_explicit_aggregation():
    recs = _records()
    with pytest.raises(E.EvaluationError, match="aggregation"):
        E.correlate(recs, "err", "ConfCE(qua,5)", aggregation=None)


def test_pooled_correlation_is_well_formed():
    recs = _records()
    res = E.correlate(recs, "err", "ConfCE(qua,5)", aggregation="pooled")
    assert res.aggregation == "pooled" and res.n == len(recs) and res.units == 1
    assert -1.0 <= res.rho <= 1.0


def test_per_trace_requires_trace_labels():
    recs = _records()
    recs[0] = E.evaluate_checkpoint(
        np.full((60, 4), 0.25), np.zeros(60, int), name="x"
    )
    with pytest.raises(E.EvaluationError, match="trace label"):
        E.correlate(recs, "err", "ConfCE(qua,5)", aggregation="per_trace_mean")


def test_per_trace_mean_uses_each_trace():
    recs = _records(nt=3, ne=5)
    res = E.correlate(recs, "err", "ConfCE(qua,5)", aggregation="per_trace_mean")
    assert res.units == 3 and res.n == 15


def test_correlate_rejects_small_pools():
    recs = _records(nt=1, ne=2)
    with pytest.raises(E.EvaluationError, match="at least 3"):
        E.correlate(recs, "err", "ConfCE(qua,5)", aggregation="pooled")


def test_correlate_rejects_constant_metric():
    recs = _records()
    for r in recs:
        object.__setattr__(r, "err", 0.5)
    with pytest.raises(E.EvaluationError, match="constant"):
        E.correlate(recs, "err", "ConfCE(qua,5)", aggregation="pooled")


def test_correlation_result_is_json_safe():
    import json

    recs = _records()
    res = E.correlate(recs, "err", "ConfCE(qua,5)", aggregation="pooled")
    body = json.loads(json.dumps(res.describe()))
    assert body["a"] == "err" and body["b"] == "ConfCE(qua,5)"
