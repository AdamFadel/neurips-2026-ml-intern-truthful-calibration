"""Tests for per-checkpoint metrics, tie handling and rank correlations.

The three identities checked here are the ones the methodology review proved:
C3 (ConfCE^corr - ConfCE = err/n), the quantile bin-size law at n=5000, and
the guaranteed empty fixed bins for ConfECE at m=2000.
"""

import numpy as np
import pytest
from scipy.stats import spearmanr

from src import evaluation as E
from src import metrics as M
from src.calibration import softmax

N, K = 2000, 5


def _probs(n=N, k=K, seed=0, strength=1.5):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    z = rng.standard_normal((n, k)) + strength * np.eye(k)[y]
    return softmax(z), y


def _rec(name, trace, epoch, err, values):
    return E.CheckpointRecord(
        name=name, trace=trace, epoch=epoch, temperature=1.0, err=err, n=10,
        values=values, diagnostics={},
    )


# --- evaluate_checkpoint ----------------------------------------------------


def test_err_matches_direct_argmax():
    p, y = _probs()
    rec = E.evaluate_checkpoint(p, y, specs={"ConfCE(qua,5)": ("confce", "quantile", 5)})
    assert np.isclose(rec.err, 1.0 - np.mean(np.argmax(p, axis=1) == y))
    assert rec.n == N


def test_default_specs_cover_table1_columns():
    p, y = _probs()
    rec = E.evaluate_checkpoint(p, y)
    assert set(rec.values) == set(E.DEFAULT_SPECS)
    assert all(np.isfinite(v) for v in rec.values.values())


def test_confce_correction_identity_per_bin_count():
    # C3: ConfCE^corr - ConfCE = err/n exactly, same bins, same argmax.
    p, y = _probs()
    for m in (5, 20, 2000):
        specs = {
            f"ConfCE(qua,{m})": ("confce", "quantile", m),
            f"ConfCEcorr(qua,{m})": ("confce_corr", "quantile", m),
        }
        rec = E.evaluate_checkpoint(p, y, specs=specs)
        diff = rec.values[f"ConfCEcorr(qua,{m})"] - rec.values[f"ConfCE(qua,{m})"]
        assert np.isclose(diff, rec.err / rec.n, rtol=0, atol=1e-14)


def test_fixed_2000_has_guaranteed_empty_bins():
    p, y = _probs()
    rec = E.evaluate_checkpoint(p, y, specs={"ConfECE(fix,2000)": ("confece", "fixed", 2000)})
    assert rec.diagnostics["ConfECE(fix,2000)"]["empty_bins"] >= 19


def test_quantile_bin_sizes_at_n5000():
    p, y = _probs(n=5000)
    rec = E.evaluate_checkpoint(p, y, specs={"ConfCE(qua,2000)": ("confce", "quantile", 2000)})
    diag = rec.diagnostics["ConfCE(qua,2000)"]
    assert diag["min_bin"] == 2 and diag["max_bin"] == 3
    assert diag["empty_bins"] == 0


def test_repeated_probabilities_are_counted_as_ties():
    rng = np.random.default_rng(0)
    base, _ = _probs(n=20, k=K)
    p = np.tile(base, (100, 1))  # 2000 rows drawn from 20 distinct rows
    y = rng.integers(0, K, p.shape[0])
    rec = E.evaluate_checkpoint(p, y, specs={"ConfCE(qua,20)": ("confce", "quantile", 20)})
    assert rec.diagnostics["ConfCE(qua,20)"]["tie_count"] > 0


def test_tie_seed_is_deterministic_and_effective_when_ties_exist():
    # Continuous float64 probabilities carry no exact ties, so changing the seed
    # cannot change the ordering. The seed test therefore needs tied reports.
    # 50 distinct rows x 40 copies: tie blocks of 40 do not divide bins of 100,
    # so the order inside a tie block genuinely changes the bin contents.
    rng = np.random.default_rng(0)
    base = softmax(rng.standard_normal((50, K)))
    p = np.repeat(base, 40, axis=0)
    y = rng.integers(0, K, p.shape[0])
    specs = {"ConfCE(qua,20)": ("confce", "quantile", 20)}

    a = E.evaluate_checkpoint(p, y, specs=specs, seed=3)
    b = E.evaluate_checkpoint(p, y, specs=specs, seed=3)
    c = E.evaluate_checkpoint(p, y, specs=specs, seed=4)

    assert a.values == b.values          # same seed, same bytes
    assert a.diagnostics["ConfCE(qua,20)"]["tie_count"] > 0
    assert a.values != c.values          # different seed, different tie order

    # With no ties at all, the seed is irrelevant and must not perturb results.
    q, yq = _probs()
    d = E.evaluate_checkpoint(q, yq, specs=specs, seed=3)
    e = E.evaluate_checkpoint(q, yq, specs=specs, seed=4)
    assert d.values == e.values


def test_tie_policies_agree_on_bin_sizes():
    p, y = _probs()
    specs = {"ConfCE(qua,20)": ("confce", "quantile", 20)}
    a = E.evaluate_checkpoint(p, y, specs=specs, tie_policy="seeded_uniform")
    b = E.evaluate_checkpoint(p, y, specs=specs, tie_policy="stable_index")
    assert a.diagnostics["ConfCE(qua,20)"]["min_bin"] == b.diagnostics["ConfCE(qua,20)"]["min_bin"]
    assert a.diagnostics["ConfCE(qua,20)"]["empty_bins"] == 0


def test_unknown_family_or_kind_is_rejected():
    p, y = _probs()
    with pytest.raises(E.EvaluationError, match="family"):
        E.evaluate_checkpoint(p, y, specs={"x": ("nope", "fixed", 5)})
    with pytest.raises(E.EvaluationError, match="kind"):
        E.evaluate_checkpoint(p, y, specs={"x": ("confce", "tercile", 5)})


def test_label_validation():
    p, y = _probs()
    bad = y.copy()
    bad[0] = K
    with pytest.raises(E.EvaluationError, match="labels"):
        E.evaluate_checkpoint(p, bad, specs={})


# --- boundary values and empty bins (E3, E8) --------------------------------


def test_fixed_bin_boundaries_are_right_closed():
    c = np.array([0.0, 0.2, 0.4, 1.0])
    bins = M.assign_fixed(c, 5)
    # 0 in I_1, 0.2 closes I_1, 0.4 closes I_2, 1.0 closes I_5.
    assert bins.bin_index.tolist() == [0, 0, 1, 4]
    assert bins.sizes.tolist() == [2, 1, 0, 0, 1]


def test_out_of_range_reports_are_clipped_and_counted():
    bins = M.assign_fixed(np.array([-0.5, 0.5, 1.5]), 2)
    assert bins.clipped == 2
    # E3: bins are (0, 0.5] and (0.5, 1.0]; 0.5 closes the first.
    assert bins.bin_index.tolist() == [0, 0, 1]
    assert bins.sizes.tolist() == [2, 1]


def test_empty_bins_contribute_zero():
    # One bin holds everything; the other contributes an empty sum.
    c = np.array([0.9, 0.9, 0.9, 0.9])
    z = np.array([1.0, 0.0, 1.0, 0.0])
    res = M.conf_terms(c, z, kind="fixed", m=2000)
    assert res.bins.empty_bins >= 1990
    assert np.isfinite(res.l1) and np.isfinite(res.l2)


# --- ranks and correlations ------------------------------------------------


def test_average_ranks_midranks_ties():
    assert E.average_ranks(np.array([10.0, 20.0, 20.0, 30.0])).tolist() == [1.0, 2.5, 2.5, 4.0]


def test_spearman_perfect_and_reversed():
    x = np.arange(10, dtype=float)
    assert np.isclose(E.spearman(x, x)[0], 1.0)
    assert np.isclose(E.spearman(x, -x)[0], -1.0)


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(0)
    a = np.round(rng.standard_normal(80), 1)
    b = np.round(rng.standard_normal(80), 1)
    rho, n, _, _ = E.spearman(a, b)
    assert n == 80
    assert np.isclose(rho, spearmanr(a, b).statistic, atol=1e-12)


def test_spearman_needs_three_points():
    with pytest.raises(E.EvaluationError, match="at least 3"):
        E.spearman(np.array([1.0, 2.0]), np.array([1.0, 2.0]))


def test_spearman_rejects_constant_variable():
    with pytest.raises(E.EvaluationError, match="constant"):
        E.spearman(np.ones(5), np.arange(5.0))


def test_correlate_requires_explicit_aggregation():
    recs = [_rec(f"c{i}", "t0", i, 0.1 * i, {"x": float(i)}) for i in range(5)]
    with pytest.raises(E.EvaluationError, match="aggregation"):
        E.correlate(recs, "err", "x", aggregation=None)
    with pytest.raises(E.EvaluationError, match="aggregation"):
        E.correlate(recs, "err", "x", aggregation="average")


def test_pooled_and_per_trace_differ():
    # Simpson's paradox by construction: rho = +1 inside each trace, but the
    # trace with the largest errors has the smallest x, so pooling reverses it.
    recs = []
    for i, err in enumerate([0.1, 0.2, 0.3]):
        recs.append(_rec(f"a{i}", "A", i, err, {"x": 0.10 + 0.01 * i}))
    for i, err in enumerate([0.4, 0.5, 0.6]):
        recs.append(_rec(f"b{i}", "B", i, err, {"x": 0.05 + 0.01 * i}))
    pooled = E.correlate(recs, "err", "x", aggregation="pooled")
    per_trace = E.correlate(recs, "err", "x", aggregation="per_trace_mean")
    assert per_trace.rho == 1.0 and per_trace.units == 2
    assert abs(pooled.rho - per_trace.rho) > 0.5


def test_per_trace_requires_labels():
    recs = [_rec(f"c{i}", None, i, 0.1 * i, {"x": float(i)}) for i in range(5)]
    with pytest.raises(E.EvaluationError, match="trace"):
        E.correlate(recs, "err", "x", aggregation="per_trace_mean")


def test_correlate_min_n_guard():
    recs = [_rec(f"c{i}", "t", i, 0.1 * i, {"x": float(i)}) for i in range(2)]
    with pytest.raises(E.EvaluationError, match="at least 3"):
        E.correlate(recs, "err", "x", aggregation="pooled")


def test_record_value_unknown_key():
    rec = _rec("c", "t", 0, 0.1, {"x": 1.0})
    with pytest.raises(E.EvaluationError, match="no metric"):
        E.record_value(rec, "missing")


def test_no_invented_uncertainty_field():
    recs = [_rec(f"c{i}", "t", i, 0.1 * i, {"x": float(i)}) for i in range(5)]
    result = E.correlate(recs, "err", "x", aggregation="pooled")
    assert not hasattr(result, "pm") and not hasattr(result, "ci")
    assert "uncertainty" not in result.describe()


# --- predict (E6) ------------------------------------------------------------


def test_predict_returns_argmax_confidence_and_correctness():
    p, y = _probs()
    pred = E.predict(p, y)
    r = np.argmax(p, axis=1)
    assert np.array_equal(pred.r, r)
    assert np.allclose(pred.c, p[np.arange(len(y)), r])
    assert np.array_equal(pred.z, (r == y).astype(float))
    assert np.isclose(pred.err, 1.0 - pred.z.mean())
    assert pred.n == p.shape[0]


def test_predict_breaks_argmax_ties_by_lowest_index():
    p = np.array([[0.5, 0.5], [0.2, 0.8]])
    y = np.array([0, 1])
    pred = E.predict(p, y)
    assert pred.r.tolist() == [0, 1]
    assert pred.z.tolist() == [1.0, 1.0]
    assert E.ARGMAX_RULE == "lowest-index"


def test_predict_rejects_bad_inputs():
    p, y = _probs()
    with pytest.raises(E.EvaluationError, match="labels"):
        E.predict(p, y[:-1])
    with pytest.raises(E.EvaluationError, match="probs"):
        E.predict(p[0], y)


def test_default_bin_counts_are_table1():
    assert E.DEFAULT_BIN_COUNTS == (5, 20, 2000)
    used = {spec[2] for spec in E.DEFAULT_SPECS.values()}
    assert used == set(E.DEFAULT_BIN_COUNTS)
