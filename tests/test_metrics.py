"""Unit tests for src/metrics.py (approved decisions E1-E10).

Tiers:
  1. hand-calculated closed forms, written longhand in the docstring;
  2. structural edge cases: ties, empty bins, repeated probabilities, boundaries;
  3. property checks (bounds C7, bin sizes C8, monotone invariance);
  4. validation: bad inputs must raise rather than silently change a definition.

Every expected value below is derived on paper, not by running the code.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src import metrics as M

# ---------------------------------------------------------------------------
# 1. Fixed bins: E3 convention
# ---------------------------------------------------------------------------


def test_fixed_bins_right_closed_with_zero_in_first():
    """(0, 0.2] is bin 1, so 0.2 -> bin 0 (0-based) and 0.2000001 -> bin 1."""
    bins = M.assign_fixed([0.0, 0.2, 0.2000001, 1.0], m=5)
    assert bins.kind == "fixed"
    assert bins.bin_index.tolist() == [0, 0, 1, 4]
    assert bins.sizes.tolist() == [2, 1, 0, 0, 1]
    assert bins.clipped == 0


def test_fixed_bin_c_equals_one_goes_to_last_bin():
    """E3: confidence 1.0 (float32 saturation) must land in bin m, not out of range."""
    bins = M.assign_fixed([1.0, 1.0, 0.9999999], m=2000)
    assert bins.bin_index.tolist() == [1999, 1999, 1999]
    assert bins.sizes.sum() == 3


def test_fixed_bins_clip_and_count():
    """Reports outside [0,1] are clipped into range and counted (E3)."""
    bins = M.assign_fixed([-0.5, 1.5, 0.5], m=2)
    assert bins.bin_index.tolist() == [0, 1, 0]
    assert bins.clipped == 2


def test_fixed_bins_reject_out_of_range_without_clipping():
    with pytest.raises(M.MetricsError, match="outside \\[0, 1\\]"):
        M.assign_fixed([1.2], m=5, clip=False)


def test_fixed_bins_guaranteed_empty_bins_at_2000():
    """c >= 1/k = 0.01, so the 19 bins closing at or below 0.01 are always empty."""
    rng = np.random.default_rng(0)
    c = rng.uniform(0.01, 0.99, size=500)
    bins = M.assign_fixed(c, m=2000)
    assert bins.empty_bins >= 19
    assert bins.sizes.sum() == 500


def test_fixed_bin_edges_are_float64_divisions():
    """Edges are arange(1,m+1)/m in float64; j/m is a bin boundary, not a gap."""
    m = 7
    bins = M.assign_fixed(np.arange(1, m + 1) / m, m=m)
    assert bins.bin_index.tolist() == list(range(m))


# ---------------------------------------------------------------------------
# 2. Quantile bins: E4 tie policy, E5 index arithmetic
# ---------------------------------------------------------------------------


def test_quantile_bin_index_matches_paper_rule():
    """E5: (i*m - 1)//n must equal ceil(i*m/n) - 1 for every rank."""
    n, m = 5000, 2000
    ranks = np.arange(1, n + 1)
    got = M.quantile_bin_index(ranks, n, m)
    expected = np.ceil(ranks * m / n).astype(np.int64) - 1
    assert got.tolist() == expected.tolist()


def test_quantile_sizes_n5000_m2000_are_2_and_3():
    """C8: 1000 bins of 2 and 1000 of 3, none empty."""
    rng = np.random.default_rng(1)
    u = rng.standard_normal(5000)
    bins = M.assign_quantile(u, m=2000)
    assert bins.sizes.sum() == 5000
    assert set(bins.sizes.tolist()) == {2, 3}
    assert int(np.count_nonzero(bins.sizes == 2)) == 1000
    assert int(np.count_nonzero(bins.sizes == 3)) == 1000
    assert bins.empty_bins == 0
    assert bins.bin_index.min() == 0 and bins.bin_index.max() == 1999


@pytest.mark.parametrize("m", [5, 20, 2000])
def test_quantile_no_empty_bins_for_table1_counts(m):
    rng = np.random.default_rng(2)
    u = rng.random(5000)
    bins = M.assign_quantile(u, m=m)
    assert bins.empty_bins == 0
    assert bins.sizes.min() >= 5000 // m


def test_quantile_requires_m_le_n():
    with pytest.raises(M.MetricsError, match="m <= n"):
        M.assign_quantile(np.arange(5.0), m=6)


def test_quantile_tie_policy_reproducible():
    """Same seed and same input order must give a bit-identical assignment (E4)."""
    u = np.array([0.4] * 10)
    a = M.assign_quantile(u, m=5, tie_policy="seeded_uniform", seed=0)
    b = M.assign_quantile(u, m=5, tie_policy="seeded_uniform", seed=0)
    assert np.array_equal(a.bin_index, b.bin_index)
    # which sample lands in which bin is randomised among ties; the multiset is fixed
    assert sorted(a.bin_index.tolist()) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_quantile_tie_policy_changes_only_tie_order():
    """A different seed may permute members within a bin, never the bin sizes."""
    u = np.array([0.4] * 10)
    a = M.assign_quantile(u, m=5, seed=0)
    b = M.assign_quantile(u, m=5, seed=1)
    assert a.sizes.tolist() == b.sizes.tolist()
    assert a.tie_count == 9 and a.tie_blocks == 1


def test_stable_index_policy_keeps_input_order():
    u = np.array([0.5, 0.5, 0.5, 0.5])
    bins = M.assign_quantile(u, m=2, tie_policy="stable_index")
    assert bins.bin_index.tolist() == [0, 0, 1, 1]
    assert bins.policy == "stable_index"


def test_quantile_counts_ties():
    bins = M.assign_quantile([1.0, 1.0, 2.0], m=1)
    assert bins.tie_count == 1
    assert bins.tie_blocks == 1


def test_quantile_m_equals_n_gives_singletons():
    bins = M.assign_quantile([0.3, 0.1, 0.2], m=3)
    assert bins.sizes.tolist() == [1, 1, 1]


def test_unknown_tie_policy_raises():
    with pytest.raises(M.MetricsError, match="unknown tie_policy"):
        M.assign_quantile([0.1, 0.2], m=1, tie_policy="lexicographic")


# ---------------------------------------------------------------------------
# 3. LinCE / LinECE: Definition 2.1, p5
# ---------------------------------------------------------------------------


def test_lince_is_norm_of_bin_sum_not_sum_of_squared_residuals():
    """Hand calculation, one bin, n = 2.

    u = [0.6, 0.6], phi = [1, 0]  ->  v = [-0.4, +0.6], sum(v) = 0.2.
    LinCE = 0.2^2 / 2^2 = 0.04 / 4 = 0.01.
    The wrong 'mean squared residual' reading would give (0.16+0.36)/4 = 0.13.
    """
    bins = M.assign_quantile([0.6, 0.6], m=1, tie_policy="stable_index")
    got = M.lince([0.6, 0.6], [1.0, 0.0], bins)
    assert got == pytest.approx(0.01, rel=0, abs=1e-15)
    assert got != pytest.approx(0.13, rel=0, abs=1e-12)


def test_lince_at_m_equals_n_is_mean_loss_over_n():
    """C5 at m = n: each bin is a singleton, so LinCE = (1/n) * mean(v^2).

    v = [0.1, -0.5, -0.1, 0.3]; sum v^2 = 0.36; LinCE = 0.36 / 16 = 0.0225.
    """
    u = [0.1, 0.5, 0.9, 0.3]
    phi = [0.0, 1.0, 1.0, 0.0]
    bins = M.assign_quantile(u, m=4, tie_policy="stable_index")
    assert M.lince(u, phi, bins) == pytest.approx(0.0225, rel=0, abs=1e-15)


def test_lince_two_bin_hand_calculation():
    """Fixed m=2 on u=[0.3,0.6,0.9,0.95], phi=[1,0,1,0].

    bin0 (<=0.5): 0.3-1 = -0.7                     -> 0.49
    bin1 (>0.5):  (0.6-0) + (0.9-1) + (0.95-0) = 1.45 -> 2.1025
    LinCE = (0.49 + 2.1025) / 16 = 0.16203125
    """
    u = [0.3, 0.6, 0.9, 0.95]
    phi = [1.0, 0.0, 1.0, 0.0]
    bins = M.assign_fixed(u, m=2)
    assert M.lince(u, phi, bins) == pytest.approx(0.16203125, rel=0, abs=1e-15)


def test_lince_multidimensional_reports():
    """Definition 2.1 is vector-valued; the squared norm must span dimensions."""
    u = np.array([[0.2, 0.4], [0.6, 0.1]])
    phi = np.array([[1.0, 0.0], [0.0, 1.0]])
    bins = M.assign_quantile(u[:, 0], m=1)
    # v = [[-0.8, 0.4], [0.6, -0.9]]; col sums = [-0.2, -0.5]; ||.||^2 = 0.29
    assert M.lince(u, phi, bins) == pytest.approx(0.29 / 4, rel=0, abs=1e-15)


def test_linece_is_norm_of_bin_sum():
    """E10 / S1-1 regression.

    One bin, c = [0.9, 0.2], z = [1, 0]: sum(c - z) = -0.1 + 0.2 = 0.1.
    LinECE = 0.1 / 2 = 0.05.
    The S1 formula (mean of per-sample norms) gives (0.1 + 0.2) / 2 = 0.15.
    """
    bins = M.assign_fixed([0.9, 0.2], m=1)
    got = M.linece([0.9, 0.2], [1.0, 0.0], bins)
    assert got == pytest.approx(0.05, rel=0, abs=1e-15)
    assert got != pytest.approx(0.15, rel=0, abs=1e-12)


def test_linece_does_not_depend_on_binning_only_under_the_wrong_reading():
    """The correct LinECE does depend on binning; the S1 form would not."""
    c = np.array([0.9, 0.2, 0.8, 0.3])
    z = np.array([1.0, 0.0, 0.0, 1.0])
    one = M.linece(c, z, M.assign_fixed(c, m=1))
    two = M.linece(c, z, M.assign_fixed(c, m=2))
    assert one != pytest.approx(two, rel=0, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. LinCE^cw, p6
# ---------------------------------------------------------------------------


def test_lincecw_hand_calculation_k3():
    """k=3, n=3, m=3 -> singleton bins, so each class contributes (1/9)*sum(v^2).

    P = [[0.6,0.3,0.1],[0.2,0.5,0.3],[0.1,0.2,0.7]], y = [0,1,2]
    class 0: v = [-0.4,  0.2,  0.1] -> sum v^2 = 0.21
    class 1: v = [ 0.3, -0.5,  0.2] -> sum v^2 = 0.38
    class 2: v = [ 0.1,  0.3, -0.3] -> sum v^2 = 0.19
    mean = (0.21+0.38+0.19)/3 / 9 = 0.78/27 = 0.028888...
    """
    P = np.array(
        [
            [0.6, 0.3, 0.1],
            [0.2, 0.5, 0.3],
            [0.1, 0.2, 0.7],
        ]
    )
    y = np.array([0, 1, 2])
    res = M.lince_classwise(P, y, m=3)
    assert res.value == pytest.approx(0.78 / 27, rel=0, abs=1e-15)
    assert res.per_class.tolist() == pytest.approx([0.21 / 9, 0.38 / 9, 0.19 / 9], rel=0, abs=1e-15)
    assert res.k == 3 and res.n == 3 and res.m == 3


def test_lincecw_bins_each_class_over_all_samples():
    """p6: the rule is applied to P[:, r] over all n rows, not only predicted rows."""
    rng = np.random.default_rng(3)
    P = rng.dirichlet(np.ones(4), size=40)
    y = rng.integers(0, 4, size=40)
    res = M.lince_classwise(P, y, m=5)
    manual = []
    for r in range(4):
        bins = M.assign_quantile(P[:, r], m=5)
        manual.append(M.lince(P[:, r], (y == r).astype(float), bins))
    assert res.per_class.tolist() == pytest.approx(manual, rel=0, abs=1e-18)
    assert res.value == pytest.approx(float(np.mean(manual)), rel=0, abs=1e-18)


def test_lincecw_rejects_bad_labels():
    P = np.full((3, 2), 0.5)
    with pytest.raises(M.MetricsError, match="must lie in"):
        M.lince_classwise(P, np.array([0, 1, 2]), m=2)


# ---------------------------------------------------------------------------
# 5. ConfECE / ConfCE / ConfCE^corr, E1-E2 and Def. 3.2
# ---------------------------------------------------------------------------


def test_confece_and_confce_hand_calculation_two_bins():
    """c = [0.9, 0.8, 0.3, 0.2], z = [1, 0, 0, 1], fixed m = 2.

    e = [-0.1, 0.8, 0.3, -0.8]
    bin0 (<=0.5): 0.3 - 0.8 = -0.5
    bin1 (>0.5): -0.1 + 0.8 = 0.7
    ConfECE = (0.5 + 0.7) / 4 = 0.3
    ConfCE  = (0.25 + 0.49) / 16 = 0.04625
    err/n   = (1 - 0.5) / 4 = 0.125  -> ConfCE^corr = 0.17125
    """
    c = [0.9, 0.8, 0.3, 0.2]
    z = [1.0, 0.0, 0.0, 1.0]
    res = M.conf_terms(c, z, kind="fixed", m=2)
    assert res.l1 == pytest.approx(0.3, rel=0, abs=1e-15)
    assert res.l2 == pytest.approx(0.04625, rel=0, abs=1e-15)
    assert res.correction == pytest.approx(0.125, rel=0, abs=1e-15)
    assert res.corrected == pytest.approx(0.17125, rel=0, abs=1e-15)


def test_confce_corrected_minus_confce_equals_err_over_n():
    """C3, exact identity, over random predictors and all Table 1 bin counts."""
    rng = np.random.default_rng(4)
    for m in (5, 20, 2000):
        c = rng.uniform(0.05, 1.0, size=5000)
        z = rng.integers(0, 2, size=5000).astype(float)
        res = M.conf_terms(c, z, kind="quantile", m=m)
        err = M.classification_error(z)
        assert res.corrected - res.l2 == pytest.approx(err / res.n, rel=1e-13, abs=1e-18)


def test_confce_corrected_equals_l2_plus_correction_when_bins_differ():
    """C3 holds when ConfCE and ConfCE^corr share bins (they must)."""
    rng = np.random.default_rng(5)
    c = rng.uniform(0.2, 0.95, size=200)
    z = (c > 0.6).astype(float)
    res = M.conf_terms(c, z, kind="quantile", m=20)
    assert res.corrected == pytest.approx(res.l2 + res.correction, rel=0, abs=1e-15)
    assert res.correction >= 0.0


def test_empty_bins_contribute_zero_and_are_never_a_denominator():
    """E8: with all confidence in one bin, ConfECE = |sum(e)| / n exactly."""
    c = np.full(100, 0.9)
    z = np.tile([1.0, 0.0], 50)
    res = M.conf_terms(c, z, kind="fixed", m=1000)
    assert res.bins.empty_bins == 999
    assert res.l1 == pytest.approx(abs(float(np.sum(c - z))) / 100.0, rel=0, abs=1e-15)


def test_repeated_probabilities_are_handled_without_error():
    """Two distinct confidence values, 50 copies each; bins must stay well formed."""
    c = np.repeat([0.9, 0.1], 50)
    z = np.tile(np.array([1.0, 0.0]), 50)
    res = M.conf_terms(c, z, kind="quantile", m=5)
    assert res.bins.sizes.tolist() == [20, 20, 20, 20, 20]
    assert res.bins.tie_count == 98
    assert np.isfinite(res.l1) and np.isfinite(res.l2)


def test_confce_quantile_uses_rank_bins_not_fixed_edges():
    """Quantile and fixed binning must disagree on a skewed confidence vector."""
    c = np.concatenate([np.full(90, 0.99), np.linspace(0.01, 0.5, 10)])
    z = np.tile([1.0, 0.0], 50)
    q = M.conf_terms(c, z, kind="quantile", m=5).l2
    f = M.conf_terms(c, z, kind="fixed", m=5).l2
    assert q != pytest.approx(f, rel=0, abs=1e-12)


def test_classification_error_matches_definition():
    assert M.classification_error([1.0, 0.0, 1.0, 1.0]) == pytest.approx(0.25, rel=0, abs=1e-15)


# ---------------------------------------------------------------------------
# 6. Structural invariants and properties
# ---------------------------------------------------------------------------


def test_lince_respects_c7_bound():
    """C7 with D = 1: LinCE <= max_bin / n for quantile bins."""
    rng = np.random.default_rng(6)
    for m in (5, 20, 2000):
        u = rng.random(5000)
        phi = rng.integers(0, 2, size=5000).astype(float)
        bins = M.assign_quantile(u, m=m)
        val = M.lince(u, phi, bins)
        assert val <= bins.max_bin / bins.n + 1e-15


def test_bin_sums_two_dimensional_shape_and_values():
    bins = M.assign_fixed([0.1, 0.2, 0.7], m=2)
    v = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]])
    out = M.bin_sums(v, bins)
    assert out.shape == (2, 2)
    assert out.tolist() == [[4.0, 6.0], [10.0, 20.0]]


def test_quantile_is_invariant_under_strictly_increasing_map_fixed_is_not():
    """C8: quantile bins depend on ranks only; fixed bins depend on values."""
    u = np.array([0.3, 0.6, 0.9, 0.95])
    t = u ** 3
    phi = np.array([1.0, 0.0, 1.0, 0.0])

    b_u = M.assign_quantile(u, m=2)
    b_t = M.assign_quantile(t, m=2)
    # the partition is preserved (ranks do not change); the metric itself is not invariant
    assert np.array_equal(b_u.bin_index, b_t.bin_index)

    f_u = M.lince(u, phi, M.assign_fixed(u, m=2))
    f_t = M.lince(t, phi, M.assign_fixed(t, m=2))
    assert f_u != pytest.approx(f_t, rel=0, abs=1e-12)


def test_determinism_bitwise():
    rng = np.random.default_rng(7)
    c = rng.uniform(0.05, 1.0, size=3000)
    z = rng.integers(0, 2, size=3000).astype(float)
    a = M.conf_terms(c, z, kind="quantile", m=2000, seed=11)
    b = M.conf_terms(c, z, kind="quantile", m=2000, seed=11)
    assert (a.l1, a.l2, a.correction) == (b.l1, b.l2, b.correction)
    assert np.array_equal(a.bins.bin_index, b.bins.bin_index)


@settings(max_examples=25, deadline=None)
@given(
    values=st.lists(st.floats(-1, 2, allow_nan=False, allow_infinity=False), min_size=1, max_size=200),
    m=st.sampled_from([5, 20]),
)
def test_quantile_sizes_are_floor_or_ceil(values, m):
    """C8: every bin holds floor(n/m) or ceil(n/m) samples; sizes sum to n."""
    u = np.asarray(values)
    if len(u) < m:
        return
    bins = M.assign_quantile(u, m=m)
    lo, hi = len(u) // m, -(-len(u) // m)
    assert bins.sizes.sum() == len(u)
    assert bins.sizes.min() >= lo
    assert bins.sizes.max() <= hi


# ---------------------------------------------------------------------------
# 7. Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda: M.assign_fixed([0.1, np.nan], m=5),
        lambda: M.assign_fixed([0.1, np.inf], m=5),
        lambda: M.assign_fixed(np.zeros((2, 2)), m=5),
        lambda: M.assign_fixed([], m=5),
        lambda: M.assign_fixed([0.5], m=0),
        lambda: M.assign_quantile([0.5], m=1, tie_policy="nope"),
        lambda: M.conf_terms([0.5], [0.5], kind="fixed", m=2),
        lambda: M.conf_terms([0.5], [0.0], kind="cubic", m=2),
        lambda: M.lince([0.5], [0.0, 1.0], M.assign_fixed([0.5], m=1)),
        lambda: M.bin_sums(np.zeros(3), M.assign_fixed([0.5], m=1)),
        lambda: M.quantile_bin_index(np.array([0]), 5, 2),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(M.MetricsError):
        call()


def test_table1_bin_counts_constant():
    assert M.TABLE1_BIN_COUNTS == (5, 20, 2000)
