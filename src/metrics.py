"""Binning and calibration-error functionals for arXiv:2510.06388v2.

Implemented definitions (page numbers are PDF pages of the v2 paper):

    LinCE       (1/n^2) * sum_B || sum_{i in B} (u_i - phi(y_i)) ||_2^2   Def. 2.1 p5   [Paper]
    LinECE      (1/n)   * sum_B || sum_{i in B} (u_i - phi(y_i)) ||_1     Def. 2.1 p5   [Paper]
    LinCE^cw    (1/k)   * sum_r LinCE_{phi_r, B_r}(P[:, r]; 1[y = r])     p6            [Paper]
    ConfCE      (1/n^2) * sum_B ( sum_{i in B} (c_i - z_i) )^2           (E2)          [Inferred]
    ConfECE     (1/n)   * sum_B | sum_{i in B} (c_i - z_i) |              (E1)          [Inferred]
    ConfCE^corr ConfCE + (1/n) * (1 - mean(z))                            Def. 3.2 p6   [Paper]
    err         1 - mean(z)                                              Def. B.6 p14  [Paper]

Approved decisions E1-E10 (docs/DECISIONS.md) are binding here:

    E3  fixed bins are right-closed ((j-1)/m, j/m] with 0 in I_1, edges are
        float64 arange(1, m+1)/m, values are clipped to [0, 1] and counted,
        and c = 1.0 lands in the last bin.
    E4  quantile ties are broken by a seeded uniform random key
        ("seeded_uniform", primary) or by input order ("stable_index",
        sensitivity arm only).
    E5  quantile bin of the 1-based rank i is (i*m - 1) // n, which equals
        ceil(i*m/n) - 1, i.e. the paper's (j-1)n/m < i <= jn/m.
    E7  every reduction is float64.
    E8  an empty bin contributes 0; bin sizes are never a denominator.
    E10 LinECE is the norm of the per-bin sum, not the sum of per-sample norms.

This module never chooses a bin count or a binning kind. The caller, or
`protocol.METRIC_SPECS`, supplies both; `protocol.assert_bin_kind` rejects the
ConfECE(fixed) / ConfCE(quantile) swap that Table 1 depends on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "BinningKind",
    "TiePolicy",
    "MetricsError",
    "BinAssignment",
    "ClasswiseResult",
    "ConfResult",
    "assign_fixed",
    "assign_quantile",
    "quantile_bin_index",
    "bin_sums",
    "lince",
    "linece",
    "lince_classwise",
    "conf_terms",
    "confece_fixed",
    "confce_quantile",
    "confce_corrected",
    "classification_error",
    "TABLE1_BIN_COUNTS",
]

BinningKind = Literal["fixed", "quantile"]
TiePolicy = Literal["seeded_uniform", "stable_index"]

#: Bin counts used by Table 1 (p22). "2k" means 2000.
TABLE1_BIN_COUNTS: tuple[int, ...] = (5, 20, 2000)


class MetricsError(ValueError):
    """Raised when an input would silently change a paper definition."""


# ---------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BinAssignment:
    """A realised partition of the n samples into m bins.

    Attributes
    ----------
    kind        "fixed" or "quantile".
    m           number of bins (5, 20 or 2000 for Table 1).
    n           number of samples.
    bin_index   (n,) int64 in [0, m).
    sizes       (m,) int64; may contain zeros (empty bins).
    clipped     count of reports clipped into [0, 1] (fixed bins only).
    tie_count   samples whose report equals another sample's report.
    tie_blocks  number of distinct report values that occur more than once.
    policy      tie policy used (quantile only).
    seed        seed used for the tie policy (quantile only).
    """

    kind: BinningKind
    m: int
    n: int
    bin_index: np.ndarray
    sizes: np.ndarray
    clipped: int = 0
    tie_count: int = 0
    tie_blocks: int = 0
    policy: str | None = None
    seed: int | None = None

    @property
    def empty_bins(self) -> int:
        return int(np.count_nonzero(self.sizes == 0))

    @property
    def max_bin(self) -> int:
        return int(self.sizes.max()) if self.sizes.size else 0


def _check_m(m: int) -> int:
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)):
        raise MetricsError(f"m must be an integer, got {type(m).__name__}")
    m = int(m)
    if m < 1:
        raise MetricsError(f"m must be >= 1, got {m}")
    return m


def _as_vector(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise MetricsError(f"{name} must be 1-D, got shape {a.shape}")
    if a.size == 0:
        raise MetricsError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise MetricsError(f"{name} contains non-finite values")
    return a


def _as_report(x, name: str) -> np.ndarray:
    """Accept a 1-D or 2-D report array; Definition 2.1 is vector-valued."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim not in (1, 2):
        raise MetricsError(f"{name} must be 1-D or 2-D, got shape {a.shape}")
    if a.size == 0:
        raise MetricsError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise MetricsError(f"{name} contains non-finite values")
    return a


def quantile_bin_index(ranks: np.ndarray, n: int, m: int) -> np.ndarray:
    """E5: bin of a 1-based rank under the paper's quantile rule (p5).

    The paper writes B_j = {i : (j-1)n/m < i <= jn/m} for 1-based ranks i.
    That is j = ceil(i*m/n), and as integer arithmetic: (i*m - 1) // n.
    """
    r = np.asarray(ranks, dtype=np.int64)
    if r.ndim != 1:
        raise MetricsError("ranks must be 1-D")
    if np.any(r < 1) or np.any(r > n):
        raise MetricsError(f"ranks must lie in [1, {n}]")
    return (r * m - 1) // n


def assign_fixed(u, m: int, *, clip: bool = True) -> BinAssignment:
    """Fixed equal-width bins on [0, 1] (p5), E3 convention.

    Intervals are ((j-1)/m, j/m] for j = 1..m with 0 in I_1. Edges are the
    float64 values arange(1, m+1)/m, compared with `side="left"`, so a report
    exactly on an edge belongs to the bin that closes at that edge.
    """
    m = _check_m(m)
    u = _as_vector(u, "u")

    clipped = 0
    if clip:
        clipped = int(np.count_nonzero(u < 0.0) + np.count_nonzero(u > 1.0))
        u = np.clip(u, 0.0, 1.0)
    elif np.any(u < 0.0) or np.any(u > 1.0):
        raise MetricsError("report outside [0, 1] with clip=False")

    edges = np.arange(1, m + 1, dtype=np.float64) / float(m)
    idx = np.searchsorted(edges, u, side="left").astype(np.int64)
    np.clip(idx, 0, m - 1, out=idx)
    sizes = np.bincount(idx, minlength=m).astype(np.int64)
    return BinAssignment("fixed", m, int(u.size), idx, sizes, clipped=clipped)


def assign_quantile(
    u,
    m: int,
    *,
    tie_policy: str = "seeded_uniform",
    seed: int = 0,
) -> BinAssignment:
    """Quantile bins by rank (p5), E4 tie policy and E5 index arithmetic.

    Ties are real here: after temperature scaling many confidences collide in
    float32, and the rank rule cannot order them without an extra criterion.
    `seeded_uniform` draws one uniform key per sample and sorts by (u, key);
    `stable_index` keeps the input order. Both are outcome-independent, which
    is what truthfulness (Thms 3.1, 3.3) requires.
    """
    m = _check_m(m)
    u = _as_vector(u, "u")
    n = int(u.size)
    if m > n:
        raise MetricsError(f"quantile binning requires m <= n, got m={m}, n={n}")

    if tie_policy == "seeded_uniform":
        rng = np.random.default_rng(seed)
        jitter = rng.random(n)
        order = np.lexsort((jitter, u))
    elif tie_policy == "stable_index":
        order = np.argsort(u, kind="stable")
    else:
        raise MetricsError(
            f"unknown tie_policy {tie_policy!r}; expected 'seeded_uniform' or 'stable_index'"
        )

    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(1, n + 1, dtype=np.int64)
    idx = quantile_bin_index(ranks, n, m)
    sizes = np.bincount(idx, minlength=m).astype(np.int64)

    _, counts = np.unique(u, return_counts=True)
    tie_blocks = int(np.count_nonzero(counts > 1))
    tie_count = int(n - counts.size)

    return BinAssignment(
        "quantile",
        m,
        n,
        idx,
        sizes,
        clipped=0,
        tie_count=tie_count,
        tie_blocks=tie_blocks,
        policy=tie_policy,
        seed=int(seed),
    )


def bin_sums(v, bins: BinAssignment) -> np.ndarray:
    """Per-bin sums of v (n,) -> (m,) or (n, d) -> (m, d). E8: empty bin = 0."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim not in (1, 2):
        raise MetricsError(f"v must be 1-D or 2-D, got shape {v.shape}")
    if v.shape[0] != bins.n:
        raise MetricsError(f"v has {v.shape[0]} rows but the binning has {bins.n}")
    if v.ndim == 1:
        return np.bincount(bins.bin_index, weights=v, minlength=bins.m).astype(np.float64)
    out = np.zeros((bins.m, v.shape[1]), dtype=np.float64)
    np.add.at(out, bins.bin_index, v)
    return out


# ---------------------------------------------------------------------------
# Definition 2.1, p5
# ---------------------------------------------------------------------------


def _row_sq_norm(S: np.ndarray) -> np.ndarray:
    return S * S if S.ndim == 1 else np.einsum("ij,ij->i", S, S)


def lince(u, phi_y, bins: BinAssignment) -> float:
    """LinCE = (1/n^2) sum_B ||sum_{i in B}(u_i - phi(y_i))||_2^2  [Paper p5].

    The squared norm applies to the *bin sum*; it is not a sum of squared
    residuals. That distinction is the whole truthfulness argument (Thm 3.1).
    """
    u = _as_report(u, "u")
    p = np.asarray(phi_y, dtype=np.float64)
    if p.shape != u.shape:
        raise MetricsError(f"phi_y shape {p.shape} != u shape {u.shape}")
    S = bin_sums(u - p, bins)
    return float(_row_sq_norm(S).sum() / float(bins.n) ** 2)


def linece(u, phi_y, bins: BinAssignment) -> float:
    """LinECE = (1/n) sum_B ||sum_{i in B}(u_i - phi(y_i))||_1  [Paper p5].

    E10: this is the norm of the per-bin sum. The common misreading,
    (1/n) sum_B sum_{i in B} ||.||_1, collapses to a binning-free average and
    must not be used.
    """
    u = _as_report(u, "u")
    p = np.asarray(phi_y, dtype=np.float64)
    if p.shape != u.shape:
        raise MetricsError(f"phi_y shape {p.shape} != u shape {u.shape}")
    S = bin_sums(u - p, bins)
    return float(np.abs(S).sum() / float(bins.n))


@dataclass(frozen=True, eq=False)
class ClasswiseResult:
    """LinCE^cw plus the per-class breakdown used for diagnostics."""

    value: float
    per_class: np.ndarray
    n: int
    k: int
    m: int
    empty_bins_total: int
    tie_count_total: int


def lince_classwise(
    P,
    y,
    m: int,
    *,
    tie_policy: str = "seeded_uniform",
    seed: int = 0,
) -> ClasswiseResult:
    """LinCE^cw = (1/k) sum_r LinCE_{phi_r, B_r}(P[:, r]; 1[y = r])  [Paper p6].

    For each class r the scalar property is phi_r(y) = 1[y = r], and the
    binning rule is recomputed on that class's column over *all* n samples.
    Bin boundaries therefore differ from class to class.
    """
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2:
        raise MetricsError(f"P must be 2-D (n, k), got shape {P.shape}")
    n, k = P.shape
    if n == 0 or k == 0:
        raise MetricsError("P must be non-empty")
    if not np.all(np.isfinite(P)):
        raise MetricsError("P contains non-finite values")

    y = np.asarray(y)
    if y.shape != (n,):
        raise MetricsError(f"y must have shape ({n},), got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        if not np.all(np.mod(y, 1) == 0):
            raise MetricsError("y must be integral class indices")
    y = y.astype(np.int64)
    if np.any(y < 0) or np.any(y >= k):
        raise MetricsError(f"y must lie in [0, {k})")

    targets = np.equal(y[:, None], np.arange(k, dtype=np.int64)[None, :]).astype(np.float64)
    per_class = np.empty(k, dtype=np.float64)
    empty_total = 0
    ties_total = 0
    for r in range(k):
        col = P[:, r]
        bins = assign_quantile(col, m, tie_policy=tie_policy, seed=seed)
        per_class[r] = lince(col, targets[:, r], bins)
        empty_total += bins.empty_bins
        ties_total += bins.tie_count

    return ClasswiseResult(
        value=float(per_class.mean()),
        per_class=per_class,
        n=n,
        k=k,
        m=int(m),
        empty_bins_total=int(empty_total),
        tie_count_total=int(ties_total),
    )


# ---------------------------------------------------------------------------
# Confidence errors, p6-p7
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ConfResult:
    """Both confidence aggregations on ONE bin assignment, plus the correction.

    Keeping l1, l2 and `correction` on a shared binning is what makes the exact
    identity ConfCE^corr - ConfCE = err/n (C3) testable rather than asserted.
    """

    kind: BinningKind
    m: int
    n: int
    l1: float
    l2: float
    correction: float
    bins: BinAssignment

    @property
    def corrected(self) -> float:
        return self.l2 + self.correction


def conf_terms(
    c,
    z,
    *,
    kind: BinningKind,
    m: int,
    tie_policy: str = "seeded_uniform",
    seed: int = 0,
) -> ConfResult:
    """Compute both confidence aggregations for one binning kind and count."""
    c = _as_vector(c, "c")
    z = _as_vector(z, "z")
    if c.shape != z.shape:
        raise MetricsError(f"c shape {c.shape} != z shape {z.shape}")
    if np.any(z < 0.0) or np.any(z > 1.0) or np.any(z != np.round(z)):
        raise MetricsError("z must be a 0/1 correctness indicator")

    if kind == "fixed":
        bins = assign_fixed(c, m)
    elif kind == "quantile":
        bins = assign_quantile(c, m, tie_policy=tie_policy, seed=seed)
    else:
        raise MetricsError(f"unknown binning kind {kind!r}")

    n = bins.n
    S = bin_sums(c - z, bins)
    l1 = float(np.abs(S).sum() / n)
    l2 = float((S * S).sum() / (n ** 2))
    correction = float((1.0 - z.mean()) / n)
    return ConfResult(kind, m, n, l1, l2, correction, bins)


def confece_fixed(c, z, m: int) -> float:
    """ConfECE = (1/n) sum_B |sum_{i in B}(c_i - z_i)|, fixed bins (E1, [Inf])."""
    return conf_terms(c, z, kind="fixed", m=m).l1


def confce_quantile(c, z, m: int, *, tie_policy: str = "seeded_uniform", seed: int = 0) -> float:
    """ConfCE = (1/n^2) sum_B (sum_{i in B}(c_i - z_i))^2, quantile bins (E2, [Inf])."""
    return conf_terms(c, z, kind="quantile", m=m, tie_policy=tie_policy, seed=seed).l2


def confce_corrected(
    c, z, m: int, *, tie_policy: str = "seeded_uniform", seed: int = 0
) -> float:
    """ConfCE^corr = ConfCE + (1/n)(1 - mean(z))  [Paper, Def. 3.2 p6]."""
    return conf_terms(c, z, kind="quantile", m=m, tie_policy=tie_policy, seed=seed).corrected


def classification_error(z) -> float:
    """err = 1 - mean(z), z_i = 1[y_i = argmax_r p_i]  [Paper, Def. B.6 p14]."""
    z = _as_vector(z, "z")
    if np.any(z < 0.0) or np.any(z > 1.0) or np.any(z != np.round(z)):
        raise MetricsError("z must be a 0/1 correctness indicator")
    return float(1.0 - z.mean())
