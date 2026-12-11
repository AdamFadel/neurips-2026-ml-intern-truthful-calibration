"""Per-checkpoint metric vectors and rank correlations.

Pipeline for one checkpoint: probabilities -> prediction, confidence and
correctness -> classification error -> the Table 1 metrics -> (across
checkpoints) a rank correlation.

Assumptions, stated rather than buried
--------------------------------------
E6   One argmax rule (lowest index on ties) produces r_i, c_i, z_i and err
     from a single float64 array, so ConfCE^corr - ConfCE = err/n holds
     exactly (C3).
E4   Quantile ties use a seeded uniform key by default; `stable_index` is the
     sensitivity arm. Both are deterministic for a fixed seed.
E3   Fixed-bin conventions live in metrics.assign_fixed (right-closed, 0 in
     I_1, clip + count).
E7   All reductions are float64.

Deliberately unresolved, never defaulted
----------------------------------------
E11  Checkpoint aggregation. `correlate` has no default: the caller names
     "pooled" or "per_trace_mean". The paper states neither (Stage 2, E11).
E12  Warm-up filtering. This module does not filter. Records keep `trace` and
     `epoch` so the caller can apply an explicit policy; no rule is assumed.
E13  Uncertainty. No interval is produced anywhere in this module.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from . import metrics as M

__all__ = [
    "EvaluationError",
    "DEFAULT_SPECS",
    "DEFAULT_BIN_COUNTS",
    "Prediction",
    "CheckpointRecord",
    "CorrelationResult",
    "predict",
    "evaluate_checkpoint",
    "average_ranks",
    "spearman",
    "correlate",
    "record_value",
    "AGGREGATIONS",
    "ARGMAX_RULE",
]


class EvaluationError(ValueError):
    """Raised when a metric, a record or an aggregation is not well defined."""


#: Bin counts used by Table 1 (p22). "2k" means 2000.
DEFAULT_BIN_COUNTS: tuple[int, ...] = M.TABLE1_BIN_COUNTS

#: argmax rule exported for the manifest (E6).
ARGMAX_RULE = "lowest-index"

#: name -> (family, binning kind, bin count). The 12 metric columns of Table 1.
DEFAULT_SPECS: dict[str, tuple[str, str, int]] = {
    "ConfECE(fix,5)": ("confece", "fixed", 5),
    "ConfECE(fix,20)": ("confece", "fixed", 20),
    "ConfECE(fix,2000)": ("confece", "fixed", 2000),
    "ConfCE(qua,5)": ("confce", "quantile", 5),
    "ConfCE(qua,20)": ("confce", "quantile", 20),
    "ConfCE(qua,2000)": ("confce", "quantile", 2000),
    "ConfCEcorr(qua,5)": ("confce_corr", "quantile", 5),
    "ConfCEcorr(qua,20)": ("confce_corr", "quantile", 20),
    "ConfCEcorr(qua,2000)": ("confce_corr", "quantile", 2000),
    "LinCEcw(qua,5)": ("lince_cw", "quantile", 5),
    "LinCEcw(qua,20)": ("lince_cw", "quantile", 20),
    "LinCEcw(qua,2000)": ("lince_cw", "quantile", 2000),
}

_FAMILIES = {"confece", "confce", "confce_corr", "lince_cw"}


# ---------------------------------------------------------------------------
# Step 1: predictions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Prediction:
    """Per-sample prediction, confidence and correctness, plus test error."""

    r: np.ndarray
    c: np.ndarray
    z: np.ndarray
    err: float

    @property
    def n(self) -> int:
        return int(self.r.size)


def predict(probs, labels) -> Prediction:
    """argmax -> r_i, c_i = p_i[r_i], z_i = 1[y_i = r_i], err = 1 - mean(z)."""
    P = np.asarray(probs, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] == 0:
        raise EvaluationError(f"probs must be 2-D (n, k), got shape {P.shape}")
    if not np.all(np.isfinite(P)):
        raise EvaluationError("probs contain non-finite values")
    n, k = P.shape

    y = np.asarray(labels)
    if y.shape != (n,):
        raise EvaluationError(f"labels must have shape ({n},), got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        if not np.all(np.mod(y, 1) == 0):
            raise EvaluationError("labels must be integral class indices")
    y = y.astype(np.int64)
    if np.any(y < 0) or np.any(y >= k):
        raise EvaluationError(f"labels must lie in [0, {k})")

    r = np.argmax(P, axis=1)  # first maximum == lowest index
    c = P[np.arange(n), r]
    z = (r == y).astype(np.float64)
    return Prediction(r=r, c=c, z=z, err=M.classification_error(z))


# ---------------------------------------------------------------------------
# Step 2: metrics and diagnostics for one checkpoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CheckpointRecord:
    """All Table 1 quantities for one checkpoint, plus binning diagnostics."""

    name: str
    trace: str | None
    epoch: int | None
    temperature: float | None
    err: float
    n: int
    values: dict[str, float]
    diagnostics: dict[str, dict]

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(
            f"{self.name}|{self.trace}|{self.epoch}|{self.temperature!r}|{self.err!r}".encode()
        )
        for key in sorted(self.values):
            h.update(f"{key}={self.values[key]!r}".encode())
        return h.hexdigest()


def _diag(bins: M.BinAssignment, family: str, kind: str, m: int) -> dict:
    """Summarise a BinAssignment without assuming it is a mapping.

    `BinAssignment` is a frozen dataclass with arrays and derived properties;
    it is deliberately not iterable and has no `.describe()`. The diagnostics
    therefore read its documented fields.
    """
    return {
        "family": family,
        "kind": kind,
        "m": int(m),
        "empty_bins": bins.empty_bins,
        "tie_count": bins.tie_count,
        "clipped": bins.clipped,
        "min_bin": int(bins.sizes.min()),
        "max_bin": int(bins.sizes.max()),
    }


def evaluate_checkpoint(
    probs,
    labels,
    *,
    specs: dict[str, tuple[str, str, int]] | None = None,
    name: str = "",
    trace: str | None = None,
    epoch: int | None = None,
    temperature: float | None = None,
    seed: int = 0,
    tie_policy: str = "seeded_uniform",
) -> CheckpointRecord:
    """Compute err and every metric in `specs` for one scaled checkpoint."""
    specs = dict(DEFAULT_SPECS if specs is None else specs)
    P = np.asarray(probs, dtype=np.float64)
    pred = predict(probs, labels)
    y = np.asarray(labels).astype(np.int64)
    n = int(P.shape[0])

    conf_cache: dict[tuple[str, int], M.ConfResult] = {}
    values: dict[str, float] = {}
    diagnostics: dict[str, dict] = {}

    for key in sorted(specs):
        family, kind, m = specs[key]
        if family not in _FAMILIES:
            raise EvaluationError(f"unknown metric family {family!r} for {key!r}")
        if kind not in ("fixed", "quantile"):
            raise EvaluationError(f"unknown binning kind {kind!r} for {key!r}")
        if int(m) < 1:
            raise EvaluationError(f"bin count must be >= 1 for {key!r}, got {m}")
        if kind == "quantile" and int(m) > n:
            raise EvaluationError(
                f"{key!r} needs at least {m} samples for quantile binning, got {n}"
            )

        if family == "lince_cw":
            res = M.lince_classwise(P, y, int(m), tie_policy=tie_policy, seed=seed)
            values[key] = res.value
            diagnostics[key] = {
                "family": family,
                "kind": kind,
                "m": int(m),
                "empty_bins": res.empty_bins_total,
                "tie_count": res.tie_count_total,
                "min_bin": None,
                "max_bin": None,
                "clipped": 0,
            }
            continue

        cache_key = (kind, int(m))
        if cache_key not in conf_cache:
            conf_cache[cache_key] = M.conf_terms(
                pred.c, pred.z, kind=kind, m=int(m), tie_policy=tie_policy, seed=seed
            )
        res = conf_cache[cache_key]
        values[key] = {
            "confece": res.l1,
            "confce": res.l2,
            "confce_corr": res.corrected,
        }[family]
        diagnostics[key] = _diag(res.bins, family, kind, int(m))

    return CheckpointRecord(
        name=name,
        trace=trace,
        epoch=epoch,
        temperature=temperature,
        err=pred.err,
        n=n,
        values=values,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Step 3: ranks and correlations
# ---------------------------------------------------------------------------


def average_ranks(x) -> np.ndarray:
    """1-based mid-ranks; ties share the average of the ranks they span."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise EvaluationError(f"x must be a non-empty 1-D array, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise EvaluationError("x contains non-finite values")
    n = a.size
    order = np.argsort(a, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _tie_fraction(x) -> float:
    a = np.asarray(x, dtype=np.float64)
    return float(1.0 - np.unique(a).size / a.size)


def spearman(x, y) -> tuple[float, int, float, float]:
    """Spearman rho via scipy (mid-ranks under ties).

    Returns (rho, n, tie_frac_x, tie_frac_y). Constant input is rejected rather
    than returned as NaN.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape:
        raise EvaluationError(f"x and y must have the same shape, got {a.shape} and {b.shape}")
    if a.ndim != 1 or a.size < 3:
        raise EvaluationError(f"need at least 3 paired values, got {a.size}")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise EvaluationError("x or y contains non-finite values")
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        raise EvaluationError("Spearman is undefined when one variable is constant")

    rho = float(spearmanr(a, b).statistic)
    if not np.isfinite(rho):
        raise EvaluationError("scipy returned a non-finite Spearman statistic")
    return rho, int(a.size), _tie_fraction(a), _tie_fraction(b)


@dataclass(frozen=True, eq=False)
class CorrelationResult:
    """One correlation row. `aggregation` records E11; `units` counts traces."""

    pair: tuple[str, str]
    aggregation: str
    rho: float
    n: int
    units: int
    tie_frac_a: float
    tie_frac_b: float
    notes: tuple[str, ...] = ()

    def describe(self) -> dict:
        return {
            "a": self.pair[0],
            "b": self.pair[1],
            "aggregation": self.aggregation,
            "rho": self.rho,
            "n": self.n,
            "units": self.units,
            "tie_frac_a": self.tie_frac_a,
            "tie_frac_b": self.tie_frac_b,
            "notes": list(self.notes),
        }


AGGREGATIONS = ("pooled", "per_trace_mean")


def record_value(rec: CheckpointRecord, key: str) -> float:
    if key == "err":
        return rec.err
    if key not in rec.values:
        raise EvaluationError(f"record {rec.name!r} has no metric {key!r}")
    return rec.values[key]


def correlate(
    records,
    key_a: str,
    key_b: str,
    *,
    aggregation: str,
    min_n: int = 3,
) -> CorrelationResult:
    """Rank correlation over checkpoints. E11 must be named; there is no default."""
    if aggregation not in AGGREGATIONS:
        raise EvaluationError(
            f"aggregation must be one of {AGGREGATIONS}, got {aggregation!r}. "
            "The paper does not state its aggregation (Stage 2, E11)."
        )
    recs = list(records)
    if len(recs) < min_n:
        raise EvaluationError(f"need at least {min_n} checkpoints, got {len(recs)}")

    a = np.array([record_value(r, key_a) for r in recs], dtype=np.float64)
    b = np.array([record_value(r, key_b) for r in recs], dtype=np.float64)

    if aggregation == "pooled":
        rho, n, ta, tb = spearman(a, b)
        return CorrelationResult(
            pair=(key_a, key_b),
            aggregation="pooled",
            rho=rho,
            n=n,
            units=1,
            tie_frac_a=ta,
            tie_frac_b=tb,
        )

    traces: dict[str, list[int]] = {}
    for i, rec in enumerate(recs):
        if rec.trace is None:
            raise EvaluationError("per_trace_mean requires every record to carry a trace label")
        traces.setdefault(rec.trace, []).append(i)

    rhos = []
    used = 0
    for trace in sorted(traces):
        idx = traces[trace]
        if len(idx) < min_n:
            continue
        rho, _, _, _ = spearman(a[idx], b[idx])
        rhos.append(rho)
        used += 1

    if not rhos:
        raise EvaluationError(f"no trace has at least {min_n} checkpoints")

    return CorrelationResult(
        pair=(key_a, key_b),
        aggregation="per_trace_mean",
        rho=float(np.mean(np.array(rhos, dtype=np.float64))),
        n=int(a.size),
        units=used,
        tie_frac_a=_tie_fraction(a),
        tie_frac_b=_tie_fraction(b),
        notes=(f"mean of {used} per-trace Spearman values",),
    )
