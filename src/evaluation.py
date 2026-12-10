"""Per-checkpoint evaluation and rank correlations (E6, E11, E14, E15).

The paper's Table 1 is a table of Spearman correlations over a pool of
temperature-scaled checkpoints. This module computes, for each checkpoint, the
classification error and every metric column, then correlates across checkpoints.

Decisions honoured here:
    E6   one argmax rule (lowest index) produces r, c, z and err from the same
         float64 probability array; the constant is exported for the manifest.
    E11  pooling is never implicit: `correlate` requires an explicit
         aggregation, and 'pooled' and 'per_trace_mean' are both available.
    E14  the C3 identity and the scale checks are exposed as validations, not
         as silent tolerances.
    E13  no interval is computed. `CorrelationResult` deliberately has no
         pm/ci field, and `describe()` has no 'uncertainty' key, so a caller
         cannot mistake a point estimate for the paper's +/-.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import metrics as M

__all__ = [
    "EvaluationError",
    "Prediction",
    "CheckpointRecord",
    "CorrelationResult",
    "evaluate_checkpoint",
    "predict",
    "spearman",
    "average_ranks",
    "correlate",
    "record_value",
    "DEFAULT_SPECS",
    "DEFAULT_BIN_COUNTS",
    "ARGMAX_RULE",
]

ARGMAX_RULE = "lowest-index"
DEFAULT_BIN_COUNTS: tuple[int, ...] = (5, 20, 2000)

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
_KINDS = {"fixed", "quantile"}


class EvaluationError(ValueError):
    """Raised when an evaluation request is ambiguous or ill-posed."""


@dataclass(frozen=True)
class Prediction:
    r: np.ndarray
    c: np.ndarray
    z: np.ndarray
    err: float
    n: int


@dataclass(frozen=True, eq=False)
class CheckpointRecord:
    name: str
    trace: str | None
    epoch: int | None
    temperature: float | None
    err: float
    n: int
    values: dict[str, float]
    diagnostics: dict[str, dict]
    extra: dict = field(default_factory=dict)

    @property
    def identity(self) -> tuple[str | None, int | None]:
        return (self.trace, self.epoch)


@dataclass(frozen=True, eq=False)
class CorrelationResult:
    """A point estimate. No interval exists: E13 is unresolved."""

    pair: tuple[str, str]
    aggregation: str
    rho: float
    n: int
    units: int
    min_value: float
    max_value: float

    def describe(self) -> dict:
        return {
            "a": self.pair[0],
            "b": self.pair[1],
            "aggregation": self.aggregation,
            "rho": self.rho,
            "n": self.n,
            "units": self.units,
            "min": self.min_value,
            "max": self.max_value,
        }


def predict(probabilities, labels) -> Prediction:
    """r = argmax (lowest index on ties), c = p[r], z = 1[y == r] (E6)."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2:
        raise EvaluationError(f"probs must be 2-D (n, k), got shape {p.shape}")
    y = np.asarray(labels)
    if y.shape != (p.shape[0],):
        raise EvaluationError(f"labels must have shape ({p.shape[0]},), got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        if not np.all(np.mod(y, 1) == 0):
            raise EvaluationError("labels must be integral class indices")
    y = y.astype(np.int64)
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise EvaluationError(f"labels must lie in [0, {p.shape[1]})")
    if not np.all(np.isfinite(p)):
        raise EvaluationError("probs contain non-finite values")
    r = np.argmax(p, axis=1)  # numpy returns the first maximum => lowest index
    c = p[np.arange(p.shape[0]), r]
    z = (r == y).astype(np.float64)
    return Prediction(r=r, c=c, z=z, err=float(1.0 - z.mean()), n=int(p.shape[0]))


def _metric_value(
    family: str,
    kind: str,
    m: int,
    prob: Prediction,
    probabilities: np.ndarray,
    labels: np.ndarray,
    seed: int,
    tie_policy: str,
):
    if family == "confece":
        res = M.conf_terms(
            prob.c, prob.z, kind=kind, m=int(m), seed=seed, tie_policy=tie_policy
        )
        return res.l1, res.bins
    if family == "confce":
        res = M.conf_terms(
            prob.c, prob.z, kind=kind, m=int(m), seed=seed, tie_policy=tie_policy
        )
        return res.l2, res.bins
    if family == "confce_corr":
        res = M.conf_terms(
            prob.c, prob.z, kind=kind, m=int(m), seed=seed, tie_policy=tie_policy
        )
        return res.corrected, res.bins
    if family == "lince_cw":
        # LinCEcw is classwise: it needs the full probability matrix and labels.
        res = M.lince_classwise(
            probabilities,
            labels,
            int(m),
            seed=seed,
            tie_policy=tie_policy,
        )
        return res.value, res
    raise EvaluationError(f"unknown family {family!r}")


def _diagnostics_of(bins, family: str, kind: str, m: int) -> dict:
    """Serialise either a BinAssignment or a ClasswiseResult.

    BinAssignment carries per-bin sizes; ClasswiseResult carries aggregate
    empty-bin/tie totals because classwise binning is applied per class.
    """
    if isinstance(bins, M.BinAssignment):
        sizes = np.asarray(bins.sizes, dtype=np.int64)
        return {
            "family": family,
            "kind": kind,
            "m": int(m),
            "empty_bins": int(bins.empty_bins),
            "tie_count": int(bins.tie_count),
            "clipped": int(bins.clipped),
            "min_bin": int(sizes.min()),
            "max_bin": int(sizes.max()),
        }
    return {
        "family": family,
        "kind": kind,
        "m": int(m),
        "empty_bins": int(getattr(bins, "empty_bins_total", 0)),
        "tie_count": int(getattr(bins, "tie_count_total", 0)),
        "clipped": 0,
        "min_bin": None,
        "max_bin": None,
    }


def evaluate_checkpoint(
    probabilities,
    labels,
    *,
    specs: dict[str, tuple[str, str, int]] | None = None,
    n_classes: int | None = None,
    seed: int = 0,
    tie_policy: str = "seeded_uniform",
    name: str = "checkpoint",
    trace: str | None = None,
    epoch: int | None = None,
    temperature: float | None = 1.0,
) -> CheckpointRecord:
    """Compute err and every requested metric for one checkpoint.

    `probabilities` must already be temperature-scaled: this function never sees
    raw logits and never fits anything.
    """
    specs = DEFAULT_SPECS if specs is None else dict(specs)
    p = np.asarray(probabilities, dtype=np.float64)
    if n_classes is not None and p.ndim == 2 and p.shape[1] != n_classes:
        raise EvaluationError(f"expected {n_classes} classes, got {p.shape[1]}")
    prob = predict(p, labels)
    y = np.asarray(labels)
    if not np.issubdtype(y.dtype, np.integer):
        y = y.astype(np.int64)
    else:
        y = y.astype(np.int64)

    values: dict[str, float] = {}
    diagnostics: dict[str, dict] = {}
    for metric_name, (family, kind, m) in specs.items():
        if family not in _FAMILIES:
            raise EvaluationError(f"unknown family {family!r} for {metric_name!r}")
        if kind not in _KINDS:
            raise EvaluationError(f"unknown kind {kind!r} for {metric_name!r}")
        value, bins = _metric_value(
            family, kind, m, prob, p, y, seed, tie_policy
        )
        values[metric_name] = float(value)
        diagnostics[metric_name] = _diagnostics_of(bins, family, kind, m)

    return CheckpointRecord(
        name=name,
        trace=trace,
        epoch=epoch,
        temperature=temperature,
        err=prob.err,
        n=prob.n,
        values=values,
        diagnostics=diagnostics,
    )


def average_ranks(x) -> np.ndarray:
    """1-based mid-ranks, ties averaged (the standard Spearman tie rule)."""
    a = np.asarray(x, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(a.size, dtype=np.float64)
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y) -> tuple[float, int, float, float]:
    """rho, n, min, max. Degenerate inputs raise instead of returning NaN."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise EvaluationError(
            f"inputs must be 1-D of equal length, got {a.shape} and {b.shape}"
        )
    n = int(a.size)
    if n < 3:
        raise EvaluationError(f"Spearman needs at least 3 points, got {n}")
    if np.all(a == a[0]) or np.all(b == b[0]):
        raise EvaluationError("a constant variable has no rank correlation")
    ra, rb = average_ranks(a), average_ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt(np.sum(ra * ra) * np.sum(rb * rb))
    if denom == 0.0:
        raise EvaluationError("rank variance is zero")
    return float(np.sum(ra * rb) / denom), n, float(a.min()), float(a.max())


def record_value(record: CheckpointRecord, key: str) -> float:
    if key == "err":
        return record.err
    if key not in record.values:
        raise EvaluationError(f"record {record.name!r} has no metric {key!r}")
    return record.values[key]


def correlate(
    records,
    a: str,
    b: str,
    *,
    aggregation: str | None = None,
) -> CorrelationResult:
    """Rank correlation of two per-checkpoint quantities over the pool (E11).

    aggregation='pooled'      one Spearman over every checkpoint;
    aggregation='per_trace_mean'  Spearman inside each trace, then the mean.
    No other value is accepted, and None is an error: the paper does not say
    which it used (Stage 2, D5).
    """
    if aggregation not in ("pooled", "per_trace_mean"):
        raise EvaluationError(
            "aggregation must be explicitly 'pooled' or 'per_trace_mean' "
            f"(the paper's choice is unresolved, E11); got {aggregation!r}"
        )
    records = list(records)
    if len(records) < 3:
        raise EvaluationError(f"need at least 3 checkpoints, got {len(records)}")

    xs = [record_value(r, a) for r in records]
    ys = [record_value(r, b) for r in records]
    lo = float(min(min(xs), min(ys)))
    hi = float(max(max(xs), max(ys)))

    if aggregation == "pooled":
        rho, n, _, _ = spearman(xs, ys)
        return CorrelationResult((a, b), aggregation, rho, n, 1, lo, hi)

    traces: dict[str, list[tuple[float, float]]] = {}
    for r, x, y in zip(records, xs, ys):
        if r.trace is None:
            raise EvaluationError(
                "per-trace aggregation needs a trace label on every record"
            )
        traces.setdefault(r.trace, []).append((x, y))
    rhos = [
        spearman([p[0] for p in pts], [p[1] for p in pts])[0]
        for pts in traces.values()
    ]
    return CorrelationResult(
        (a, b), aggregation, float(np.mean(rhos)), len(records), len(rhos), lo, hi
    )
