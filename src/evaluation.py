"""Per-checkpoint evaluation: prediction, err, Table 1 metrics, correlations.

One `predict` call produces the argmax label, the confidence and the 0/1
correctness together, so err and every metric share a single tie rule (E6).
`evaluate_checkpoint` never sees logits and never fits anything: the caller
supplies temperature-scaled probabilities (E9 keeps fitting in calibration.py).
"""

from __future__ import annotations

import numpy as np

from . import metrics as M
from .metrics import BinAssignment, MetricError

try:  # scipy is a hard dependency of the metrics module, kept optional here for clarity
    from scipy.stats import spearmanr
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - scipy is required by metrics.py
    spearmanr = None
    _HAVE_SCIPY = False

__all__ = [
    "EvaluationError",
    "Prediction",
    "CheckpointRecord",
    "CorrelationResult",
    "ARGMAX_RULE",
    "DEFAULT_SPECS",
    "DEFAULT_BIN_COUNTS",
    "predict",
    "evaluate_checkpoint",
    "correlate",
    "aggregate",
    "AGGREGATIONS",
]


class EvaluationError(ValueError):
    """Raised for malformed probabilities, labels or configurations."""


#: E6. Recorded in the manifest; the single rule used by r, c, z and err.
ARGMAX_RULE = "lowest-index"

#: The twelve Table 1 columns and their (family, binning, m) per p22 row labels.
#: ConfECE is fixed-bin; ConfCE, ConfCEcorr and LinCEcw are quantile.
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

DEFAULT_BIN_COUNTS: tuple[int, ...] = (5, 20, 2000)

_FAMILIES = {"confece", "confce", "confce_corr", "lince_cw"}
_KINDS = {"fixed", "quantile"}


class Prediction(tuple):
    """(r, c, z, p) from one argmax rule. A named tuple for readability."""

    __slots__ = ()

    def __new__(cls, r, c, z, p):
        return tuple.__new__(cls, (np.asarray(r, dtype=np.int64),
                                   np.asarray(c, dtype=np.float64),
                                   np.asarray(z, dtype=np.float64),
                                   np.asarray(p, dtype=np.float64)))

    r = property(lambda self: self[0])
    c = property(lambda self: self[1])
    z = property(lambda self: self[2])
    p = property(lambda self: self[3])

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Prediction(n={self.r.size}, err={float(1 - self.z.mean()):.6f})"


def _as_probabilities(probabilities) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2:
        raise EvaluationError(f"probabilities must be (n, k), got shape {p.shape}")
    if p.shape[0] == 0 or p.shape[1] < 2:
        raise EvaluationError(f"probabilities need n>0 and k>=2, got {p.shape}")
    if not np.isfinite(p).all():
        raise EvaluationError("probabilities contain non-finite values")
    if (p < 0).any() or (p > 1).any():
        raise EvaluationError("probabilities outside [0, 1]")
    row_sums = p.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6, rtol=0):
        raise EvaluationError(
            f"probability rows must sum to 1 within 1e-6, got [{row_sums.min():.8f}, {row_sums.max():.8f}]"
        )
    return p


def _as_labels(labels, n: int, k: int) -> np.ndarray:
    y = np.asarray(labels)
    if y.ndim != 1 or y.shape[0] != n:
        raise EvaluationError(f"labels must be (n,) with n={n}, got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        raise EvaluationError(f"labels must be integers, got {y.dtype}")
    if y.min() < 0 or y.max() >= k:
        raise EvaluationError(f"labels must lie in [0, {k - 1}]")
    return y.astype(np.int64)


def predict(probabilities, labels, *, n_classes: int | None = None) -> Prediction:
    """E6: one argmax, lowest index, feeding r, c, z and err.

    `np.argmax` returns the first maximal index, so no separate tie handling is
    needed. `c_i = p_i[r_i]` and `z_i = 1[y_i == r_i]` come from the same array
    that produced the argmax; nothing is recomputed from a different dtype.
    """
    p = _as_probabilities(probabilities)
    if n_classes is not None and p.shape[1] != int(n_classes):
        raise EvaluationError(f"expected {n_classes} classes, got {p.shape[1]}")
    y = _as_labels(labels, p.shape[0], p.shape[1])
    r = np.argmax(p, axis=1)
    c = p[np.arange(p.shape[0]), r]
    z = (y == r).astype(np.float64)
    return Prediction(r, c, z, p)


def _diagnostics_of(bins) -> dict:
    """Bin summary for the record.

    `metrics.BinAssignment` carries arrays rather than a mapping, so the summary
    is built from its attributes. `sizes` is expected to be full length m (one
    entry per bin); if the class exposes only occupied bins, `empty_bins` must be
    taken from `n_bins - len(sizes)` instead.
    """
    if isinstance(bins, dict):
        return dict(bins)
    sizes = np.asarray(getattr(bins, "sizes", ()), dtype=np.int64)
    if sizes.size == 0:
        raise EvaluationError("bin assignment carries no bin sizes")
    return {
        "bins": int(sizes.size),
        "min_bin": int(sizes.min()),
        "max_bin": int(sizes.max()),
        "empty_bins": int(np.count_nonzero(sizes == 0)),
        "ties": int(getattr(bins, "ties", 0) or 0),
    }


def _metric_value(family: str, kind: str, m: int, pred: Prediction, seed: int, tie_policy: str):
    if family == "confece":
        return M.confece(pred.c, pred.z, m), None
    if family == "confce":
        return M.confce(pred.c, pred.z, m, seed=seed, tie_policy=tie_policy), None
    if family == "confce_corr":
        value, bins = M.confce_corrected(pred.c, pred.z, m, seed=seed, tie_policy=tie_policy)
        return value, bins
    if family == "lince_cw":
        value, bins = M.lince_cw(pred.p, pred.z, pred.r, m, seed=seed, tie_policy=tie_policy)
        return value, bins
    raise EvaluationError(f"unknown family {family!r}")


class CheckpointRecord:
    """One temperature-scaled checkpoint: err, the 12 metrics, and bin diagnostics."""

    __slots__ = ("name", "trace", "epoch", "temperature", "err", "n", "values", "diagnostics", "extra")

    def __init__(self, name, trace, epoch, temperature, err, n, values, diagnostics):
        self.name = name
        self.trace = trace
        self.epoch = epoch
        self.temperature = temperature
        self.err = float(err)
        self.n = int(n)
        self.values = dict(values)
        self.diagnostics = dict(diagnostics)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "trace": self.trace,
            "epoch": self.epoch,
            "temperature": self.temperature,
            "err": self.err,
            "n": self.n,
            "values": dict(self.values),
            "diagnostics": {k: dict(v) for k, v in self.diagnostics.items()},
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"CheckpointRecord(name={self.name!r}, err={self.err:.6f}, n={self.n})"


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

    values: dict[str, float] = {}
    diagnostics: dict[str, dict] = {}
    for metric_name, (family, kind, m) in specs.items():
        if family not in _FAMILIES:
            raise EvaluationError(f"unknown family {family!r} for {metric_name!r}")
        if kind not in _KINDS:
            raise EvaluationError(f"unknown kind {kind!r} for {metric_name!r}")
        if family == "confece" and kind != "fixed":
            raise EvaluationError(f"ConfECE is defined on fixed bins, got {kind!r}")
        if family in ("confce", "confce_corr", "lince_cw") and kind != "quantile":
            raise EvaluationError(f"{family} is defined on quantile bins, got {kind!r}")
        value, bins = _metric_value(family, kind, m, prob, seed, tie_policy)
        values[metric_name] = float(value)
        diagnostics[metric_name] = _diagnostics_of(bins)

    err = float(1.0 - prob.z.mean())
    return CheckpointRecord(
        name=name,
        trace=trace,
        epoch=epoch,
        temperature=temperature,
        err=err,
        n=int(prob.z.size),
        values=values,
        diagnostics=diagnostics,
    )


class CorrelationResult:
    """One Spearman pair. `n` is the pool size; no interval is produced (E13)."""

    __slots__ = ("var_a", "var_b", "rho", "n")

    def __init__(self, var_a: str, var_b: str, rho: float, n: int):
        self.var_a = var_a
        self.var_b = var_b
        self.rho = float(rho)
        self.n = int(n)

    def to_dict(self) -> dict:
        return {"var_a": self.var_a, "var_b": self.var_b, "rho": self.rho, "n": self.n}

    def __repr__(self) -> str:  # pragma: no cover
        return f"CorrelationResult({self.var_a!r}, {self.var_b!r}, rho={self.rho:.6f}, n={self.n})"


AGGREGATIONS = ("pooled", "per_trace")


def _series(records, aggregation: str, variable: str) -> np.ndarray:
    if aggregation == "pooled":
        return np.asarray([r.values[variable] for r in records], dtype=np.float64)
    if aggregation == "per_trace":
        traces: dict[str, list[float]] = {}
        for r in records:
            if r.trace is None:
                raise EvaluationError("per_trace aggregation needs every record to carry a trace")
            traces.setdefault(r.trace, []).append(float(r.values[variable]))
        return np.asarray([float(np.mean(v)) for _, v in sorted(traces.items())], dtype=np.float64)
    raise EvaluationError(f"unknown aggregation {aggregation!r}; use {AGGREGATIONS}")


def correlate(
    records,
    pairs,
    *,
    aggregation: str | None,
) -> list[CorrelationResult]:
    """Spearman (mid-ranks, scipy) for each (a, b) pair over one checkpoint pool.

    `aggregation` must be named: the paper does not say whether it pools
    checkpoints or averages per trace (E11), so no default is supplied.
    """
    if aggregation is None:
        raise EvaluationError(
            "aggregation is unresolved (E11): pass aggregation='pooled' or 'per_trace'"
        )
    if aggregation not in AGGREGATIONS:
        raise EvaluationError(f"unknown aggregation {aggregation!r}; use {AGGREGATIONS}")
    records = list(records)
    if not records:
        raise EvaluationError("no checkpoints to correlate")

    results = []
    for var_a, var_b in pairs:
        a = _series(records, aggregation, var_a)
        b = _series(records, aggregation, var_b)
        if a.size < 2:
            raise EvaluationError(
                f"need at least two observations for {var_a!r} vs {var_b!r}, got {a.size}"
            )
        if np.all(a == a[0]) or np.all(b == b[0]):
            raise EvaluationError(
                f"{var_a!r} vs {var_b!r} is degenerate: one variable is constant"
            )
        rho = float(spearmanr(a, b).statistic)
        if not np.isfinite(rho):
            raise EvaluationError(f"non-finite Spearman for {var_a!r} vs {var_b!r}")
        results.append(CorrelationResult(var_a, var_b, rho, a.size))
    return results


def aggregate(records, *, aggregation: str | None, pairs):
    """Convenience wrapper: correlate over the given records."""
    return correlate(records, pairs, aggregation=aggregation)
