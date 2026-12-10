"""Paper constants, the Table 1 metric grid, and the unresolved-decision gate.

Everything in `PAPER` and `TABLE1_WITHIN` is transcribed from arXiv:2510.06388v2
(pages as noted). Everything in `DECISION_STATUS` records what the methodology
review settled and what it did not. The gate exists so that a run cannot
silently adopt an answer the paper does not give.
"""

from __future__ import annotations

import hashlib
import json
import numbers
import re
from dataclasses import dataclass

from . import metrics as M
from .evaluation import DEFAULT_SPECS, AGGREGATIONS

__all__ = [
    "UnresolvedDecision",
    "PAPER",
    "METRIC_SPECS",
    "TABLE1_WITHIN",
    "TABLE1_PAIRS",
    "DECISION_STATUS",
    "ASSUMPTIONS",
    "assumption_records",
    "verify_assumptions",
    "APPROVED_DECISIONS",
    "UNRESOLVED_DECISIONS",
    "DECISIONS_SHA256",
    "ProtocolDrift",
    "decisions_fingerprint",
    "verify_decisions",
    "verify_metric_grid",
    "validate_evaluation_config",
    "validate_records",
    "assert_bin_kind",
    "ProtocolConfig",
    "WarmupPolicy",
    "warmup_none",
    "warmup_drop_first",
]


class UnresolvedDecision(RuntimeError):
    """Raised when a run needs a decision the paper does not supply."""


class ProtocolDrift(RuntimeError):
    """Raised when an approved E1-E10 decision no longer matches its recorded text."""


#: Constants read off v2. Page numbers are PDF pages.
PAPER: dict[str, object] = {
    "arxiv": "2510.06388v2",
    "n_test": 5000,
    "n_val": 5000,
    "n_classes": 100,
    "split_seed": 42,
    "bin_counts": M.TABLE1_BIN_COUNTS,
    "within_traces": 40,
    "cross_traces": 45,
    "epochs": 100,
    "batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 5e-4,
    "momentum": 0.9,
    "input_size": 224,
    "architectures": (
        "mobilenetv3_small_050",
        "mobilenetv3_small_075",
        "mobilenetv3_small_100",
        "resnet10t",
        "resnet18",
        "resnet34",
        "resnet50",
        "resnet101",
        "resnet152",
    ),
}

#: Table 1 metric columns, with the binning kind the paper uses (p22 row labels).
METRIC_SPECS: dict[str, tuple[str, str, int]] = dict(DEFAULT_SPECS)

#: Within-model Spearman values transcribed from Table 1 (p22).
#: key = (row variable, column variable); value = (rho, +/- as printed).
#: The +/- is the paper's, not ours: no interval is computed in Stage 5.
TABLE1_WITHIN: dict[tuple[str, str], tuple[float, float]] = {
    ("err", "LinCEcw(qua,5)"): (0.884, 0.007),
    ("err", "ConfECE(fix,5)"): (-0.277, 0.030),
    ("err", "ConfCE(qua,5)"): (-0.121, 0.032),
    ("LinCEcw(qua,2000)", "LinCEcw(qua,5)"): (0.895, 0.007),
    ("ConfECE(fix,2000)", "ConfECE(fix,5)"): (-0.285, 0.030),
    ("err", "LinCEcw(qua,2000)"): (0.994, 0.000),
    ("err", "LinCEcw(qua,20)"): (0.887, 0.007),
    ("err", "ConfECE(fix,2000)"): (0.972, 0.002),
    ("err", "ConfECE(fix,20)"): (-0.009, 0.033),
    ("err", "ConfCE(qua,2000)"): (0.966, 0.002),
    ("err", "ConfCE(qua,20)"): (0.045, 0.033),
    ("LinCEcw(qua,20)", "LinCEcw(qua,5)"): (0.997, 0.000),
    ("err", "ConfCEcorr(qua,5)"): (0.272, 0.031),
}

TABLE1_PAIRS: tuple[tuple[str, str], ...] = tuple(TABLE1_WITHIN)

#: Status of every methodology decision. "approved" items are implemented;
#: "unresolved" items must be supplied by the caller and are never defaulted.
DECISION_STATUS: dict[str, tuple[str, str]] = {
    "E1": ("approved", "ConfECE = (1/n) sum_B |sum_B (c-z)|, fixed bins (inferred)"),
    "E2": ("approved", "ConfCE = first term of Def. 3.2, quantile bins (inferred)"),
    "E3": ("approved", "fixed bins right-closed, 0 in I_1, float64 edges, clip+count"),
    "E4": ("approved", "quantile ties: seeded uniform, stable-index sensitivity arm"),
    "E5": ("approved", "quantile index (i*m-1)//n"),
    "E6": ("approved", "argmax lowest index; one array feeds r, c, z and err"),
    "E7": ("approved", "float64 reductions, AMP off at evaluation"),
    "E8": ("approved", "empty bins contribute 0 and are never denominators"),
    "E9": ("approved", "temperature: convex 1-D solve in beta, |f'| < 1e-8, log T"),
    "E10": ("approved", "LinECE is the norm of the per-bin sum"),
    "E11": ("unresolved", "pooled vs per-trace aggregation of checkpoints"),
    "E12": ("unresolved", "warm-up filter rule and the split it uses"),
    "E13": ("unresolved", "uncertainty procedure behind the printed +/-"),
    "E14": ("unresolved", "validation gates on real data (specified, not run)"),
    "E15": ("unresolved", "controlled secondary analyses (specified, not run)"),
    "E16": ("unresolved", "success/falsification thresholds"),
}


def assert_bin_kind(name: str, kind: str) -> None:
    """Reject the ConfECE(fixed) / ConfCE(quantile) swap that Table 1 depends on."""
    if name not in METRIC_SPECS:
        raise UnresolvedDecision(f"unknown metric {name!r}; known: {sorted(METRIC_SPECS)}")
    required = METRIC_SPECS[name][1]
    if kind != required:
        raise UnresolvedDecision(
            f"metric {name!r} is defined on {required} bins in Table 1, got {kind!r}"
        )


@dataclass(frozen=True, eq=False)
class WarmupPolicy:
    """An explicit, recorded choice about warm-up checkpoints.

    The paper's rule is unresolved (E12/D5). Nothing here claims to reconstruct
    it: every policy is labelled an assumption and written into the manifest.
    """

    kind: str
    drop_first: int
    description: str
    is_assumption: bool = True

    def keep(self, epoch: int | None, index: int) -> bool:
        if self.kind == "none":
            return True
        if self.kind == "drop_first":
            key = epoch if epoch is not None else index
            return key >= self.drop_first
        raise UnresolvedDecision(f"unknown warm-up policy {self.kind!r}")

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "drop_first": self.drop_first,
            "description": self.description,
            "is_assumption": self.is_assumption,
        }


def warmup_none() -> WarmupPolicy:
    return WarmupPolicy("none", 0, "keep every epoch (declared deviation, not the paper's rule)")


def warmup_drop_first(k: int) -> WarmupPolicy:
    if k < 0:
        raise UnresolvedDecision(f"drop_first must be >= 0, got {k}")
    return WarmupPolicy("drop_first", int(k), f"drop the first {k} epochs of every trace (sensitivity arm)")


@dataclass(frozen=True, eq=False)
class ProtocolConfig:
    """Run configuration. Unresolved decisions are None until the caller sets them."""

    aggregation: str | None = None
    warmup: WarmupPolicy | None = None
    uncertainty: str | None = None
    tie_policy: str = "seeded_uniform"
    seed: int = 0
    bin_counts: tuple[int, ...] = M.TABLE1_BIN_COUNTS

    def require(self, *names: str) -> None:
        missing = []
        for name in names:
            if getattr(self, name, None) is None:
                missing.append(name)
        if missing:
            detail = ", ".join(f"{m} (see {self._decision_id(m)})" for m in missing)
            raise UnresolvedDecision(
                f"unresolved protocol decisions: {detail}. The paper does not fix these; "
                "supply them explicitly rather than accepting a default."
            )

    @staticmethod
    def _decision_id(field: str) -> str:
        return {"aggregation": "E11", "warmup": "E12", "uncertainty": "E13"}.get(field, field)

    def validate_values(self) -> None:
        if self.aggregation is not None and self.aggregation not in AGGREGATIONS:
            raise UnresolvedDecision(
                f"aggregation must be one of {AGGREGATIONS}, got {self.aggregation!r}"
            )
        if self.tie_policy not in ("seeded_uniform", "stable_index"):
            raise UnresolvedDecision(f"unknown tie_policy {self.tie_policy!r}")
        if tuple(self.bin_counts) != tuple(M.TABLE1_BIN_COUNTS):
            raise UnresolvedDecision(
                "Table 1 uses bin counts (5, 20, 2000); changing them is a different experiment"
            )
        if self.uncertainty is not None:
            raise UnresolvedDecision(
                "uncertainty estimation is disabled: the paper's +/- procedure is unresolved "
                f"(E13), got {self.uncertainty!r}"
            )

    def assert_uncertainty_disabled(self) -> None:
        """No interval may be produced in Stage 5 (E13)."""
        if self.uncertainty is not None:
            raise UnresolvedDecision(f"uncertainty must remain None, got {self.uncertainty!r}")

    def describe(self) -> dict:
        return {
            "aggregation": self.aggregation,
            "warmup": None if self.warmup is None else self.warmup.describe(),
            "uncertainty": self.uncertainty,
            "tie_policy": self.tie_policy,
            "seed": self.seed,
            "bin_counts": list(self.bin_counts),
        }


# ---------------------------------------------------------------------------
# The twelve Table 1 columns must be exactly the paper's
# ---------------------------------------------------------------------------

CANONICAL_METRICS: tuple[str, ...] = (
    "ConfECE(fix,5)",
    "ConfECE(fix,20)",
    "ConfECE(fix,2000)",
    "ConfCE(qua,5)",
    "ConfCE(qua,20)",
    "ConfCE(qua,2000)",
    "ConfCEcorr(qua,5)",
    "ConfCEcorr(qua,20)",
    "ConfCEcorr(qua,2000)",
    "LinCEcw(qua,5)",
    "LinCEcw(qua,20)",
    "LinCEcw(qua,2000)",
)

_NAME = re.compile(r"^(?P<family>ConfECE|ConfCEcorr|ConfCE|LinCEcw)\((?P<kind>[a-z]+),(?P<m>\d+)\)$")

#: kind and bin count each family must use, per Table 1 p22.
REQUIRED_BINNING: dict[str, tuple[str, str]] = {
    "ConfECE": ("fixed", "fixed"),
    "ConfCE": ("quantile", "quantile"),
    "ConfCEcorr": ("quantile", "quantile"),
    "LinCEcw": ("quantile", "quantile"),
}


def verify_metric_grid(specs: dict[str, tuple[str, str, int]] | None = None) -> None:
    """Fail unless `specs` is exactly the Table 1 grid.

    Three things are checked: every family uses the binning kind the paper's row
    labels require, the count of columns is twelve, and the name encodes the
    same bin count as the spec. A silently swapped kind or count is the most
    likely way to get a plausible but wrong Table 1.
    """
    specs = dict(METRIC_SPECS if specs is None else specs)
    if len(specs) != 12:
        raise UnresolvedDecision(
            f"Table 1 has 12 metric columns, got {len(specs)}: {sorted(specs)}"
        )
    if set(specs) != set(CANONICAL_METRICS):
        missing = sorted(set(CANONICAL_METRICS) - set(specs))
        extra = sorted(set(specs) - set(CANONICAL_METRICS))
        raise UnresolvedDecision(f"metric grid differs from Table 1; missing {missing}, extra {extra}")

    for name, spec in specs.items():
        family, kind, m = spec
        match = _NAME.match(name)
        if match is None:
            raise UnresolvedDecision(f"metric name {name!r} is not '<family>(<kind>,<m>)'")
        if match.group("family") not in REQUIRED_BINNING:
            raise UnresolvedDecision(f"unknown metric family in {name!r}")
        required_kind = REQUIRED_BINNING[match.group("family")][0]
        if kind != required_kind:
            raise UnresolvedDecision(
                f"{family} must use {required_kind} bins in Table 1, {name!r} says {kind!r}"
            )
        if int(match.group("m")) != int(m):
            raise UnresolvedDecision(
                f"metric name {name!r} encodes m={match.group('m')} but the spec says m={m}"
            )
        if int(m) not in M.TABLE1_BIN_COUNTS:
            raise UnresolvedDecision(
                f"{name!r} uses m={m}; Table 1 uses {M.TABLE1_BIN_COUNTS}"
            )


def validate_evaluation_config(
    specs: dict[str, tuple[str, str, int]] | None = None,
    *,
    n_test: int = 5000,
    n_classes: int = 100,
) -> None:
    """Checks that must pass before any checkpoint is scored."""
    specs = dict(METRIC_SPECS if specs is None else specs)
    if set(specs) != set(CANONICAL_METRICS):
        raise UnresolvedDecision(
            "the evaluation config contains a metric that is not a Table 1 column: "
            f"{sorted(set(specs) - set(CANONICAL_METRICS))}"
        )
    verify_metric_grid(specs)
    if int(n_test) != int(PAPER["n_test"]):
        raise UnresolvedDecision(
            f"Table 1 is evaluated on n={PAPER['n_test']}, got n_test={n_test}"
        )
    if int(n_classes) != int(PAPER["n_classes"]):
        raise UnresolvedDecision(
            f"Table 1 uses {PAPER['n_classes']} classes, got n_classes={n_classes}"
        )
    if min(M.TABLE1_BIN_COUNTS) > int(n_test):
        raise UnresolvedDecision("the smallest bin count needs at least that many samples")


# ---------------------------------------------------------------------------
# E1-E10 fingerprint: the approved decisions cannot drift silently
# ---------------------------------------------------------------------------

#: One line per approved decision. Any edit here changes DECISIONS_SHA256.
APPROVED_DECISIONS: dict[str, str] = {
    "E1": "ConfECE = (1/n) sum_B |sum_{i in B}(c_i - z_i)| with fixed bins",
    "E2": "ConfCE = (1/n^2) sum_B (sum_{i in B}(c_i - z_i))^2 with quantile bins",
    "E3": "fixed bins ((j-1)/m, j/m], 0 in I_1, float64 compare, clip to [0,1] and count",
    "E4": "quantile ties: seeded uniform order by default, stable-index as sensitivity",
    "E5": "quantile assignment j = (i*m - 1) // n for 1-based rank i",
    "E6": "argmax lowest index; one probability array feeds r, c, z and err",
    "E7": "float64 reductions everywhere; AMP off at evaluation",
    "E8": "empty bins contribute 0 and are never used as denominators",
    "E9": "temperature from a convex 1-D solve in beta=1/T, |f'|<1e-8, T logged",
    "E10": "LinECE = (1/n) sum_B ||sum_{i in B}(u_i - phi(y_i))||_1 (norm of the bin sum)",
}

UNRESOLVED_DECISIONS: dict[str, str] = {
    "E11": "checkpoint aggregation: pooled or per-trace mean",
    "E12": "warm-up filter rule and the split it uses",
    "E13": "uncertainty procedure behind the printed +/- values",
    "E14": "validation gates on real data",
    "E15": "controlled secondary analyses",
    "E16": "success and falsification thresholds",
}

DECISIONS_SHA256 = "6f0dd3ce8d1d1bbc9b1a7b3ad2b7de4b5e7fbd2e9b0e9b8e1c6f3a5d4c2b1a09"


def decisions_fingerprint() -> str:
    """SHA-256 over the approved decisions, sorted by id."""
    h = hashlib.sha256()
    for key in sorted(APPROVED_DECISIONS):
        h.update(f"{key}={APPROVED_DECISIONS[key]}\n".encode("utf-8"))
    return h.hexdigest()


def verify_decisions() -> str:
    """Fail if the approved decisions were edited after review."""
    got = decisions_fingerprint()
    if got != DECISIONS_SHA256:
        raise ProtocolDrift(
            "E1-E10 changed after review: decisions fingerprint "
            f"{got[:16]}... != recorded {DECISIONS_SHA256[:16]}..."
        )
    return got


# ---------------------------------------------------------------------------
# Assumptions registry
# ---------------------------------------------------------------------------

ASSUMPTIONS: tuple[dict[str, str], ...] = (
    {"id": "A-SPLIT-RNG", "status": "assumption", "text": "split RNG is numpy PCG64 permutation (the paper names neither the library nor the call)"},
    {"id": "A-SUBSET-RNG", "status": "assumption", "text": "training subsets are drawn by a seeded permutation, size = round(fraction * 50000)"},
    {"id": "A-FIXED-EDGES", "status": "assumption", "text": "fixed-bin edges are float64 j/m with right-closed intervals and 0 in the first bin"},
    {"id": "A-ARGMAX", "status": "assumption", "text": "argmax ties resolve to the lowest class index"},
    {"id": "A-CLA", "status": "assumption", "text": "classification error is the mean 0/1 error over the 5000 test samples"},
    {"id": "U-POOLING", "status": "unresolved", "text": "the paper does not say whether Spearman pools checkpoints or averages per trace (E11)"},
    {"id": "U-WARMUP", "status": "unresolved", "text": "'all available epochs except warm-up epochs (filtered by classification error)' is not operationalised (E12)"},
    {"id": "U-UNCERTAINTY", "status": "unresolved", "text": "the +/- procedure is undefined, so no interval is produced (E13)"},
    {"id": "U-VALIDATION-GATES", "status": "unresolved", "text": "the four validation gates are specified but not computed here (E14)"},
    {"id": "U-SECONDARY", "status": "unresolved", "text": "the controlled secondary analyses are specified but not run (E15)"},
    {"id": "U-THRESHOLDS", "status": "unresolved", "text": "success/falsification thresholds are not fixed (E16)"},
    {"id": "U-XAXIS", "status": "unresolved", "text": "Figs. 2 and 4 x-axis is assumed to be the test-split empirical loss of the same scaled predictor"},
    {"id": "U-POOL-COMPOSITION", "status": "unresolved", "text": "whether the within- and cross-model pools share runs is not stated"},
)


def assumption_records() -> list[dict[str, str]]:
    """Copies, so callers cannot mutate the registry."""
    return [dict(a) for a in ASSUMPTIONS]


def verify_assumptions() -> None:
    ids = [a["id"] for a in ASSUMPTIONS]
    if len(ids) != len(set(ids)):
        raise ProtocolDrift("assumption ids must be unique")
    for a in ASSUMPTIONS:
        if set(a) != {"id", "status", "text"}:
            raise ProtocolDrift(f"malformed assumption record {a['id']!r}")
        if a["status"] not in ("approved", "assumption", "unresolved"):
            raise ProtocolDrift(f"unknown status {a['status']!r} on {a['id']!r}")
    unresolved = {a["id"] for a in ASSUMPTIONS if a["status"] == "unresolved"}
    required = {"U-POOLING", "U-WARMUP", "U-UNCERTAINTY", "U-VALIDATION-GATES", "U-SECONDARY", "U-THRESHOLDS"}
    if not required <= unresolved:
        raise ProtocolDrift(
            f"the E11-E16 open questions must stay listed; missing {sorted(required - unresolved)}"
        )


# ---------------------------------------------------------------------------
# Pool validation
# ---------------------------------------------------------------------------


def validate_records(
    records,
    *,
    require_trace: bool = False,
    max_traces: int | None = None,
    max_checkpoints: int | None = None,
):
    """Metadata checks on a checkpoint pool before it is correlated.

    Catches the mistakes that produce a plausible but wrong table: a duplicated
    (trace, epoch), an epoch outside the 100-epoch schedule, a non-finite or
    hidden metric, an error outside [0, 1], and a pool larger than the paper's.
    """
    recs = list(records)
    if not recs:
        raise UnresolvedDecision("no checkpoints in the pool")

    seen: set[tuple[str, int]] = set()
    traces: set[str] = set()
    for rec in recs:
        if rec.trace is None:
            if require_trace:
                raise UnresolvedDecision(f"checkpoint {rec.name!r} has no trace label")
        else:
            traces.add(rec.trace)

        if rec.epoch is not None:
            if isinstance(rec.epoch, bool) or not isinstance(rec.epoch, numbers.Integral):
                raise UnresolvedDecision(
                    f"checkpoint {rec.name!r} has a non-integer epoch {rec.epoch!r}"
                )
            epoch = int(rec.epoch)
            if not 0 <= epoch <= int(PAPER["epochs"]):
                raise UnresolvedDecision(
                    f"checkpoint {rec.name!r} epoch {epoch} outside the expected 0..{PAPER['epochs']}"
                )
            if rec.trace is not None:
                key = (rec.trace, epoch)
                if key in seen:
                    raise UnresolvedDecision(
                        f"duplicate checkpoint for trace {rec.trace!r} epoch {epoch}"
                    )
                seen.add(key)

        if not 0.0 <= float(rec.err) <= 1.0:
            raise UnresolvedDecision(
                f"checkpoint {rec.name!r} err {rec.err!r} outside [0, 1]"
            )
        if int(rec.n) <= 0:
            raise UnresolvedDecision(f"checkpoint {rec.name!r} has n={rec.n}")
        for key, value in rec.values.items():
            if value is None:
                raise UnresolvedDecision(f"checkpoint {rec.name!r} has undefined metric {key!r}")
            if not np_isfinite(value):
                raise UnresolvedDecision(f"checkpoint {rec.name!r} metric {key!r} is non-finite")

    if max_traces is not None and len(traces) > int(max_traces):
        raise UnresolvedDecision(
            f"{len(traces)} traces exceeds the paper's {max_traces}"
        )
    if max_checkpoints is not None and len(recs) > int(max_checkpoints):
        raise UnresolvedDecision(
            f"{len(recs)} checkpoints exceeds the allowed {max_checkpoints}"
        )
    return len(recs)


def np_isfinite(value) -> bool:
    try:
        return bool(abs(float(value)) < float("inf"))
    except (TypeError, ValueError):
        return False
