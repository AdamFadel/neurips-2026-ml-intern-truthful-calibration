"""Paper constants, the Table 1 metric grid, and the gate on open decisions.

This module is deliberately opinionated: the paper leaves E11-E16 unresolved
(Stage 2, section E) and this project does not fill them in silently. Anything
that depends on an unresolved decision raises `UnresolvedDecision` unless the
caller supplies a value explicitly and the value is recorded in the manifest.

E1-E10 are pinned by a SHA-256 digest so that editing an approved decision
breaks the build rather than changing the meaning of a published result.
"""

from __future__ import annotations

import hashlib
import json
import numbers
from dataclasses import dataclass, replace

__all__ = [
    "UnresolvedDecision",
    "ProtocolDrift",
    "PAPER",
    "METRIC_SPECS",
    "TABLE1_WITHIN",
    "TABLE1_PAIRS",
    "DECISION_STATUS",
    "APPROVED_DECISIONS",
    "UNRESOLVED_DECISIONS",
    "DECISIONS_SHA256",
    "decisions_fingerprint",
    "verify_decisions",
    "ProtocolConfig",
    "WarmupPolicy",
    "warmup_none",
    "warmup_drop_first",
    "assert_bin_kind",
    "verify_metric_grid",
    "validate_evaluation_config",
    "validate_records",
    "ASSUMPTIONS",
    "assumption_records",
    "verify_assumptions",
]


class UnresolvedDecision(ValueError):
    """A protocol decision the paper does not make (Stage 2, E11-E16)."""


class ProtocolDrift(RuntimeError):
    """An approved decision or the assumption registry changed since review."""


PAPER = {
    "arxiv": "2510.06388v2",
    "table": "Table 1, p22, within-model column",
    "n_test": 5000,
    "n_val": 5000,
    "n_classes": 100,
    "split_seed": 42,
    "within_traces": 40,
    "cross_traces": 45,
    "epochs": 100,
    "bin_counts": (5, 20, 2000),
    "architectures": (
        "mobilenetv3_small_050", "mobilenetv3_small_075", "mobilenetv3_small_100",
        "resnet10t", "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
    ),
    "within_model": "mobilenetv3_small_100",
}

METRIC_SPECS: dict[str, tuple[str, str, int]] = {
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

# (rho, +/-) exactly as printed on p22; used for the delta column only.
TABLE1_WITHIN: dict[tuple[str, str], tuple[float, float]] = {
    ("err", "LinCEcw(qua,5)"): (0.884, 0.007),
    ("err", "ConfECE(fix,5)"): (-0.277, 0.030),
    ("err", "ConfCE(qua,5)"): (-0.121, 0.032),
    ("err", "ConfCEcorr(qua,5)"): (0.272, 0.031),
    ("LinCEcw(qua,2000)", "LinCEcw(qua,5)"): (0.895, 0.007),
    ("ConfECE(fix,2000)", "ConfECE(fix,5)"): (-0.285, 0.030),
    ("err", "LinCEcw(qua,2000)"): (0.994, 0.000),
    ("ConfECE(fix,2000)", "ConfECE(fix,20)"): (0.839, 0.011),
    ("err", "ConfCEcorr(qua,2000)"): (0.966, 0.002),
    ("err", "ConfCEcorr(qua,20)"): (0.045, 0.033),
    ("ConfECE(fix,20)", "ConfECE(fix,5)"): (0.990, 0.001),
    ("err", "ConfCE(qua,2000)"): (0.966, 0.002),
    ("err", "ConfCE(qua,20)"): (0.045, 0.033),
    ("LinCEcw(qua,20)", "LinCEcw(qua,5)"): (0.997, 0.000),
}

TABLE1_PAIRS: tuple[tuple[str, str], ...] = tuple(TABLE1_WITHIN)

DECISION_STATUS: dict[str, tuple[str, str]] = {
    "E1": ("approved", "ConfECE = (1/n) sum_B |sum_{i in B}(c_i - z_i)|, fixed bins"),
    "E2": ("approved", "ConfCE = first term of Def 3.2 with the same bins"),
    "E3": ("approved", "fixed bins right-closed, 0 in I_1, float64 edges"),
    "E4": ("approved", "seeded uniform tie order for quantile bins"),
    "E5": ("approved", "integer rank rule j = ceil(i*m/n)"),
    "E6": ("approved", "argmax lowest index; one array for r, c, z, err"),
    "E7": ("approved", "float64 metrics; AMP off at evaluation"),
    "E8": ("approved", "empty bins contribute 0"),
    "E9": ("approved", "convex 1-D beta solve, |f'| < 1e-8, log T"),
    "E10": ("approved", "LinECE is the norm of the per-bin sum"),
    "E11": ("unresolved", "pooled vs per-trace Spearman"),
    "E12": ("unresolved", "warm-up filter rule"),
    "E13": ("unresolved", "uncertainty procedure"),
    "E14": ("unresolved", "validation gates on real data"),
    "E15": ("unresolved", "controlled secondary analyses"),
    "E16": ("unresolved", "success/falsification thresholds"),
}

APPROVED_DECISIONS: dict[str, str] = {
    k: v[1] for k, v in DECISION_STATUS.items() if v[0] == "approved"
}
UNRESOLVED_DECISIONS: dict[str, str] = {
    k: v[1] for k, v in DECISION_STATUS.items() if v[0] == "unresolved"
}

DECISIONS_SHA256 = hashlib.sha256(
    json.dumps(APPROVED_DECISIONS, sort_keys=True).encode()
).hexdigest()


def decisions_fingerprint() -> str:
    return hashlib.sha256(
        json.dumps(APPROVED_DECISIONS, sort_keys=True).encode()
    ).hexdigest()


def verify_decisions() -> str:
    digest = decisions_fingerprint()
    if digest != DECISIONS_SHA256:
        raise ProtocolDrift(
            "E1-E10 changed since approval: the approved decision set no longer "
            f"matches {DECISIONS_SHA256[:12]}... (found {digest[:12]}...)"
        )
    return digest


@dataclass(frozen=True, eq=False)
class WarmupPolicy:
    """Which epochs enter the pool. `none` is an assumption, not the paper's rule."""

    drop_first: int = 0
    kind: str = "none"
    is_assumption: bool = True
    note: str = ""

    def keep(self, epoch: int, total: int) -> bool:
        return int(epoch) >= self.drop_first

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "drop_first": self.drop_first,
            "is_assumption": self.is_assumption,
            "note": self.note,
        }


def warmup_none() -> WarmupPolicy:
    return WarmupPolicy(
        drop_first=0,
        kind="none",
        is_assumption=True,
        note="E12 unresolved: the paper filters warm-up epochs by classification "
             "error but does not define the filter; no filter is applied and the "
             "choice is recorded in the manifest",
    )


def warmup_drop_first(n: int) -> WarmupPolicy:
    if int(n) < 0:
        raise UnresolvedDecision(f"drop_first must be non-negative, got {n}")
    return WarmupPolicy(
        drop_first=int(n),
        kind="drop_first",
        is_assumption=True,
        note="E12 substitute: a fixed number of leading epochs is dropped, which is "
             "one reading of a filter the paper never specifies",
    )


@dataclass
class ProtocolConfig:
    aggregation: str | None = None
    warmup: WarmupPolicy | None = None
    uncertainty: str | None = None
    tie_policy: str = "seeded_uniform"
    seed: int = 0
    bin_counts: tuple[int, ...] = PAPER["bin_counts"]

    def require(self, *names: str) -> None:
        missing = []
        for name in names:
            value = getattr(self, name, None)
            if value is None:
                missing.append(name)
        if missing:
            ids = {
                "aggregation": "E11", "warmup": "E12", "uncertainty": "E13",
                "bin_counts": "E1-E10", "tie_policy": "E4",
            }
            raise UnresolvedDecision(
                "unresolved protocol decisions: "
                + ", ".join(f"{n} ({ids.get(n, '?')})" for n in missing)
            )

    def validate_values(self) -> None:
        if self.aggregation not in (None, "pooled", "per_trace_mean"):
            raise UnresolvedDecision(
                f"aggregation {self.aggregation!r} is not one of the two reviewed options (E11)"
            )
        if tuple(self.bin_counts) != tuple(PAPER["bin_counts"]):
            raise UnresolvedDecision(
                f"bin counts {tuple(self.bin_counts)} are not the paper's {PAPER['bin_counts']}"
            )
        if self.tie_policy not in ("seeded_uniform", "stable_index"):
            raise UnresolvedDecision(f"tie_policy {self.tie_policy!r} is not reviewed (E4)")
        if self.uncertainty is not None:
            raise UnresolvedDecision(
                f"uncertainty {self.uncertainty!r} is not implementable: E13 is unresolved "
                "and no interval may be reported as the paper's"
            )

    def assert_uncertainty_disabled(self) -> None:
        if self.uncertainty is not None:
            raise UnresolvedDecision("uncertainty must remain None (E13)")

    def describe(self) -> dict:
        return {
            "aggregation": self.aggregation,
            "warmup": None if self.warmup is None else self.warmup.describe(),
            "uncertainty": self.uncertainty,
            "tie_policy": self.tie_policy,
            "seed": self.seed,
            "bin_counts": list(self.bin_counts),
        }

    def with_updates(self, **kwargs) -> "ProtocolConfig":
        return replace(self, **kwargs)


def assert_bin_kind(metric: str, kind: str) -> None:
    if metric not in METRIC_SPECS:
        raise UnresolvedDecision(f"unknown metric {metric!r}")
    expected = METRIC_SPECS[metric][1]
    if kind != expected:
        raise UnresolvedDecision(
            f"{metric} is defined on {expected} bins; refusing to evaluate it on {kind}"
        )


def verify_metric_grid(specs: dict[str, tuple[str, str, int]] | None = None) -> None:
    """Require exactly the twelve Table 1 columns, with their reviewed binning.

    A renamed family is not a cosmetic difference: it would silently turn a
    Table 1 column into a different experiment. Membership is therefore checked
    before family/kind/bin consistency.
    """
    specs = METRIC_SPECS if specs is None else dict(specs)
    if len(specs) != 12:
        raise UnresolvedDecision(f"Table 1 has 12 metric columns, got {len(specs)}")
    for name, spec in specs.items():
        if name not in METRIC_SPECS:
            raise UnresolvedDecision(
                f"unknown metric family/name {name!r}; not a Table 1 column"
            )
        family, kind, m = spec
        if family not in {"confece", "confce", "confce_corr", "lince_cw"}:
            raise UnresolvedDecision(f"unknown metric family {family!r} in {name!r}")
        if kind not in {"fixed", "quantile"}:
            raise UnresolvedDecision(f"unknown binning {kind!r} in {name!r}")
        if m not in PAPER["bin_counts"]:
            raise UnresolvedDecision(f"{name} uses m={m}, outside the Table 1 grid")
        expected = METRIC_SPECS[name]
        if expected != spec:
            if expected[2] != m:
                raise UnresolvedDecision(
                    f"{name} encodes m={expected[2]} but was given m={m}"
                )
            if expected[1] != kind:
                if expected[1] == "fixed":
                    raise UnresolvedDecision(f"{name} must use fixed bins")
                raise UnresolvedDecision(f"{name} must use quantile bins")
            raise UnresolvedDecision(
                f"{name} family changed from {expected[0]} to {family}"
            )


def validate_evaluation_config(
    specs: dict[str, tuple[str, str, int]] | None = None,
    *,
    n_test: int = PAPER["n_test"],
    n_classes: int = PAPER["n_classes"],
) -> None:
    specs = METRIC_SPECS if specs is None else dict(specs)

    # Membership first: a non-Table-1 metric is an experiment change, not a
    # malformed grid. This ordering is what the protocol test pins.
    for name in specs:
        if name not in METRIC_SPECS:
            raise UnresolvedDecision(
                f"metric {name!r} is not a Table 1 column; asking for it is a different experiment"
            )

    verify_metric_grid(specs)
    if int(n_test) < max(PAPER["bin_counts"]):
        raise UnresolvedDecision(
            f"the paper's largest bin count needs at least {max(PAPER['bin_counts'])} test "
            f"examples; got n_test={n_test}"
        )
    if int(n_classes) != PAPER["n_classes"]:
        raise UnresolvedDecision(
            f"the paper uses {PAPER['n_classes']} classes; got n_classes={n_classes}"
        )


def validate_records(
    records,
    *,
    max_traces: int | None = None,
    max_checkpoints: int | None = None,
    require_trace: bool = False,
) -> int:
    """Validate checkpoint metadata before correlation.

    `None` is an undefined metric value; a finite annotation whose name is not
    one of the twelve columns is not itself a schema violation here, because
    records may carry auxiliary fields. The metric grid is enforced where a
    metric is requested (`evaluate_checkpoint` / `verify_metric_grid`).
    """
    records = list(records)
    if not records:
        raise UnresolvedDecision("no checkpoints in the pool")

    seen: set[tuple] = set()
    for r in records:
        epoch = r.epoch
        if epoch is not None:
            if isinstance(epoch, bool) or not isinstance(epoch, numbers.Integral):
                raise UnresolvedDecision(f"non-integer epoch {epoch!r}")
            epoch = int(epoch)
            if epoch < 0 or epoch > PAPER["epochs"]:
                raise UnresolvedDecision(
                    f"epoch {epoch} outside expected 0..{PAPER['epochs']}"
                )

        key = (r.trace, epoch)
        if key in seen:
            raise UnresolvedDecision(f"duplicate checkpoint identity {key} in the pool")
        seen.add(key)

        if not (0.0 <= float(r.err) <= 1.0):
            raise UnresolvedDecision(f"err={r.err} outside [0, 1]")
        if int(r.n) <= 0:
            raise UnresolvedDecision("n=0: a checkpoint with no test examples")

        for name, value in r.values.items():
            if value is None:
                raise UnresolvedDecision(
                    f"undefined metric {name!r} in record {r.name!r}"
                )
            try:
                finite = float(value)
            except (TypeError, ValueError) as exc:
                raise UnresolvedDecision(
                    f"non-finite metric {name!r} in record {r.name!r}"
                ) from exc
            if not (finite == finite and abs(finite) != float("inf")):
                raise UnresolvedDecision(
                    f"non-finite metric {name!r} in record {r.name!r}"
                )

        if require_trace and r.trace is None:
            raise UnresolvedDecision(f"record {r.name!r} has no trace label")

    if max_checkpoints is not None and len(records) > int(max_checkpoints):
        raise UnresolvedDecision(
            f"pool of {len(records)} exceeds the allowed {max_checkpoints}"
        )
    if max_traces is not None:
        traces = {r.trace for r in records}
        if len(traces) > int(max_traces):
            raise UnresolvedDecision(
                f"pool of {len(traces)} traces exceeds the paper's {max_traces}"
            )
    return len(records)


ASSUMPTIONS: tuple[dict, ...] = (
    {"id": "A-SPLIT-RNG", "status": "assumption",
     "text": "seed 42 with numpy PCG64 and a single permutation; the paper names no RNG"},
    {"id": "A-SUBSET-RNG", "status": "assumption",
     "text": "subset draws use numpy PCG64 seeded per fraction; the paper names no procedure"},
    {"id": "A-EPOCH-BASE", "status": "assumption",
     "text": "checkpoint epoch numbers are taken as stored and never re-based"},
    {"id": "A-FIXED-BINS", "status": "assumption",
     "text": "Table 1's fixed bins are the equal-width right-closed option offered on p5"},
    {"id": "A-XAXIS", "status": "assumption",
     "text": "figure x-axes are the test-split empirical loss of the same predictor (C5)"},
    {"id": "E1-E10", "status": "approved", "text": "metric definitions approved at Stage 2 review"},
    {"id": "U-POOLING", "status": "unresolved", "text": "pooled vs per-trace Spearman (E11)"},
    {"id": "U-WARMUP", "status": "unresolved", "text": "warm-up filter rule and its split (E12)"},
    {"id": "U-UNCERTAINTY", "status": "unresolved", "text": "the +/- procedure is not described (E13)"},
    {"id": "U-VALIDATION-GATES", "status": "unresolved", "text": "gates on real data (E14)"},
    {"id": "U-SECONDARY", "status": "unresolved", "text": "controlled secondary analyses (E15)"},
    {"id": "U-THRESHOLDS", "status": "unresolved", "text": "success/falsification thresholds (E16)"},
    {"id": "U-XAXIS", "status": "unresolved", "text": "figure x-axis definition (Stage 2, D7)"},
    {"id": "U-POOL-COMPOSITION", "status": "unresolved",
     "text": "checkpoint density and identical pool across rows (Stage 2, D4)"},
)

_REQUIRED_OPEN = {
    "U-POOLING", "U-WARMUP", "U-UNCERTAINTY", "U-VALIDATION-GATES",
    "U-SECONDARY", "U-THRESHOLDS", "U-XAXIS", "U-POOL-COMPOSITION",
}


def assumption_records() -> list[dict]:
    return [dict(a) for a in ASSUMPTIONS]


def verify_assumptions() -> None:
    ids = [a["id"] for a in ASSUMPTIONS]
    if len(ids) != len(set(ids)):
        raise ProtocolDrift("assumption ids must be unique")
    open_ids = {a["id"] for a in ASSUMPTIONS if a["status"] == "unresolved"}
    if not _REQUIRED_OPEN <= open_ids:
        raise ProtocolDrift(
            "an E11-E16 open question is missing from the registry: "
            f"{sorted(_REQUIRED_OPEN - open_ids)}"
        )
