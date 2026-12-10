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
