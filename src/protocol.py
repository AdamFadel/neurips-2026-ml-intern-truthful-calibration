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
# E1-E10 drift detection and configuration validation
# ---------------------------------------------------------------------------

#: name prefix -> (evaluation family, binning kind required by Table 1).
METRIC_FAMILY: dict[str, tuple[str, str]] = {
    "ConfECE": ("confece", "fixed"),
    "ConfCE": ("confce", "quantile"),
    "ConfCEcorr": ("confce_corr", "quantile"),
    "LinCEcw": ("lince_cw", "quantile"),
}

_NAME_RE = re.compile(r"^(?P<family>[A-Za-z]+)\((?P<kind>fix|qua),(?P<m>\d+)\)$")
_KIND_NAMES = {"fix": "fixed", "qua": "quantile"}

APPROVED_DECISIONS: dict[str, str] = {
    k: v[1] for k, v in DECISION_STATUS.items() if v[0] == "approved"
}
UNRESOLVED_DECISIONS: dict[str, str] = {
    k: v[1] for k, v in DECISION_STATUS.items() if v[0] == "unresolved"
}


def decisions_fingerprint() -> str:
    """SHA-256 over the approved decision text, in a canonical order."""
    body = json.dumps(dict(sorted(APPROVED_DECISIONS.items())), sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


#: Literal copy of the fingerprint above. A test compares the two, so editing an
#: E1-E10 statement without re-approving it fails loudly instead of drifting.
DECISIONS_SHA256 = "885bc1c4b67b528f34ac22250cbe2a2003bac1971b5301babb2b46d7ad947a9f"


def verify_decisions() -> str:
    """Return the current fingerprint, raising ProtocolDrift on any mismatch."""
    current = decisions_fingerprint()
    if current != DECISIONS_SHA256:
        raise ProtocolDrift(
            "approved decisions E1-E10 changed: recorded "
            f"{DECISIONS_SHA256} vs current {current}. "
            "Re-approval is required before results can be compared."
        )
    return current


def verify_metric_grid(specs: dict[str, tuple[str, str, int]] | None = None) -> None:
    """Check the 12-column grid against the E1/E2 binning rules and bin counts.

    Catches the failure that matters most: silently giving ConfECE quantile bins
    or ConfCE fixed bins, or dropping a bin count from a family.
    """
    specs = dict(METRIC_SPECS if specs is None else specs)
    if len(specs) != 12:
        raise UnresolvedDecision(f"Table 1 has 12 metric columns, got {len(specs)}")

    seen: dict[str, set[int]] = {}
    for name, (family, kind, m) in specs.items():
        match = _NAME_RE.match(name)
        if match is None:
            raise UnresolvedDecision(f"metric name {name!r} is not '<Family>(fix|qua,<m>)'")
        prefix = match.group("family")
        if prefix not in METRIC_FAMILY:
            raise UnresolvedDecision(f"unknown metric family {prefix!r} in {name!r}")
        expected_family, expected_kind = METRIC_FAMILY[prefix]
        if family != expected_family:
            raise UnresolvedDecision(
                f"{name!r} maps to family {family!r}, but its name says {expected_family!r}"
            )
        if kind != _KIND_NAMES[match.group("kind")] or kind != expected_kind:
            raise UnresolvedDecision(
                f"{name!r} must use {expected_kind} bins (Table 1 row labels, p22), got {kind!r}"
            )
        if int(m) != int(match.group("m")):
            raise UnresolvedDecision(f"{name!r} encodes m={match.group('m')} but uses {m}")
        if int(m) not in M.TABLE1_BIN_COUNTS:
            raise UnresolvedDecision(
                f"{name!r} uses bin count {m}; Table 1 uses {M.TABLE1_BIN_COUNTS}"
            )
        seen.setdefault(prefix, set()).add(int(m))

    for prefix in METRIC_FAMILY:
        missing = set(M.TABLE1_BIN_COUNTS) - seen.get(prefix, set())
        if missing:
            raise UnresolvedDecision(f"family {prefix!r} is missing bin counts {sorted(missing)}")


def validate_evaluation_config(
    specs: dict[str, tuple[str, str, int]] | None = None,
    *,
    n_test: int | None = None,
    n_classes: int | None = None,
) -> None:
    """Validate a metric grid against a dataset before any evaluation runs."""
    specs = dict(METRIC_SPECS if specs is None else specs)
    for name in specs:
        if name not in METRIC_SPECS:
            raise UnresolvedDecision(
                f"metric {name!r} is not a Table 1 column; asking for it is a different experiment"
            )
    verify_metric_grid(specs)

    n_test = PAPER["n_test"] if n_test is None else int(n_test)
    n_classes = PAPER["n_classes"] if n_classes is None else int(n_classes)
    if n_test < max(M.TABLE1_BIN_COUNTS):
        raise UnresolvedDecision(
            f"quantile binning at m={max(M.TABLE1_BIN_COUNTS)} needs at least that many "
            f"test rows, got {n_test}"
        )
    if n_classes < 2:
        raise UnresolvedDecision(f"need at least 2 classes, got {n_classes}")


def validate_records(
    records,
    *,
    require_trace: bool = False,
    max_traces: int | None = None,
    max_checkpoints: int | None = None,
) -> int:
    """Validate checkpoint metadata: identity uniqueness, epochs, numeric sanity.

    Epochs may be 0-based or 1-based (the paper's index base is not stated), so
    the accepted range is 0..PAPER['epochs'] inclusive. Duplicate (trace, epoch)
    pairs are rejected: they make pooled correlations ambiguous.
    """
    recs = list(records)
    if not recs:
        raise UnresolvedDecision("no checkpoints to validate")

    seen: dict[tuple[str, int], str] = {}
    traces: set[str] = set()
    for rec in recs:
        if require_trace and rec.trace is None:
            raise UnresolvedDecision(f"record {rec.name!r} has no trace label")

        if rec.epoch is not None:
            if isinstance(rec.epoch, bool) or not isinstance(rec.epoch, numbers.Integral):
                raise UnresolvedDecision(f"record {rec.name!r} has a non-integer epoch {rec.epoch!r}")
            if not 0 <= rec.epoch <= PAPER["epochs"]:
                raise UnresolvedDecision(
                    f"record {rec.name!r} has epoch {rec.epoch}; "
                    f"expected 0..{PAPER['epochs']}"
                )
        if rec.trace is not None:
            traces.add(rec.trace)
            if rec.epoch is not None:
                key = (rec.trace, rec.epoch)
                if key in seen:
                    raise UnresolvedDecision(
                        f"duplicate checkpoint for trace {rec.trace!r} epoch {rec.epoch}: "
                        f"{seen[key]!r} and {rec.name!r}"
                    )
                seen[key] = rec.name

        if rec.n <= 0:
            raise UnresolvedDecision(f"record {rec.name!r} has n={rec.n}")
        if not (0.0 <= float(rec.err) <= 1.0):
            raise UnresolvedDecision(f"record {rec.name!r} has err={rec.err!r} outside [0, 1]")
        for key, value in rec.values.items():
            if value is None:
                raise UnresolvedDecision(f"record {rec.name!r} has undefined metric {key!r}")
            if not float(value) == float(value) or float(value) in (float("inf"), float("-inf")):
                raise UnresolvedDecision(
                    f"record {rec.name!r} has non-finite metric {key!r}={value!r}"
                )

    if max_traces is not None and len(traces) > max_traces:
        raise UnresolvedDecision(f"{len(traces)} traces exceeds the paper's {max_traces}")
    if max_checkpoints is not None and len(recs) > max_checkpoints:
        raise UnresolvedDecision(f"{len(recs)} checkpoints exceeds the allowed {max_checkpoints}")
    return len(recs)


# ---------------------------------------------------------------------------
# Assumptions that are not E1-E16 decisions
# ---------------------------------------------------------------------------

#: Everything a run depends on that is neither quoted from the paper nor one of
#: the approved decisions E1-E10. "assumption" items are this implementation's
#: recorded choices; "unresolved" items are the paper's open questions and must
#: be supplied by the caller.
ASSUMPTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "A-SPLIT-RNG",
        "status": "assumption",
        "text": "5k/5k split uses np.random.default_rng(42).permutation(10000); the paper gives the seed but not the RNG library",
    },
    {
        "id": "A-SUBSET-DRAW",
        "status": "assumption",
        "text": "training subsets are seeded permutations of the 50k train split, size round(fraction*n); the paper gives the fractions only",
    },
    {
        "id": "A-TIE-POLICY",
        "status": "approved",
        "text": "quantile ties use a seeded uniform key (E4); stable_index is a sensitivity arm, not a substitute",
    },
    {
        "id": "A-ARGMAX",
        "status": "approved",
        "text": "argmax ties resolve to the lowest index (E6); the paper requires one fixed rule but does not name it",
    },
    {
        "id": "A-TEMPERATURE-SETTINGS",
        "status": "approved",
        "text": "beta in [0, 1e4], init beta=1, gtol=1e-8, L-BFGS-B; the paper does not publish its optimiser settings (E9)",
    },
    {
        "id": "A-PRECISION",
        "status": "approved",
        "text": "logits stored float64-or-better, all metric reductions float64, AMP off at evaluation (E7)",
    },
    {
        "id": "A-SYNTHETIC-SELF-CHECK",
        "status": "assumption",
        "text": "the CLI self-check uses synthetic logits to exercise the pipeline; no synthetic number is ever reported as a reproduction",
    },
    {
        "id": "U-POOLING",
        "status": "unresolved",
        "text": "E11: pooled vs per-trace checkpoint aggregation; no default is applied",
    },
    {
        "id": "U-WARMUP",
        "status": "unresolved",
        "text": "E12: warm-up filter rule and the split it uses; policies are labelled deviations, not reconstructions",
    },
    {
        "id": "U-UNCERTAINTY",
        "status": "unresolved",
        "text": "E13: the paper's +/- procedure; estimation is disabled and no interval is produced",
    },
    {
        "id": "U-VALIDATION-GATES",
        "status": "unresolved",
        "text": "E14: acceptance thresholds on real data; the identities are tested, the thresholds are not set",
    },
    {
        "id": "U-SECONDARY",
        "status": "unresolved",
        "text": "E15: controlled secondary analyses (partial correlation, coarse-bin null band) are specified but not run",
    },
    {
        "id": "U-THRESHOLDS",
        "status": "unresolved",
        "text": "E16: success/falsification thresholds",
    },
    {
        "id": "U-XAXIS",
        "status": "unresolved",
        "text": "D7: the identity of the Fig. 2 / Fig. 4 x-axis (assumed to be test empirical loss, never verified)",
    },
    {
        "id": "U-POOL-COMPOSITION",
        "status": "unresolved",
        "text": "D5: whether the plotted checkpoint pool equals Table 1's pool",
    },
)

_ASSUMPTION_STATUSES = frozenset({"approved", "assumption", "unresolved"})


def assumption_records() -> list[dict[str, str]]:
    """Copy of the assumption registry, ready for a manifest."""
    return [dict(item) for item in ASSUMPTIONS]


def verify_assumptions() -> None:
    """Reject a malformed registry: duplicate ids, unknown status, empty text."""
    ids = [item["id"] for item in ASSUMPTIONS]
    if len(ids) != len(set(ids)):
        raise ProtocolDrift("assumption ids are not unique")
    for item in ASSUMPTIONS:
        if item.get("status") not in _ASSUMPTION_STATUSES:
            raise ProtocolDrift(f"assumption {item.get('id')!r} has status {item.get('status')!r}")
        if not item.get("text"):
            raise ProtocolDrift(f"assumption {item.get('id')!r} has no text")
    unresolved = {i["id"] for i in ASSUMPTIONS if i["status"] == "unresolved"}
    required = {"U-POOLING", "U-WARMUP", "U-UNCERTAINTY", "U-VALIDATION-GATES", "U-SECONDARY", "U-THRESHOLDS"}
    if not required <= unresolved:
        raise ProtocolDrift(f"unresolved E11-E16 entries missing: {sorted(required - unresolved)}")
