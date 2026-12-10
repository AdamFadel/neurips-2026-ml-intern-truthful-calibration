"""Approved decision registry (E1-E10) and the Table 1 metric contract.

This module is the single place where a metric key is bound to (binning kind,
bin count, definition status). `metrics` never decides which binning a Table 1
cell uses; `evaluation` never hard-codes it. A mismatch raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BinningKind = Literal["fixed", "quantile"]


class ProtocolError(ValueError):
    """Raised when a metric is combined with a binning the paper does not use."""


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    kind: BinningKind
    m: int
    definition_status: str  # "paper" | "inferred"
    paper_ref: str

    @property
    def bins(self) -> int:
        return self.m


_FIX = "fixed bins, E3 convention"
_QUA = "quantile bins by rank, E5 arithmetic"

_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("err", "Classification error", "fixed", 0, "paper", "Def. B.6 p14"),
    MetricSpec("confece_fix_5", "ConfECE(fix,5)", "fixed", 5, "inferred", f"E1; {_FIX}"),
    MetricSpec("confece_fix_20", "ConfECE(fix,20)", "fixed", 20, "inferred", f"E1; {_FIX}"),
    MetricSpec("confece_fix_2000", "ConfECE(fix,2k)", "fixed", 2000, "inferred", f"E1; {_FIX}"),
    MetricSpec("confce_qua_5", "ConfCE(qua,5)", "quantile", 5, "inferred", f"E2; {_QUA}"),
    MetricSpec("confce_qua_20", "ConfCE(qua,20)", "quantile", 20, "inferred", f"E2; {_QUA}"),
    MetricSpec("confce_qua_2000", "ConfCE(qua,2k)", "quantile", 2000, "inferred", f"E2; {_QUA}"),
    MetricSpec("confcecorr_qua_5", "ConfCEcorr(qua,5)", "quantile", 5, "paper", f"Def. 3.2 p6; {_QUA}"),
    MetricSpec("confcecorr_qua_20", "ConfCEcorr(qua,20)", "quantile", 20, "paper", f"Def. 3.2 p6; {_QUA}"),
    MetricSpec("confcecorr_qua_2000", "ConfCEcorr(qua,2k)", "quantile", 2000, "paper", f"Def. 3.2 p6; {_QUA}"),
    MetricSpec("lincecw_qua_5", "LinCE^cw(qua,5)", "quantile", 5, "paper", f"p6; {_QUA}"),
    MetricSpec("lincecw_qua_20", "LinCE^cw(qua,20)", "quantile", 20, "paper", f"p6; {_QUA}"),
    MetricSpec("lincecw_qua_2000", "LinCE^cw(qua,2k)", "quantile", 2000, "paper", f"p6; {_QUA}"),
)

METRIC_SPECS: dict[str, MetricSpec] = {s.key: s for s in _SPECS}

TABLE1_METRIC_KEYS: tuple[str, ...] = tuple(METRIC_SPECS)


def spec(key: str) -> MetricSpec:
    try:
        return METRIC_SPECS[key]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ProtocolError(f"unknown metric key {key!r}") from exc


def assert_bin_kind(key: str, bins_kind: str) -> None:
    """Guard against the ConfECE(fixed)/ConfCE(quantile) swap."""
    expected = spec(key).kind
    if key == "err":
        return
    if bins_kind != expected:
        raise ProtocolError(
            f"metric {key!r} must use {expected!r} bins (Table 1 contract), got {bins_kind!r}"
        )


def bin_counts() -> tuple[int, ...]:
    return (5, 20, 2000)
