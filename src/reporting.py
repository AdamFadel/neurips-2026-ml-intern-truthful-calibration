"""Deterministic, machine-readable run outputs.

Writes three files per run:

    metrics.csv        one row per checkpoint: err plus every Table 1 metric
    correlations.csv   one row per Table 1 pair: reproduced rho, the paper's
                       rho and +/- in separate columns, and the signed delta
    manifest.json      protocol metadata, assumptions, input hashes, decisions

Guarantees
----------
* Byte-reproducible: sorted keys, fixed float text, no timestamps.
* All twelve Table 1 metric columns are always present, even when a record
  lacks them (the cell is left empty rather than 0 or NaN).
* Paper values and reproduced values never share a column. Paper cells are
  printed at the precision the paper used; reproduced cells use 17 significant
  digits. Printing a transcribed 0.9 as 0.90000000000000002 would imply
  precision the paper never reported.
* No uncertainty column is written. Stage 2 left the paper's +/- procedure
  unresolved (E13), so the manifest records `contains_uncertainty: false` and
  the only +/- in the output is the paper's own, under `paper_pm`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .evaluation import DEFAULT_SPECS

__all__ = [
    "ReportingError",
    "SCHEMA_VERSION",
    "TABLE1_METRIC_COLUMNS",
    "NUMERIC_FORMAT",
    "canonical_json",
    "format_float",
    "format_paper_float",
    "write_metrics_csv",
    "write_correlations_csv",
    "write_run",
]

SCHEMA_VERSION = "stage5.v1"

#: The twelve Table 1 metric columns (p22), taken from the evaluation grid so the
#: two cannot drift apart.
TABLE1_METRIC_COLUMNS: tuple[str, ...] = tuple(sorted(DEFAULT_SPECS))

#: Recorded in every manifest so a reader can see how numbers were printed.
NUMERIC_FORMAT: dict[str, str] = {
    "computed": ".17g",
    "paper": "shortest round-trip repr",
}

_BASE_COLUMNS = ("name", "trace", "epoch", "temperature", "err", "n")


class ReportingError(ValueError):
    """Raised when a value cannot be serialised without loss of meaning."""


def format_float(x) -> str:
    """Full-precision text for a computed value; non-finite values are rejected."""
    v = float(x)
    if not np.isfinite(v):
        raise ReportingError(f"refusing to serialise non-finite value {v!r}")
    return format(v, ".17g")


def format_paper_float(x) -> str:
    """Shortest round-trip text for a transcribed paper value (0.9 -> "0.9")."""
    v = float(x)
    if not np.isfinite(v):
        raise ReportingError(f"refusing to serialise non-finite paper value {v!r}")
    return repr(v)


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _metric_columns(records, metric_columns) -> list[str]:
    observed = {k for r in records for k in r.values}
    if metric_columns is None:
        wanted = set(TABLE1_METRIC_COLUMNS)
    else:
        wanted = set(metric_columns)
    return sorted(wanted | observed)


def write_metrics_csv(path, records, *, metric_columns=None) -> None:
    """One row per checkpoint. Missing metrics are empty cells, never zeros."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    recs = list(records)
    columns = _metric_columns(recs, metric_columns)
    header = list(_BASE_COLUMNS) + columns

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in recs:
            row = [
                r.name,
                "" if r.trace is None else r.trace,
                "" if r.epoch is None else str(r.epoch),
                "" if r.temperature is None else format_float(r.temperature),
                format_float(r.err),
                str(r.n),
            ]
            for key in columns:
                row.append(format_float(r.values[key]) if key in r.values else "")
            w.writerow(row)


def write_correlations_csv(path, rows, reference=None) -> None:
    """Reproduced and paper values in separate columns, plus the signed delta.

    `reference` maps pair -> (rho, pm) exactly as printed in Table 1. A missing
    pair leaves the paper columns empty; nothing is imputed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    reference = {} if reference is None else dict(reference)
    header = [
        "a",
        "b",
        "aggregation",
        "rho",
        "n",
        "units",
        "paper_rho",
        "paper_pm",
        "delta_rho",
        "notes",
    ]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            pair = tuple(row.pair)
            ref = reference.get(pair)
            paper_rho = "" if ref is None else format_paper_float(ref[0])
            paper_pm = "" if ref is None else format_paper_float(ref[1])
            delta = "" if ref is None else format_float(row.rho - float(ref[0]))
            w.writerow(
                [
                    row.pair[0],
                    row.pair[1],
                    row.aggregation,
                    format_float(row.rho),
                    str(row.n),
                    str(row.units),
                    paper_rho,
                    paper_pm,
                    delta,
                    "; ".join(row.notes),
                ]
            )


def write_run(
    outdir,
    *,
    records,
    correlations,
    manifest,
    reference=None,
    metric_columns=None,
    protocol=None,
    assumptions=None,
) -> dict:
    """Write metrics.csv, correlations.csv and manifest.json; return paths + hash.

    `protocol` and `assumptions`, when given, are embedded in the manifest under
    their own keys so protocol metadata is never mixed with measured values.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    records = list(records)
    correlations = list(correlations)

    metrics_path = out / "metrics.csv"
    corr_path = out / "correlations.csv"
    manifest_path = out / "manifest.json"

    write_metrics_csv(metrics_path, records, metric_columns=metric_columns)
    write_correlations_csv(corr_path, correlations, reference=reference)

    body = dict(manifest)
    body["schema_version"] = SCHEMA_VERSION
    body["contains_uncertainty"] = False
    body["numeric_format"] = dict(NUMERIC_FORMAT)
    body["metric_columns"] = _metric_columns(records, metric_columns)
    body["n_checkpoints"] = len(records)
    body["n_correlations"] = len(correlations)
    if protocol is not None:
        body["protocol_metadata"] = protocol
    if assumptions is not None:
        body["assumptions"] = assumptions

    text = canonical_json(body)
    manifest_path.write_text(text)

    content_hash = _sha256_text(
        _sha256_text(metrics_path.read_text())
        + _sha256_text(corr_path.read_text())
        + _sha256_text(text)
    )

    return {
        "metrics": str(metrics_path),
        "correlations": str(corr_path),
        "manifest": str(manifest_path),
        "content_sha256": content_hash,
    }
