"""Deterministic, machine-readable run outputs.

Three artefacts per run: metrics.csv (one row per checkpoint), correlations.csv
(one row per Table 1 pair) and manifest.json (protocol, decisions, hashes).

Two rules are enforced rather than documented:
  * a missing value is an empty cell, never 0 and never NaN;
  * the paper's printed rho and the reproduced rho live in separate columns,
    so a reader can never mistake one for the other.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from . import protocol as P


__all__ = [
    "ReportingError",
    "write_run",
    "canonical_json",
    "format_float",
    "format_paper_float",
    "TABLE1_METRIC_COLUMNS",
    "NUMERIC_FORMAT",
    "SCHEMA_VERSION",
]

SCHEMA_VERSION = "stage5-table1-v1"
NUMERIC_FORMAT = "repr(float64) via repr(); 17 significant digits; no rounding"
TABLE1_METRIC_COLUMNS: tuple[str, ...] = tuple(P.METRIC_SPECS)
_PAPER_PAIRS = tuple(P.TABLE1_PAIRS)


class ReportingError(ValueError):
    """Raised when a value cannot be written without misrepresenting it."""


def format_float(value: float) -> str:
    v = float(value)
    if not (v == v and abs(v) != float("inf")):
        raise ReportingError(f"non-finite value cannot be reported: {value!r}")
    return repr(v)


def format_paper_float(value: float) -> str:
    """The paper prints three decimals; the reference column keeps exactly that."""
    return repr(float(value))


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def write_run(
    out_dir,
    *,
    records,
    correlations,
    manifest: dict,
    reference: dict | None = None,
    protocol: dict | None = None,
    assumptions=None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reference = {} if reference is None else dict(reference)

    extra_cols = sorted({k for r in records for k in r.values if k not in TABLE1_METRIC_COLUMNS})
    header = ["name", "trace", "epoch", "temperature", "err", "n"] + sorted(
        set(TABLE1_METRIC_COLUMNS) | set(extra_cols)
    )
    rows = []
    for r in records:
        row = [r.name, r.trace or "", "" if r.epoch is None else str(r.epoch)]
        row.append("" if r.temperature is None else format_float(r.temperature))
        row += [format_float(r.err), str(r.n)]
        for col in header[6:]:
            row.append(format_float(r.values[col]) if col in r.values else "")
        rows.append(row)
    _write_csv(out / "metrics.csv", header, rows)

    corr_header = [
        "a", "b", "aggregation", "rho", "n", "units",
        "min", "max", "paper_rho", "paper_pm", "delta_rho",
    ]
    corr_rows = []
    for c in correlations:
        key = (c.pair[0], c.pair[1])
        paper = reference.get(key, reference.get((c.pair[1], c.pair[0])))
        paper_rho = "" if paper is None else format_paper_float(paper[0])
        paper_pm = "" if paper is None else format_paper_float(paper[1])
        delta = "" if paper is None else format_float(c.rho - float(paper[0]))
        corr_rows.append(
            [
                c.pair[0], c.pair[1], c.aggregation, format_float(c.rho), str(c.n),
                str(c.units), format_float(c.min_value), format_float(c.max_value),
                paper_rho, paper_pm, delta,
            ]
        )
    _write_csv(out / "correlations.csv", corr_header, corr_rows)

    body = dict(manifest)
    body.update(
        {
            "schema_version": SCHEMA_VERSION,
            "numeric_format": NUMERIC_FORMAT,
            "n_checkpoints": len(records),
            "n_correlations": len(correlations),
            "contains_uncertainty": False,
            "uncertainty": None,
            "metric_columns": sorted(set(TABLE1_METRIC_COLUMNS) | set(extra_cols)),
            "protocol_metadata": {} if protocol is None else protocol,
            "assumptions": [] if assumptions is None else list(assumptions),
            "reference_pairs": len(reference),
        }
    )
    (out / "manifest.json").write_text(canonical_json(body))

    h = hashlib.sha256()
    for name in ("metrics.csv", "correlations.csv", "manifest.json"):
        h.update((out / name).read_bytes())
    content_sha = h.hexdigest()
    (out / "content.sha256").write_text(content_sha + "\n")

    per_file = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                for name in ("metrics.csv", "correlations.csv", "manifest.json")}
    per_file["content_sha256"] = content_sha
    per_file["files"] = {k: v for k, v in per_file.items() if k.endswith(".csv") or k.endswith(".json")}
    return per_file
