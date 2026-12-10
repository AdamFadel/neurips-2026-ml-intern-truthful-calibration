"""Tests for deterministic, machine-readable run outputs."""

import json

import numpy as np
import pytest

from src import reporting as R
from src.evaluation import CheckpointRecord, CorrelationResult


def _records():
    return [
        CheckpointRecord("c1", "t0", 0, 1.5, 0.4, 10, {"A": 0.1, "B": 0.2}, {}),
        CheckpointRecord("c2", "t0", 1, None, 0.3, 10, {"A": 0.3, "B": 0.4}, {}),
    ]


def _correlations():
    return [
        CorrelationResult(("err", "A"), "pooled", 0.5, 2, 1, 0.0, 0.0),
        CorrelationResult(("err", "B"), "pooled", -0.25, 2, 1, 0.0, 0.0),
    ]


def _manifest():
    return {"protocol": {"aggregation": "pooled"}, "uncertainty": None}


# --- primitives -------------------------------------------------------------


def test_format_float_roundtrips():
    assert float(R.format_float(0.1)) == 0.1
    assert float(R.format_float(1.0 / 3.0)) == 1.0 / 3.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_format_float_rejects_nonfinite(bad):
    with pytest.raises(R.ReportingError, match="non-finite"):
        R.format_float(bad)


def test_canonical_json_is_sorted_and_newline_terminated():
    text = R.canonical_json({"b": 1, "a": [2, 3]})
    assert text.startswith('{\n  "a"')
    assert text.endswith("\n")
    assert json.loads(text) == {"a": [2, 3], "b": 1}


def test_canonical_json_rejects_nan():
    with pytest.raises(ValueError):
        R.canonical_json({"x": float("nan")})


# --- write_run ---------------------------------------------------------------


def test_write_run_creates_three_files(tmp_path):
    out = tmp_path / "run"
    paths = R.write_run(out, records=_records(), correlations=_correlations(), manifest=_manifest())
    for key in ("metrics", "correlations", "manifest"):
        assert (out / f"{key}.csv").exists() or (out / f"{key}.json").exists()
    assert len(paths["content_sha256"]) == 64


def test_metrics_csv_columns_and_order(tmp_path):
    import csv

    out = tmp_path / "run"
    R.write_run(out, records=_records(), correlations=_correlations(), manifest=_manifest())
    with open(out / "metrics.csv") as fh:
        rows = list(csv.reader(fh))

    header = rows[0]
    assert header[:6] == ["name", "trace", "epoch", "temperature", "err", "n"]
    assert header[6:] == sorted(header[6:])
    # All twelve Table 1 columns are always present, plus observed extras.
    assert set(R.TABLE1_METRIC_COLUMNS) <= set(header)
    assert {"A", "B"} <= set(header)
    assert len(rows) == 3

    second = dict(zip(header, rows[2]))
    # c2 has no temperature: the cell must be empty, not zero.
    assert second["temperature"] == ""
    # Metrics this record does not carry stay empty, never 0 or NaN.
    assert second["ConfCE(qua,5)"] == ""


def test_missing_metrics_are_blank_not_zero(tmp_path):
    out = tmp_path / "run"
    records = [CheckpointRecord("c1", "t0", 0, 1.0, 0.4, 10, {"A": 0.1}, {})]
    R.write_run(out, records=records, correlations=[], manifest=_manifest())
    rows = (out / "metrics.csv").read_text().splitlines()
    header = rows[0].replace('"', "").split(",")  # quote-stripped, display only
    assert len(rows) == 2
    assert ",," in rows[1] or rows[1].endswith(",")


def test_correlations_csv_carries_paper_columns(tmp_path):
    out = tmp_path / "run"
    reference = {("err", "A"): (0.9, 0.01)}
    R.write_run(
        out, records=_records(), correlations=_correlations(), manifest=_manifest(), reference=reference
    )
    lines = (out / "correlations.csv").read_text().strip().split("\n")
    assert "paper_rho" in lines[0] and "paper_pm" in lines[0]
    first = lines[1].split(",")
    assert first[6] == "0.9" and first[7] == "0.01"
    assert float(first[8]) == pytest.approx(0.5 - 0.9)
    second = lines[2].split(",")
    assert second[6] == "" and second[8] == ""


def test_manifest_marks_no_uncertainty(tmp_path):
    out = tmp_path / "run"
    R.write_run(out, records=_records(), correlations=_correlations(), manifest=_manifest())
    body = json.loads((out / "manifest.json").read_text())
    assert body["contains_uncertainty"] is False
    assert body["schema_version"] == R.SCHEMA_VERSION
    assert body["n_checkpoints"] == 2 and body["n_correlations"] == 2


def test_write_run_is_byte_reproducible(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    pa = R.write_run(a, records=_records(), correlations=_correlations(), manifest=_manifest())
    pb = R.write_run(b, records=_records(), correlations=_correlations(), manifest=_manifest())
    assert pa["content_sha256"] == pb["content_sha256"]
    for name in ("metrics.csv", "correlations.csv", "manifest.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_write_run_rejects_nonfinite_metric(tmp_path):
    records = [
        CheckpointRecord("c1", "t0", 0, 1.0, 0.4, 10, {"A": float("nan")}, {}),
    ]
    with pytest.raises(R.ReportingError):
        R.write_run(tmp_path / "x", records=records, correlations=[], manifest={})


# --- formatting and metadata -------------------------------------------------


def test_paper_floats_keep_printed_precision():
    assert R.format_paper_float(0.9) == "0.9"
    assert R.format_paper_float(0.01) == "0.01"
    assert R.format_paper_float(-0.285) == "-0.285"
    assert R.format_paper_float(0.0) == "0.0"
    # Reproduced values keep full precision, paper values do not.
    assert R.format_float(0.9) == "0.90000000000000002"


def test_manifest_records_numeric_policy_and_metadata(tmp_path):
    out = tmp_path / "run"
    R.write_run(
        out,
        records=_records(),
        correlations=_correlations(),
        manifest=_manifest(),
        protocol={"aggregation": "pooled", "warmup": "none"},
        assumptions=[{"id": "E12", "text": "warm-up rule unknown"}],
    )
    body = json.loads((out / "manifest.json").read_text())
    assert body["numeric_format"] == R.NUMERIC_FORMAT
    assert body["protocol_metadata"]["aggregation"] == "pooled"
    assert body["assumptions"][0]["id"] == "E12"
    assert body["metric_columns"] == sorted(set(R.TABLE1_METRIC_COLUMNS) | {"A", "B"})


def test_required_columns_exist_even_with_no_records(tmp_path):
    out = tmp_path / "run"
    R.write_run(out, records=[], correlations=[], manifest=_manifest())
    header = (out / "metrics.csv").read_text().splitlines()[0]
    for name in R.TABLE1_METRIC_COLUMNS:
        assert name in header
