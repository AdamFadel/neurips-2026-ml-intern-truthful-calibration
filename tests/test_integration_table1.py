"""End-to-end CLI tests for experiments/reproduce_table1.py (CPU only).

Everything runs on small synthetic checkpoints: no download, no training, no
GPU. The self-check path is explicitly labelled synthetic by the script, and
the tests assert that labelling so a synthetic run can never be mistaken for a
reproduction.
"""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = ROOT / "experiments" / "reproduce_table1.py"
    spec = importlib.util.spec_from_file_location("reproduce_table1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rt = _load_module()


@pytest.fixture(scope="module")
def self_check(tmp_path_factory):
    out = tmp_path_factory.mktemp("table1")
    code = rt.main(["--self-check", "--out", str(out), "--aggregation", "pooled", "--quiet"])
    assert code == rt.EXIT_OK
    return out


# --- failing clearly when artifacts are absent -------------------------------


def test_no_artifacts_exits_3_with_a_clear_message(capsys):
    code = rt.main(["--aggregation", "pooled"])
    err = capsys.readouterr().err
    assert code == rt.EXIT_MISSING_ARTIFACTS
    assert "no original artifacts supplied" in err
    assert "--logits-dir" in err
    assert "nothing is" in err.lower()


def test_missing_directory_exits_3(tmp_path, capsys):
    code = rt.main(
        [
            "--logits-dir",
            str(tmp_path / "nope"),
            "--out",
            str(tmp_path / "o"),
            "--aggregation",
            "pooled",
        ]
    )
    assert code == rt.EXIT_MISSING_ARTIFACTS
    assert "does not exist" in capsys.readouterr().err


def test_empty_directory_exits_3(tmp_path, capsys):
    code = rt.main(
        [
            "--logits-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "o"),
            "--aggregation",
            "pooled",
        ]
    )
    assert code == rt.EXIT_MISSING_ARTIFACTS
    assert "no files matching" in capsys.readouterr().err


# --- protocol enforcement -----------------------------------------------------


def test_aggregation_is_required_by_the_cli(tmp_path):
    with pytest.raises(SystemExit):
        rt.main(["--self-check", "--out", str(tmp_path)])


def test_bad_warmup_is_a_protocol_error(tmp_path, capsys):
    code = rt.main(
        [
            "--self-check",
            "--out",
            str(tmp_path),
            "--aggregation",
            "pooled",
            "--warmup",
            "drop_first:oops",
            "--quiet",
        ]
    )
    assert code == rt.EXIT_PROTOCOL
    assert "warm-up" in capsys.readouterr().err


def test_uncertainty_cannot_be_enabled(tmp_path):
    # E13: the CLI has no flag for it, and the config refuses a value.
    parser = rt.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--aggregation", "pooled", "--uncertainty", "bootstrap"])


def test_self_check_runs_the_whole_pipeline(self_check):
    for name in ("metrics.csv", "correlations.csv", "manifest.json"):
        assert (self_check / name).is_file()


def test_manifest_records_mode_decisions_and_gaps(self_check):
    body = json.loads((self_check / "manifest.json").read_text())
    assert body["mode"].startswith("self-check")
    assert body["synthetic"] is True
    assert body["contains_uncertainty"] is False
    assert body["uncertainty"] is None
    assert body["decisions"]["E11"] == "unresolved"
    assert body["decisions"]["E1"] == "approved"
    assert "E11" in body["unresolved_decisions"]
    assert body["fit_settings"]["fitted_on"] == "validation logits only"
    assert any(a["id"] == "U-POOLING" for a in body["assumptions"])
    assert body["protocol_metadata"]["uncertainty"] is None


def test_metrics_csv_has_all_table1_columns(self_check):
    with open(self_check / "metrics.csv") as fh:
        header = next(csv.reader(fh))
    for name in rt.protocol.METRIC_SPECS:
        assert name in header


def test_correlations_cover_every_table1_pair(self_check):
    with open(self_check / "correlations.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(rt.protocol.TABLE1_PAIRS) == 24
    assert all(-1.0 <= float(r["rho"]) <= 1.0 for r in rows)
    assert all(r["aggregation"] == "pooled" for r in rows)


def test_paper_values_are_separate_from_reproduced(self_check):
    with open(self_check / "correlations.csv") as fh:
        rows = list(csv.DictReader(fh))
    target = [r for r in rows if r["b"] == "LinCEcw(qua,5)" and r["a"] == "err"][0]
    assert target["paper_rho"] == "0.884" and target["paper_pm"] == "0.007"
    assert float(target["delta_rho"]) == pytest.approx(float(target["rho"]) - 0.884)


# --- reproducibility and warm-up --------------------------------------------


def test_two_runs_on_the_same_logits_are_byte_identical(tmp_path, self_check):
    logits = self_check / "synthetic-logits"
    a, b = tmp_path / "a", tmp_path / "b"
    first = rt.run(
        logits,
        a,
        aggregation="pooled",
        warmup=rt.protocol.warmup_none(),
        expect_classes=10,
        expect_val=2000,
        expect_test=2000,
        synthetic=True,
        quiet=True,
    )["outputs"]["content_sha256"]
    second = rt.run(
        logits,
        b,
        aggregation="pooled",
        warmup=rt.protocol.warmup_none(),
        expect_classes=10,
        expect_val=2000,
        expect_test=2000,
        synthetic=True,
        quiet=True,
    )["outputs"]["content_sha256"]
    assert first == second
    for name in ("metrics.csv", "correlations.csv", "manifest.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_warmup_policy_reduces_the_pool(self_check, tmp_path):
    logits = self_check / "synthetic-logits"
    result = rt.run(
        logits,
        tmp_path / "warm",
        aggregation="pooled",
        warmup=rt.protocol.warmup_drop_first(2),
        expect_classes=10,
        expect_val=2000,
        expect_test=2000,
        synthetic=True,
        quiet=True,
    )
    assert len(result["records"]) == 6  # 3 traces x epochs >= 2
    assert all(r.epoch >= 2 for r in result["records"])
    assert result["manifest"]["n_checkpoints_kept"] == 6


def test_per_trace_aggregation_is_available_and_labelled(self_check, tmp_path):
    logits = self_check / "synthetic-logits"
    rt.run(
        logits,
        tmp_path / "pt",
        aggregation="per_trace_mean",
        warmup=rt.protocol.warmup_none(),
        expect_classes=10,
        expect_val=2000,
        expect_test=2000,
        synthetic=True,
        quiet=True,
    )
    with open(tmp_path / "pt" / "correlations.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert all(r["aggregation"] == "per_trace_mean" for r in rows)
    assert all(int(r["units"]) == 3 for r in rows)
