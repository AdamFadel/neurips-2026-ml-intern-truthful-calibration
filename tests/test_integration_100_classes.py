"""Production-path acceptance/rejection for the 100-class contract.

These tests use synthetic logits deliberately: they verify the gate and
pipeline shape, not a paper result. The acceptance test runs with
`synthetic=False`, so the same class-count gate as a real run is active;
the output lives only in pytest's temporary directory.
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = ROOT / "experiments" / "reproduce_table1.py"
    spec = importlib.util.spec_from_file_location("reproduce_table1_100", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rt = _load_module()


def test_production_path_accepts_100_class_checkpoints(tmp_path):
    logits = tmp_path / "logits100"
    out = tmp_path / "out100"
    rt._synthetic_checkpoints(
        logits, n_traces=2, epochs=3, k=100, n_val=2000, n_test=2000, seed=101
    )

    result = rt.run(
        logits,
        out,
        aggregation="pooled",
        warmup=rt.protocol.warmup_none(),
        expect_classes=100,
        expect_val=2000,
        expect_test=2000,
        synthetic=False,
        quiet=True,
    )

    assert result["manifest"]["synthetic"] is False
    assert result["manifest"]["n_checkpoints_found"] == 6
    assert result["manifest"]["n_checkpoints_kept"] == 6
    assert len(result["records"]) == 6
    assert len(result["correlations"]) == len(rt.protocol.TABLE1_PAIRS) == 24
    assert all(rec.n == 2000 for rec in result["records"])


def test_production_cli_rejects_10_class_checkpoints(tmp_path, capsys):
    logits = tmp_path / "logits10"
    rt._synthetic_checkpoints(
        logits, n_traces=2, epochs=3, k=10, n_val=2000, n_test=2000, seed=102
    )

    code = rt.main(
        [
            "--logits-dir",
            str(logits),
            "--out",
            str(tmp_path / "out10"),
            "--aggregation",
            "pooled",
            "--quiet",
        ]
    )
    err = capsys.readouterr().err
    assert code == rt.EXIT_MISSING_ARTIFACTS
    assert "expected 100 classes" in err
    assert "got 10" in err
