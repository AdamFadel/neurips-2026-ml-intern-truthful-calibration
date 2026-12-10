"""Tests for the protocol module: constants, the Table 1 grid, the E-gate.

Two failure modes are covered deliberately:
  * a decision statement edited without re-approval (fingerprint drift);
  * a metric asked for with the wrong binning kind (E1/E2 swap).
"""

import json

import pytest

from src import metrics as M
from src import protocol as P


# --- constants ---------------------------------------------------------------


def test_paper_constants_match_the_paper():
    assert P.PAPER["n_test"] == 5000
    assert P.PAPER["n_val"] == 5000
    assert P.PAPER["n_classes"] == 100
    assert P.PAPER["split_seed"] == 42
    assert P.PAPER["within_traces"] == 40
    assert P.PAPER["cross_traces"] == 45
    assert P.PAPER["epochs"] == 100


def test_bin_counts_are_the_table1_trio():
    assert P.PAPER["bin_counts"] == (5, 20, 2000)
    assert tuple(M.TABLE1_BIN_COUNTS) == (5, 20, 2000)


def test_nine_architectures_are_listed():
    assert len(P.PAPER["architectures"]) == 9
    assert "mobilenetv3_small_100" in P.PAPER["architectures"]


# --- the Table 1 reference ----------------------------------------------------


def test_thirteen_rows_are_transcribed():
    assert len(P.TABLE1_WITHIN) == 13
    assert len(P.TABLE1_PAIRS) == 13


def test_every_reference_value_is_in_range():
    for (a, b), (rho, pm) in P.TABLE1_WITHIN.items():
        assert -1.0 <= rho <= 1.0
        assert 0.0 <= pm <= 1.0


def test_key_anchor_values():
    assert P.TABLE1_WITHIN[("err", "LinCEcw(qua,5)")] == (0.884, 0.007)
    assert P.TABLE1_WITHIN[("ConfECE(fix,2000)", "ConfECE(fix,5)")] == (-0.285, 0.030)
    assert P.TABLE1_WITHIN[("err", "LinCEcw(qua,2000)")] == (0.994, 0.000)


def test_reference_variables_are_known_metrics_or_err():
    known = set(P.METRIC_SPECS) | {"err"}
    for a, b in P.TABLE1_PAIRS:
        assert a in known and b in known


def test_metric_specs_match_evaluation_grid():
    assert dict(P.METRIC_SPECS) == dict(P.DEFAULT_SPECS)
    assert len(P.METRIC_SPECS) == 12


# --- the gate -----------------------------------------------------------------


def test_unresolved_decisions_exist_and_are_marked():
    for d in ("E11", "E12", "E13", "E14", "E15", "E16"):
        assert P.DECISION_STATUS[d][0] == "unresolved"
    for d in ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"):
        assert P.DECISION_STATUS[d][0] == "approved"


def test_config_without_aggregation_raises():
    cfg = P.ProtocolConfig()
    with pytest.raises(P.UnresolvedDecision, match="E11"):
        cfg.require("aggregation")


def test_config_without_warmup_raises():
    cfg = P.ProtocolConfig(aggregation="pooled")
    with pytest.raises(P.UnresolvedDecision, match="E12"):
        cfg.require("aggregation", "warmup")


def test_complete_config_passes():
    cfg = P.ProtocolConfig(aggregation="pooled", warmup=P.warmup_none())
    cfg.validate_values()
    cfg.require("aggregation", "warmup")
    cfg.assert_uncertainty_disabled()


def test_uncertainty_is_refused():
    cfg = P.ProtocolConfig(aggregation="pooled", warmup=P.warmup_none(), uncertainty="bootstrap")
    with pytest.raises(P.UnresolvedDecision, match="E13"):
        cfg.assert_uncertainty_disabled()


def test_bad_aggregation_is_rejected():
    cfg = P.ProtocolConfig(aggregation="median", warmup=P.warmup_none())
    with pytest.raises(P.UnresolvedDecision):
        cfg.validate_values()


def test_bin_counts_cannot_be_changed():
    cfg = P.ProtocolConfig(aggregation="pooled", warmup=P.warmup_none(), bin_counts=(5, 20))
    with pytest.raises(P.UnresolvedDecision, match="bin counts"):
        cfg.validate_values()


def test_config_describe_records_warmup_as_assumption():
    cfg = P.ProtocolConfig(aggregation="per_trace_mean", warmup=P.warmup_drop_first(10))
    body = json.loads(json.dumps(cfg.describe()))
    assert body["warmup"]["drop_first"] == 10
    assert body["warmup"]["is_assumption"] is True


# --- fingerprint ---------------------------------------------------------------


def test_fingerprint_matches_the_approved_literal():
    assert P.decisions_fingerprint() == P.DECISIONS_SHA256
    assert P.verify_decisions() == P.DECISIONS_SHA256


def test_fingerprint_is_a_sha256():
    assert len(P.DECISIONS_SHA256) == 64
    int(P.DECISIONS_SHA256, 16)


def test_drift_is_detected(monkeypatch):
    monkeypatch.setattr(P, "DECISIONS_SHA256", "0" * 64)
    with pytest.raises(P.ProtocolDrift):
        P.verify_decisions()


def test_changing_a_decision_text_changes_the_fingerprint(monkeypatch):
    before = P.decisions_fingerprint()
    mutated = dict(P.APPROVED_DECISIONS)
    mutated["E1"] = mutated["E1"] + " (edited)"
    monkeypatch.setattr(P, "APPROVED_DECISIONS", mutated)
    assert P.decisions_fingerprint() != before


# --- grid verification -----------------------------------------------------------


def test_grid_passes():
    P.verify_metric_grid()


def test_grid_detects_confece_with_quantile_bins():
    bad = dict(P.METRIC_SPECS)
    bad["ConfECE(fix,5)"] = ("confece", "quantile", 5)
    with pytest.raises(P.UnresolvedDecision, match="fixed"):
        P.verify_metric_grid(bad)


def test_grid_detects_confce_with_fixed_bins():
    bad = dict(P.METRIC_SPECS)
    bad["ConfCE(qua,20)"] = ("confce", "fixed", 20)
    with pytest.raises(P.UnresolvedDecision, match="quantile"):
        P.verify_metric_grid(bad)


def test_grid_detects_missing_bin_count():
    bad = {k: v for k, v in P.METRIC_SPECS.items() if k != "LinCEcw(qua,2000)"}
    with pytest.raises(P.UnresolvedDecision, match="missing"):
        P.verify_metric_grid(bad)


def test_grid_detects_name_and_tuple_disagreement():
    bad = dict(P.METRIC_SPECS)
    bad["ConfCE(qua,5)"] = ("confce", "quantile", 20)
    with pytest.raises(P.UnresolvedDecision, match="encodes"):
        P.verify_metric_grid(bad)


def test_grid_rejects_unknown_family_name():
    bad = dict(P.METRIC_SPECS)
    bad["Bogus(qua,5)"] = ("confce", "quantile", 5)
    with pytest.raises(P.UnresolvedDecision):
        P.verify_metric_grid(bad)


def test_assert_bin_kind_enforces_e1_and_e2():
    P.assert_bin_kind("ConfECE(fix,5)", "fixed")
    P.assert_bin_kind("ConfCE(qua,5)", "quantile")
    with pytest.raises(P.UnresolvedDecision):
        P.assert_bin_kind("ConfECE(fix,5)", "quantile")
    with pytest.raises(P.UnresolvedDecision):
        P.assert_bin_kind("NotAMetric(fix,5)", "fixed")


def test_validate_evaluation_config_rejects_non_table1_metric():
    with pytest.raises(P.UnresolvedDecision, match="not a Table 1 column"):
        P.validate_evaluation_config({"ConfCE(qua,7)": ("confce", "quantile", 7)}, n_test=5000, n_classes=100)


def test_validate_evaluation_config_rejects_small_test_split():
    with pytest.raises(P.UnresolvedDecision, match="at least"):
        P.validate_evaluation_config(n_test=100, n_classes=100)


def test_validate_evaluation_config_accepts_the_paper_sizes():
    P.validate_evaluation_config(n_test=5000, n_classes=100)


# --- records ---------------------------------------------------------------


def _rec(name="a", trace="t0", epoch=1, err=0.3, value=1.0):
    return P.record_type()(
        name=name, trace=trace, epoch=epoch, temperature=1.0, err=err, n=5000,
        values={"ConfCE(qua,5)": value}, diagnostics={},
    )


def test_records_validate():
    assert P.validate_records([_rec()]) == 1


def test_records_reject_duplicate_trace_epoch():
    with pytest.raises(P.UnresolvedDecision, match="duplicate"):
        P.validate_records([_rec(name="a"), _rec(name="b")])


def test_records_accept_zero_based_epochs():
    assert P.validate_records([_rec(epoch=0)]) == 1


def test_records_reject_epoch_beyond_100():
    with pytest.raises(P.UnresolvedDecision, match="epoch"):
        P.validate_records([_rec(epoch=101)])


def test_records_reject_bad_err():
    with pytest.raises(P.UnresolvedDecision, match="err"):
        P.validate_records([_rec(err=1.5)])


def test_records_reject_nonfinite_metric():
    with pytest.raises(P.UnresolvedDecision, match="non-finite"):
        P.validate_records([_rec(value=float("nan"))])


def test_records_require_trace_when_asked():
    with pytest.raises(P.UnresolvedDecision, match="trace"):
        P.validate_records([_rec(trace=None)], require_trace=True)


def test_records_respect_trace_cap():
    recs = [_rec(name=f"r{i}", trace=f"t{i}", epoch=1) for i in range(4)]
    with pytest.raises(P.UnresolvedDecision, match="traces exceeds"):
        P.validate_records(recs, max_traces=3)


# --- assumptions ---------------------------------------------------------------


def test_assumption_registry_is_valid():
    P.verify_assumptions()


def test_assumptions_cover_all_unresolved_decisions():
    text = " ".join(a["text"] for a in P.ASSUMPTIONS)
    for d in ("E11", "E12", "E13", "E14", "E15", "E16"):
        assert d in text


def test_assumption_records_are_copies():
    recs = P.assumption_records()
    recs[0]["text"] = "mutated"
    assert P.ASSUMPTIONS[0]["text"] != "mutated"


def test_assumption_ids_are_unique():
    ids = [a["id"] for a in P.ASSUMPTIONS]
    assert len(ids) == len(set(ids))


# --- warm-up policies ---------------------------------------------------------


def test_warmup_none_keeps_everything():
    w = P.warmup_none()
    assert all(w.keep(e, e) for e in range(100))
    assert w.describe()["is_assumption"] is True


def test_warmup_drop_first_drops_by_epoch():
    w = P.warmup_drop_first(10)
    assert not w.keep(9, 9)
    assert w.keep(10, 10)


def test_warmup_drop_first_falls_back_to_index():
    w = P.warmup_drop_first(2)
    assert not w.keep(None, 1)
    assert w.keep(None, 2)


def test_warmup_rejects_negative():
    with pytest.raises(P.UnresolvedDecision):
        P.warmup_drop_first(-1)
