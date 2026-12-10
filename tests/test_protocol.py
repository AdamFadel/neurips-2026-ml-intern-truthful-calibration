"""Tests for paper constants, the metric grid and the unresolved-decision gate."""

import json

import pytest

from src import protocol as P
from src.evaluation import CheckpointRecord

# --- constants --------------------------------------------------------------


def test_paper_constants():
    assert P.PAPER["n_test"] == 5000
    assert P.PAPER["n_val"] == 5000
    assert P.PAPER["n_classes"] == 100
    assert P.PAPER["split_seed"] == 42
    assert P.PAPER["within_traces"] == 40
    assert P.PAPER["epochs"] == 100
    assert P.PAPER["bin_counts"] == (5, 20, 2000)
    assert len(P.PAPER["architectures"]) == 9


def test_metric_specs_are_table1_columns():
    assert len(P.METRIC_SPECS) == 12
    assert P.METRIC_SPECS["ConfECE(fix,5)"][1] == "fixed"
    assert P.METRIC_SPECS["ConfCE(qua,5)"][1] == "quantile"
    assert P.METRIC_SPECS["ConfCEcorr(qua,5)"][1] == "quantile"
    assert P.METRIC_SPECS["LinCEcw(qua,5)"][1] == "quantile"
    for name in P.METRIC_SPECS:
        assert P.METRIC_SPECS[name][2] in (5, 20, 2000)


def test_reference_table_has_twenty_four_rows():
    assert len(P.TABLE1_WITHIN) == 24
    assert len(P.TABLE1_PAIRS) == 24
    for (rho, pm) in P.TABLE1_WITHIN.values():
        assert -1.0 <= rho <= 1.0 and pm >= 0.0
    assert P.TABLE1_WITHIN[("err", "LinCEcw(qua,5)")] == (0.884, 0.007)
    assert P.TABLE1_WITHIN[("ConfECE(fix,2000)", "ConfECE(fix,20)")] == (-0.006, 0.033)
    assert P.TABLE1_WITHIN[("err", "ConfCEcorr(qua,2000)")] == (0.998, 0.000)


def test_decision_status_covers_e1_to_e16():
    assert set(P.DECISION_STATUS) == {f"E{i}" for i in range(1, 17)}
    approved = {k for k, v in P.DECISION_STATUS.items() if v[0] == "approved"}
    unresolved = {k for k, v in P.DECISION_STATUS.items() if v[0] == "unresolved"}
    assert approved == {f"E{i}" for i in range(1, 11)}
    assert unresolved == {f"E{i}" for i in range(11, 17)}


# --- guards -----------------------------------------------------------------


def test_bin_kind_guard_rejects_the_table1_swap():
    P.assert_bin_kind("ConfECE(fix,5)", "fixed")
    P.assert_bin_kind("ConfCE(qua,5)", "quantile")
    with pytest.raises(P.UnresolvedDecision, match="defined on fixed"):
        P.assert_bin_kind("ConfECE(fix,5)", "quantile")
    with pytest.raises(P.UnresolvedDecision, match="defined on quantile"):
        P.assert_bin_kind("ConfCE(qua,5)", "fixed")


def test_unknown_metric_rejected():
    with pytest.raises(P.UnresolvedDecision, match="unknown metric"):
        P.assert_bin_kind("LinECE(fix,5)", "fixed")


# --- config gate -------------------------------------------------------------


def test_require_raises_with_decision_ids():
    cfg = P.ProtocolConfig()
    with pytest.raises(P.UnresolvedDecision) as err:
        cfg.require("aggregation", "warmup")
    msg = str(err.value)
    assert "E11" in msg and "E12" in msg
    assert "unresolved protocol decisions" in msg


def test_require_passes_when_set():
    cfg = P.ProtocolConfig(aggregation="pooled", warmup=P.warmup_none())
    cfg.require("aggregation", "warmup")


def test_validate_values_rejects_unknown_aggregation():
    with pytest.raises(P.UnresolvedDecision, match="aggregation"):
        P.ProtocolConfig(aggregation="mean").validate_values()


def test_validate_values_rejects_changed_bin_counts():
    with pytest.raises(P.UnresolvedDecision, match="bin counts"):
        P.ProtocolConfig(aggregation="pooled", bin_counts=(5, 20)).validate_values()


def test_validate_values_rejects_unknown_tie_policy():
    with pytest.raises(P.UnresolvedDecision, match="tie_policy"):
        P.ProtocolConfig(aggregation="pooled", tie_policy="first").validate_values()


def test_config_describe_roundtrips_through_json():
    cfg = P.ProtocolConfig(aggregation="pooled", warmup=P.warmup_drop_first(3), seed=1)
    desc = json.loads(json.dumps(cfg.describe()))
    assert desc["aggregation"] == "pooled"
    assert desc["warmup"]["drop_first"] == 3
    assert desc["uncertainty"] is None


# --- warm-up policies -------------------------------------------------------


def test_warmup_none_keeps_everything_and_is_flagged():
    pol = P.warmup_none()
    assert pol.keep(0, 0) and pol.keep(99, 99)
    assert pol.describe()["is_assumption"] is True


def test_warmup_drop_first_boundary():
    pol = P.warmup_drop_first(5)
    assert not pol.keep(4, 4)
    assert pol.keep(5, 5)
    assert pol.drop_first == 5


def test_warmup_drop_first_rejects_negative():
    with pytest.raises(P.UnresolvedDecision):
        P.warmup_drop_first(-1)


# --- E1-E10 drift detection --------------------------------------------------


def test_decisions_fingerprint_matches_its_literal():
    assert P.decisions_fingerprint() == P.DECISIONS_SHA256
    assert P.verify_decisions() == P.DECISIONS_SHA256


def test_verify_decisions_detects_an_edited_decision(monkeypatch):
    mutated = dict(P.APPROVED_DECISIONS)
    mutated["E10"] = "LinECE is the sum of per-sample norms"  # the Stage 1 error
    monkeypatch.setattr(P, "APPROVED_DECISIONS", mutated, raising=False)
    with pytest.raises(P.ProtocolDrift, match="E1-E10 changed"):
        P.verify_decisions()


def test_approved_and_unresolved_partition_e1_to_e16():
    assert set(P.APPROVED_DECISIONS) | set(P.UNRESOLVED_DECISIONS) == {
        f"E{i}" for i in range(1, 17)
    }
    assert not set(P.APPROVED_DECISIONS) & set(P.UNRESOLVED_DECISIONS)


# --- metric grid verification ------------------------------------------------


def test_verify_metric_grid_accepts_the_default_grid():
    P.verify_metric_grid()
    P.verify_metric_grid(P.METRIC_SPECS)


def test_verify_metric_grid_rejects_the_confece_quantile_swap():
    bad = dict(P.METRIC_SPECS)
    bad["ConfECE(fix,5)"] = ("confece", "quantile", 5)
    with pytest.raises(P.UnresolvedDecision, match="must use fixed"):
        P.verify_metric_grid(bad)


def test_verify_metric_grid_rejects_a_missing_bin_count():
    bad = {k: v for k, v in P.METRIC_SPECS.items() if k != "ConfCE(qua,20)"}
    with pytest.raises(P.UnresolvedDecision, match="12 metric columns"):
        P.verify_metric_grid(bad)


def test_verify_metric_grid_rejects_unknown_family_name():
    bad = dict(P.METRIC_SPECS)
    bad["LinECE(fix,5)"] = bad.pop("ConfECE(fix,5)")
    with pytest.raises(P.UnresolvedDecision, match="unknown metric family"):
        P.verify_metric_grid(bad)


def test_verify_metric_grid_rejects_name_spec_disagreement():
    bad = dict(P.METRIC_SPECS)
    bad["ConfCE(qua,5)"] = ("confce", "quantile", 20)
    with pytest.raises(P.UnresolvedDecision, match="encodes m=5"):
        P.verify_metric_grid(bad)


def test_validate_evaluation_config_accepts_defaults():
    P.validate_evaluation_config()
    P.validate_evaluation_config(P.METRIC_SPECS, n_test=5000, n_classes=100)


def test_validate_evaluation_config_rejects_non_table1_metric():
    with pytest.raises(P.UnresolvedDecision, match="not a Table 1 column"):
        P.validate_evaluation_config({"LinECE(fix,5)": ("confece", "fixed", 5)})


def test_validate_evaluation_config_rejects_small_test_split():
    with pytest.raises(P.UnresolvedDecision, match="needs at least"):
        P.validate_evaluation_config(n_test=100)


# --- record metadata validation ----------------------------------------------


def _rec(name="c", trace="t", epoch=0, err=0.1, values=None, n=5000):
    return CheckpointRecord(
        name,
        trace,
        epoch,
        1.0,
        err,
        n,
        {"ConfCE(qua,5)": 0.01} if values is None else values,
        {},
    )


def test_validate_records_accepts_a_normal_pool():
    recs = [_rec(f"c{i}", "a", i) for i in range(3)] + [_rec("d", "b", 0)]
    assert P.validate_records(recs, max_traces=40) == 4


def test_validate_records_rejects_duplicate_identity():
    with pytest.raises(P.UnresolvedDecision, match="duplicate checkpoint"):
        P.validate_records([_rec("c1", "a", 3), _rec("c2", "a", 3)])


@pytest.mark.parametrize("epoch", [-1, 101, 1000])
def test_validate_records_rejects_out_of_range_epoch(epoch):
    with pytest.raises(P.UnresolvedDecision, match="expected 0..100"):
        P.validate_records([_rec("c", "a", epoch)])


def test_validate_records_accepts_both_epoch_bases():
    assert P.validate_records([_rec("z", "a", 0), _rec("o", "a", 1)]) == 2
    assert P.validate_records([_rec("h", "a", 100)]) == 1


def test_validate_records_rejects_bad_err_and_n():
    with pytest.raises(P.UnresolvedDecision, match=r"outside \[0, 1\]"):
        P.validate_records([_rec("c", "a", 0, err=1.2)])
    with pytest.raises(P.UnresolvedDecision, match="n=0"):
        P.validate_records([_rec("c", "a", 0, n=0)])


def test_validate_records_rejects_undefined_and_nonfinite_metrics():
    with pytest.raises(P.UnresolvedDecision, match="undefined metric"):
        P.validate_records([_rec("c", "a", 0, values={"ConfCE(qua,5)": None})])
    with pytest.raises(P.UnresolvedDecision, match="non-finite"):
        P.validate_records([_rec("c", "a", 0, values={"ConfCE(qua,5)": float("nan")})])


def test_validate_records_requires_trace_when_asked():
    with pytest.raises(P.UnresolvedDecision, match="no trace label"):
        P.validate_records([_rec("c", None, 0)], require_trace=True)


def test_validate_records_enforces_pool_caps():
    recs = [_rec(f"c{i}", "a", i) for i in range(4)] + [_rec("d", "b", 0)]
    with pytest.raises(P.UnresolvedDecision, match="exceeds the paper"):
        P.validate_records(recs, max_traces=1)
    with pytest.raises(P.UnresolvedDecision, match="exceeds the allowed"):
        P.validate_records(recs, max_checkpoints=2)


def test_validate_records_rejects_empty_pool():
    with pytest.raises(P.UnresolvedDecision, match="no checkpoints"):
        P.validate_records([])


# --- uncertainty stays disabled ----------------------------------------------


def test_uncertainty_cannot_be_configured():
    cfg = P.ProtocolConfig(aggregation="pooled", uncertainty="bootstrap")
    with pytest.raises(P.UnresolvedDecision, match="E13"):
        cfg.validate_values()
    with pytest.raises(P.UnresolvedDecision, match="must remain None"):
        cfg.assert_uncertainty_disabled()


def test_default_config_asserts_uncertainty_disabled():
    cfg = P.ProtocolConfig(aggregation="pooled")
    cfg.validate_values()
    cfg.assert_uncertainty_disabled()
    assert cfg.describe()["uncertainty"] is None


def test_require_treats_missing_uncertainty_as_unresolved():
    with pytest.raises(P.UnresolvedDecision, match="E13"):
        P.ProtocolConfig().require("uncertainty")


# --- assumption registry -----------------------------------------------------


def test_assumption_registry_is_well_formed_and_json_safe():
    P.verify_assumptions()
    records = P.assumption_records()
    assert len(records) >= 10
    assert len({r["id"] for r in records}) == len(records)
    assert all(r["status"] in {"approved", "assumption", "unresolved"} for r in records)
    assert json.loads(json.dumps(records)) == records


def test_assumptions_pin_the_known_unknowns():
    unresolved = {r["id"] for r in P.ASSUMPTIONS if r["status"] == "unresolved"}
    for e_id in (
        "U-POOLING",
        "U-WARMUP",
        "U-UNCERTAINTY",
        "U-VALIDATION-GATES",
        "U-SECONDARY",
        "U-THRESHOLDS",
    ):
        assert e_id in unresolved
    # The E1-E16 gate and the assumption registry must agree on what is open.
    assert unresolved == {
        "U-POOLING",
        "U-WARMUP",
        "U-UNCERTAINTY",
        "U-VALIDATION-GATES",
        "U-SECONDARY",
        "U-THRESHOLDS",
        "U-XAXIS",
        "U-POOL-COMPOSITION",
    }


def test_assumption_records_are_copies():
    first = P.assumption_records()
    first[0]["text"] = "tampered"
    assert P.assumption_records()[0]["text"] != "tampered"


def test_verify_assumptions_detects_duplicate_ids(monkeypatch):
    broken = P.ASSUMPTIONS + (
        {"id": "A-SPLIT-RNG", "status": "assumption", "text": "dup"},
    )
    monkeypatch.setattr(P, "ASSUMPTIONS", broken)
    with pytest.raises(P.ProtocolDrift, match="unique"):
        P.verify_assumptions()


def test_verify_assumptions_detects_a_missing_open_question(monkeypatch):
    broken = tuple(a for a in P.ASSUMPTIONS if a["id"] != "U-WARMUP")
    monkeypatch.setattr(P, "ASSUMPTIONS", broken)
    with pytest.raises(P.ProtocolDrift, match="E11-E16"):
        P.verify_assumptions()


@pytest.mark.parametrize("bad", [True, False, 3.0, "3", None.__class__])
def test_validate_records_rejects_non_integer_epoch_types(bad):
    # bool is an int subclass in Python; it must still be rejected, not silently
    # read as epoch 0 or 1.
    with pytest.raises(P.UnresolvedDecision, match="non-integer epoch"):
        P.validate_records([_rec("c", "t", bad)])


def test_validate_records_accepts_numpy_integer_epochs():
    import numpy as np

    recs = [
        _rec(f"c{i}", "t", np.int64(i), err=0.2, values={"m": 0.1})
        for i in range(3)
    ]
    assert P.validate_records(recs) == 3
