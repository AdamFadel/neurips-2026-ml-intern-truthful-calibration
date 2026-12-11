"""Exact transcription checks for the Table 1 within-model reference.

Source: arXiv:2510.06388v2, Table 1, p22. Every printed row is present;
nothing is inferred. The three cells marked below were previously wrong
and are pinned here so they cannot regress silently.
"""

from src import protocol as P

EXPECTED = {
    # ConfECE: fixed bins
    ("err", "ConfECE(fix,2000)"): (0.972, 0.002),
    ("err", "ConfECE(fix,20)"): (-0.009, 0.033),
    ("err", "ConfECE(fix,5)"): (-0.277, 0.030),
    ("ConfECE(fix,2000)", "ConfECE(fix,20)"): (-0.006, 0.033),  # corrected
    ("ConfECE(fix,2000)", "ConfECE(fix,5)"): (-0.285, 0.030),
    ("ConfECE(fix,20)", "ConfECE(fix,5)"): (0.660, 0.019),  # corrected
    # ConfCE: quantile bins
    ("err", "ConfCE(qua,2000)"): (0.966, 0.002),
    ("err", "ConfCE(qua,20)"): (0.045, 0.033),
    ("err", "ConfCE(qua,5)"): (-0.121, 0.032),
    ("ConfCE(qua,2000)", "ConfCE(qua,20)"): (0.070, 0.033),
    ("ConfCE(qua,2000)", "ConfCE(qua,5)"): (-0.115, 0.032),
    ("ConfCE(qua,20)", "ConfCE(qua,5)"): (0.652, 0.019),
    # ConfCE corrected: quantile bins
    ("err", "ConfCEcorr(qua,2000)"): (0.998, 0.000),  # corrected
    ("err", "ConfCEcorr(qua,20)"): (0.691, 0.017),
    ("err", "ConfCEcorr(qua,5)"): (0.272, 0.031),
    ("ConfCEcorr(qua,2000)", "ConfCEcorr(qua,20)"): (0.695, 0.017),
    ("ConfCEcorr(qua,2000)", "ConfCEcorr(qua,5)"): (0.272, 0.031),
    ("ConfCEcorr(qua,20)", "ConfCEcorr(qua,5)"): (0.642, 0.020),
    # LinCE classwise: quantile bins
    ("err", "LinCEcw(qua,2000)"): (0.994, 0.000),
    ("err", "LinCEcw(qua,20)"): (0.887, 0.007),
    ("err", "LinCEcw(qua,5)"): (0.884, 0.007),
    ("LinCEcw(qua,2000)", "LinCEcw(qua,20)"): (0.899, 0.006),
    ("LinCEcw(qua,2000)", "LinCEcw(qua,5)"): (0.895, 0.007),
    ("LinCEcw(qua,20)", "LinCEcw(qua,5)"): (0.997, 0.000),
}


def test_reference_table_is_complete_and_exact():
    assert P.TABLE1_WITHIN == EXPECTED
    assert len(P.TABLE1_WITHIN) == 24
    assert P.TABLE1_PAIRS == tuple(EXPECTED)


def test_reference_values_are_in_paper_ranges():
    for rho, pm in P.TABLE1_WITHIN.values():
        assert -1.0 <= rho <= 1.0
        assert pm >= 0.0


def test_every_reference_name_is_a_table1_metric_or_err():
    allowed = {"err", *P.METRIC_SPECS}
    for pair in P.TABLE1_WITHIN:
        assert pair[0] in allowed
        assert pair[1] in allowed
