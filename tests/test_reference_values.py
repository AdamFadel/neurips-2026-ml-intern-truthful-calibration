"""Paper-transcription checks for the Table 1 within-model reference cells.

Source: arXiv:2510.06388v2, Table 1, p22. The repository intentionally keeps a
13-row subset of the paper's 24 rows; these assertions pin the cells that were
previously mis-transcribed.
"""

from src import protocol as P


def test_confece_pairwise_reference_values():
    assert P.TABLE1_WITHIN[("ConfECE(fix,2000)", "ConfECE(fix,20)")] == (-0.006, 0.033)
    assert P.TABLE1_WITHIN[("ConfECE(fix,20)", "ConfECE(fix,5)")] == (0.660, 0.019)


def test_confcecorr_2k_reference_precision():
    assert P.TABLE1_WITHIN[("err", "ConfCEcorr(qua,2000)")] == (0.998, 0.000)
