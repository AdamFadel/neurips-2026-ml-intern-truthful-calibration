"""Tests for per-checkpoint temperature scaling (E9).

The point of most of these is that the fit is a real convex solve in beta:
gradient agreement, monotone decrease, and explicit degenerate handling.
"""

import inspect

import numpy as np
import pytest

from src import calibration as C


def _toy(n=400, k=5, seed=0, strength=2.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    z = rng.standard_normal((n, k)) + strength * np.eye(k)[y]
    return z, y


# --- softmax ---------------------------------------------------------------


def test_softmax_is_a_distribution():
    z, _ = _toy()
    p = C.softmax(z)
    assert p.dtype == np.float64
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p >= 0)


def test_log_softmax_matches_softmax():
    z, _ = _toy()
    assert np.allclose(np.exp(C.log_softmax(z)), C.softmax(z))


def test_softmax_is_shift_invariant():
    z, _ = _toy()
    assert np.allclose(C.softmax(z), C.softmax(z + 100.0))


def test_softmax_survives_extreme_logits():
    z = np.array([[1e4, -1e4, 0.0]])
    p = C.softmax(z)
    assert np.isfinite(p).all() and np.isclose(p.sum(), 1.0)


# --- apply_temperature ------------------------------------------------------


@pytest.mark.parametrize("t", [0.3, 1.0, 4.0])
def test_temperature_preserves_argmax(t):
    z, _ = _toy()
    assert np.array_equal(np.argmax(z, axis=1), np.argmax(C.apply_temperature(z, t), axis=1))


def test_temperature_none_is_uniform():
    z, _ = _toy()
    p = C.apply_temperature(z, None)
    assert np.allclose(p, 1.0 / z.shape[1])


@pytest.mark.parametrize("t", [0.0, -1.0, np.inf, np.nan])
def test_temperature_rejects_bad_values(t):
    z, _ = _toy()
    with pytest.raises(C.CalibrationError):
        C.apply_temperature(z, t)


def test_temperature_one_is_identity():
    z, _ = _toy()
    assert np.allclose(C.apply_temperature(z, 1.0), C.softmax(z))


# --- nll -------------------------------------------------------------------


def test_nll_matches_manual_cross_entropy():
    z, y = _toy()
    p = C.softmax(z)
    manual = -np.mean(np.log(p[np.arange(len(y)), y]))
    assert np.isclose(C.nll(z, y, beta=1.0), manual, atol=1e-12)


def test_nll_rejects_nonfinite_logits():
    z, y = _toy()
    z[0, 0] = np.inf
    with pytest.raises(C.CalibrationError):
        C.nll(z, y)


def test_nll_rejects_bad_labels():
    z, y = _toy()
    y[0] = 99
    with pytest.raises(C.CalibrationError):
        C.nll(z, y)


# --- the solve -------------------------------------------------------------


def test_gradient_matches_finite_differences():
    z, y = _toy()
    beta, h = 0.7, 1e-6
    f_plus, _ = C._nll_and_grad(beta + h, z, y)
    f_minus, _ = C._nll_and_grad(beta - h, z, y)
    _, analytic = C._nll_and_grad(beta, z, y)
    fd = (f_plus - f_minus) / (2 * h)
    assert abs(fd - analytic) <= 1e-6 * max(1.0, abs(fd))


def test_objective_is_convex():
    # Convexity is f''(beta) = mean(Var_p(z)) >= 0. A second-difference test is
    # only valid on a uniform grid; unequal spacing breaks it even for a convex
    # function, so the grid is uniform here and the gradient is checked to be
    # non-decreasing as well.
    z, y = _toy()
    betas = np.linspace(0.0, 3.0, 13)
    f = np.array([C._nll_and_grad(float(b), z, y)[0] for b in betas])
    g = np.array([C._nll_and_grad(float(b), z, y)[1] for b in betas])
    assert np.all(np.diff(f, 2) >= -1e-9)
    assert np.all(np.diff(g) >= -1e-9)


def test_fit_reduces_validation_nll():
    z, y = _toy()
    fit = C.fit_temperature(z, y)
    assert fit.nll_after <= fit.nll_before + 1e-12


def test_fit_reports_small_gradient():
    z, y = _toy()
    fit = C.fit_temperature(z, y)
    assert fit.converged
    assert fit.grad_abs <= 1e-6
    assert not fit.degenerate and not fit.at_bound


def test_fit_is_scale_equivariant():
    # Scaling the logits by c must scale the fitted temperature by 1/c. This is
    # the invariant that pins down what "correct" temperature means here; a
    # one-sided direction ("overconfident => T > 1") does not hold when the toy
    # model is essentially always correct, because sharpening keeps lowering NLL.
    z, y = _toy(n=4000, strength=2.0)
    a = C.fit_temperature(z, y)
    b = C.fit_temperature(3.0 * z, y)
    assert a.temperature is not None and b.temperature is not None
    assert np.isclose(b.temperature, 3.0 * a.temperature, rtol=0.1)


def test_fit_is_deterministic():
    z, y = _toy()
    a, b = C.fit_temperature(z, y), C.fit_temperature(z, y)
    assert a.beta == b.beta and a.nll_after == b.nll_after


def test_fit_respects_bounds():
    z, y = _toy(strength=6.0)
    fit = C.fit_temperature(z, y, beta_bounds=(0.5, 2.0))
    assert 0.5 <= fit.beta <= 2.0


def test_fit_flags_degenerate_uniform_case():
    # Constant logits: f'(0+) = 0, so no finite positive optimum exists.
    z = np.zeros((60, 4))
    y = np.random.default_rng(0).integers(0, 4, 60)
    fit = C.fit_temperature(z, y)
    assert fit.degenerate is True
    assert fit.temperature is None
    assert fit.n_val == 60


def test_fit_rejects_bad_bounds():
    z, y = _toy()
    with pytest.raises(C.CalibrationError):
        C.fit_temperature(z, y, beta_bounds=(2.0, 1.0))


def test_fit_uses_validation_labels_only():
    # Protocol guard: the signature must not offer any test-label entry point.
    params = set(inspect.signature(C.fit_temperature).parameters)
    assert params == {"val_logits", "val_labels", "beta_bounds", "gtol", "maxiter"}
    assert not any("test" in p for p in params)


def test_fit_describe_is_serialisable():
    import json

    z, y = _toy(n=100)
    desc = C.fit_temperature(z, y).describe()
    assert json.loads(json.dumps(desc))["n_val"] == 100
