"""Guards against NaN in trial states of the solver, and the optional low-concentration regularization of Toth."""

import numpy as np
import pytest

from swingpy import Column, ColumnModel, ExponentialRamp, Toth
import setups as h


def test_ergun_velocity_stays_finite_for_unphysical_trial_pressures():
    model = ColumnModel(Column(length=1.0, inner_radius=0.1445, pressure_drop="ergun"), h.zeolite_13x(), h.flue_gas())
    inertial = model._inertial(np.array([0.15]), -0.2, 1.0)
    assert inertial == 0.0
    for g in (-50.0, 0.0, 50.0):
        assert np.isfinite(model.velocity_from_gradient(g, inertial))
    assert np.isfinite(model.velocity_from_gradient(5.0, -1.0))


def test_ergun_is_unchanged_for_physical_states():
    model = ColumnModel(Column(length=1.0, inner_radius=0.1445, pressure_drop="ergun"), h.zeolite_13x(), h.flue_gas())
    y, P, T = np.array([0.15]), 0.8, 1.05
    molar_mass = np.tensordot(model.gas.molar_masses, model.full_composition(y), axes=1)
    assert model._inertial(y, P, T) == pytest.approx(model.ergun_group * molar_mass * P / T, rel=1e-14)


def test_exponential_ramp_is_held_before_the_step_and_rejects_bad_rates():
    ramp = ExponentialRamp(start=1.0, end=0.1, rate=0.5)
    assert ramp(-1.0e4) == 1.0
    assert ramp(0.0) == 1.0
    assert ramp(2.0) == pytest.approx(0.1 + 0.9 * np.exp(-1.0), rel=1e-14)
    assert np.allclose(ramp(np.array([-1.0, 0.0, 2.0])), [1.0, 1.0, 0.1 + 0.9 * np.exp(-1.0)])
    with pytest.raises(ValueError):
        ExponentialRamp(start=1.0, end=0.1, rate=-0.5)


@pytest.mark.parametrize("competitive", [True, False])
def test_toth_regularization_is_off_by_default_and_small_when_on(competitive):
    args = dict(qs=(4.0, 1.0), b0=(1e-6, 1e-6), dU=(-30000.0, -10000.0), t=(0.5, 0.8), competitive=competitive)
    exact, regular = Toth(**args), Toth(**args, regularization=1.0e-12)
    c = np.array([[1e-3, 0.5, 8.0], [30.0, 10.0, 1.0]])
    assert np.array_equal(Toth(**args).loadings(c, 300.0), exact.loadings(c, 300.0))
    assert np.allclose(regular.loadings(c, 300.0), exact.loadings(c, 300.0), rtol=1e-5)


def test_toth_regularization_bounds_the_cross_derivative_at_zero_concentration():
    """In the competitive Toth isotherm dq_i/dc_k ~ c_k^(t - 1) is infinite when component k is absent."""
    args = dict(qs=(4.0, 1.0), b0=(1e-6, 1e-6), dU=(-30000.0, -10000.0), t=(0.4, 0.4))
    exact, regular = Toth(**args), Toth(**args, regularization=1.0e-12)

    def cross(iso, step):
        q0 = iso.loadings(np.array([[5.0], [0.0]]), 300.0)[0, 0]
        q1 = iso.loadings(np.array([[5.0], [step]]), 300.0)[0, 0]
        return (q1 - q0) / step

    assert abs(cross(exact, 1e-14)) > 100.0 * abs(cross(exact, 1e-6))
    assert cross(regular, 1e-14) == pytest.approx(cross(regular, 1e-15), rel=1e-2)
    with pytest.raises(ValueError):
        Toth(**args, regularization=-1.0)
