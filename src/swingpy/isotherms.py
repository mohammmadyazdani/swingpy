"""
Multicomponent adsorption isotherms.

Every isotherm in this module returns its result through the "Henry slope"
H_i = q_i* / c_i, in m3/kg. The loading follows as q_i* = H_i c_i, and the
linear driving force model needs c_i / q_i* = 1 / H_i, which can then be
computed without dividing by a loading that may be zero.

Available: ``DualSiteLangmuir`` (computed inside the compiled kernel when
numba is installed), ``Sips``, ``Toth``, ``ExtendedLangmuir`` and ``IAST``. To add a new isotherm, write a
class with a ``slopes(c, T)`` method that returns H with the same shape as
``c``, a ``loadings(c, T)`` method and a ``total_saturation`` property.
"""

from __future__ import annotations

from dataclasses import dataclass

from .checks import positive, same_length
from typing import Sequence

import numpy as np

from .gas import GAS_CONSTANT


@dataclass
class DualSiteLangmuir:
    """
    Competitive dual-site Langmuir isotherm with Arrhenius temperature dependence.

    The equilibrium loading of component i is

        q_i* = qsb_i b_i c_i / (1 + sum_k b_k c_k) + qsd_i d_i c_i / (1 + sum_k d_k c_k)

    with b_i = b0_i exp(-dUb_i / RT) and d_i = d0_i exp(-dUd_i / RT).
    Concentrations are in mol/m3 and loadings in mol/kg. Each parameter is a
    sequence with one value per gas component, in the order of
    ``GasMixture.components``. A single-site Langmuir isotherm is obtained
    with ``qsd`` and ``d0`` equal to zero.

    Attributes:
        qsb: Saturation capacity of site 1, mol/kg.
        qsd: Saturation capacity of site 2, mol/kg.
        b0: Pre-exponential factor of site 1, m3/mol.
        d0: Pre-exponential factor of site 2, m3/mol.
        dUb: Internal energy of adsorption on site 1, J/mol (negative).
        dUd: Internal energy of adsorption on site 2, J/mol (negative).
    """

    qsb: Sequence[float]
    qsd: Sequence[float]
    b0: Sequence[float]
    d0: Sequence[float]
    dUb: Sequence[float]
    dUd: Sequence[float]

    def __post_init__(self):
        for name in ("qsb", "qsd", "b0", "d0", "dUb", "dUd"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=float))

        same_length("DualSiteLangmuir", qsb=self.qsb, qsd=self.qsd, b0=self.b0, d0=self.d0, dUb=self.dUb, dUd=self.dUd)
        positive("DualSiteLangmuir", "saturation capacity (mol/kg)", self.qsb, allow_zero=True)
        positive("DualSiteLangmuir", "b0", self.b0, allow_zero=True)

    def slopes(self, c, temperature):
        """
        Henry slopes q_i*/c_i in m3/kg.

        Args:
            c: Concentrations, array of shape (n_components, ...) in mol/m3.
            temperature: Temperature in K, broadcastable to c[0].

        Returns:
            Array with the shape of ``c``.
        """
        RT = GAS_CONSTANT * np.asarray(temperature)
        b = self.b0[:, None] * np.exp(-self.dUb[:, None] / RT)
        d = self.d0[:, None] * np.exp(-self.dUd[:, None] / RT)
        c = np.asarray(c).reshape(b.shape[0], -1)
        site1 = 1.0 + np.sum(b * c, axis=0)
        site2 = 1.0 + np.sum(d * c, axis=0)
        return self.qsb[:, None] * b / site1 + self.qsd[:, None] * d / site2

    def loadings(self, c, temperature):
        """Equilibrium loadings q_i* in mol/kg, with the shape of ``c``."""
        c = np.asarray(c, dtype=float).reshape(len(self.qsb), -1)
        return self.slopes(c, temperature) * c

    @property
    def total_saturation(self):
        """qsb + qsd for each component, mol/kg."""
        return self.qsb + self.qsd


def _temperature_terms(T, reference_temperature, exponent0, exponent_alpha, saturation0, saturation_chi,
                       exponent_form="inverse"):
    """
    Exponent n(T) = n0 + alpha (1 - T_ref / T) ("inverse") or n0 + alpha (T / T_ref - 1) ("linear"), and
    capacity q_s(T) = q_s0 exp(chi (1 - T / T_ref)).
    """
    T = np.asarray(T, dtype=float)
    shape = (1.0 - reference_temperature / T) if exponent_form == "inverse" else (T / reference_temperature - 1.0)
    exponent = exponent0[:, None] + exponent_alpha[:, None] * shape
    saturation = saturation0[:, None] * np.exp(saturation_chi[:, None] * (1.0 - T / reference_temperature))
    return exponent, saturation


@dataclass
class Sips:
    """
    Extended Sips (Langmuir-Freundlich) isotherm for mixtures.

        q_i* = qs_i (b_i c_i)^n_i / (1 + sum_k (b_k c_k)^n_k)

    with b_i = b0_i exp(-dU_i / RT), n_i(T) = n0_i + alpha_i (1 - T_ref / T) and
    qs_i(T) = qs0_i exp(chi_i (1 - T / T_ref)). With ``exponent_form="linear"``
    the exponent is n_i(T) = n0_i + alpha_i (T / T_ref - 1), the form of Do
    (Adsorption Analysis, 1998); a capacity written exp(chi (T / T_ref - 1))
    is this one with the sign of chi reversed. With n = 1 it is the
    competitive Langmuir isotherm. Concentrations in mol/m3, loadings in
    mol/kg, one value per gas component for every parameter.

    For n < 1 the slope q*/c grows without bound as c goes to zero (the
    Freundlich limit). The slope is therefore evaluated at no less than
    ``minimum_concentration``, so the linear driving force rate stays finite,
    while the loading itself still goes to zero with c.

    Attributes:
        qs: Saturation capacity at T_ref, mol/kg.
        b0: Pre-exponential factor, m3/mol.
        dU: Internal energy of adsorption, J/mol (negative).
        n: Heterogeneity exponent at T_ref, -.
        alpha: Temperature coefficient of n, -.
        chi: Temperature coefficient of the capacity, -.
        reference_temperature: T_ref, K.
        exponent_form: "inverse" (default) or "linear", the temperature
            dependence of n above.
        minimum_concentration: Floor of c in the slope, mol/m3.
        pressure_based: True when b0 is a constant in 1/bar multiplying partial
            pressures (b c = K p), as for the Toth isotherm.
        saturation_function, exponent_function: Optional functions of the
            temperature (K, any shape) returning q_s,i and n_i with an extra
            leading axis of one value per component, for temperature
            dependences other than the default forms (they replace qs, chi
            and n, alpha respectively).
    """

    qs: Sequence[float]
    b0: Sequence[float]
    dU: Sequence[float]
    n: Sequence[float]
    alpha: Sequence[float] = None
    chi: Sequence[float] = None
    reference_temperature: float = 298.15
    minimum_concentration: float = 1.0e-6
    pressure_based: bool = False
    saturation_function: object = None
    exponent_function: object = None
    exponent_form: str = "inverse"

    def __post_init__(self):
        if self.exponent_form not in ("inverse", "linear"):
            raise ValueError("Sips: exponent_form must be 'inverse' or 'linear'.")
        for name in ("qs", "b0", "dU", "n"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=float))
        self.alpha = np.zeros_like(self.qs) if self.alpha is None else np.asarray(self.alpha, dtype=float)
        self.chi = np.zeros_like(self.qs) if self.chi is None else np.asarray(self.chi, dtype=float)

        same_length("Sips", qs=self.qs, b0=self.b0, dU=self.dU, n=self.n, alpha=self.alpha, chi=self.chi)
        positive("Sips", "saturation capacity (mol/kg)", self.qs, allow_zero=True)
        positive("Sips", "b0", self.b0, allow_zero=True)
        positive("Sips", "exponent n", self.n)

    def slopes(self, c, temperature):
        """Henry slopes q_i*/c_i in m3/kg, with the shape of ``c``."""
        T = np.asarray(temperature, dtype=float)
        c = np.asarray(c, dtype=float).reshape(len(self.qs), -1)
        b = self.b0[:, None] * np.exp(-self.dU[:, None] / (GAS_CONSTANT * T))
        if self.pressure_based:
            b = b * GAS_CONSTANT * T / 1.0e5
        n, qs = self._terms(T)
        bc = b * np.maximum(c, 0.0)
        denominator = 1.0 + np.sum(bc ** n, axis=0)
        c_floor = np.maximum(c, self.minimum_concentration)
        return qs * (b * c_floor) ** n / c_floor / denominator

    def _terms(self, T):
        """Exponents n_i(T) and capacities q_s,i(T), each with a leading axis of components."""
        n, qs = _temperature_terms(T, self.reference_temperature, self.n, self.alpha, self.qs, self.chi,
                                   self.exponent_form)
        if self.exponent_function is not None:
            n = np.broadcast_to(np.asarray(self.exponent_function(T), dtype=float).reshape(len(self.qs), -1), n.shape)
        if self.saturation_function is not None:
            qs = np.broadcast_to(np.asarray(self.saturation_function(T), dtype=float).reshape(len(self.qs), -1),
                                 qs.shape)
        return n, qs

    def loadings(self, c, temperature):
        """Equilibrium loadings q_i* in mol/kg, with the shape of ``c`` (exact above the concentration floor)."""
        c = np.asarray(c, dtype=float).reshape(len(self.qs), -1)
        return self.slopes(c, temperature) * np.maximum(c, 0.0)

    @property
    def total_saturation(self):
        """Saturation capacity at T_ref, mol/kg."""
        return self.qs


@dataclass
class Toth:
    """
    Toth isotherm for mixtures, competitive (extended) or not.

    Competitive (default):
        q_i* = qs_i b_i c_i / (1 + sum_k (b_k c_k)^t_i)^(1 / t_i)
    Non-competitive (``competitive=False``), each component on its own sites:
        q_i* = qs_i b_i c_i / (1 + (b_i c_i)^t_i)^(1 / t_i)

    with b_i = b0_i exp(-dU_i / RT), t_i(T) = t0_i + alpha_i (1 - T_ref / T)
    and qs_i(T) = qs0_i exp(chi_i (1 - T / T_ref)). With t = 1 the competitive
    form is the competitive Langmuir isotherm. Unlike the Sips isotherm it has
    a finite Henry constant (qs b), so it behaves well at low concentration.

    The Toth isotherm is often written with partial pressures,
    q = qs K p / (1 + (K p)^t)^(1/t), with K = K0 exp(-dH / RT) in 1/bar. Use
    ``pressure_based=True`` and give K0 as ``b0`` (1/bar) and dH as ``dU``:
    the model then uses b = K RT / 1e5, so that b c = K p exactly.

    Attributes:
        qs: Saturation capacity at T_ref, mol/kg.
        b0: Pre-exponential factor, m3/mol (or 1/bar with ``pressure_based``).
        dU: Energy of adsorption in the exponent, J/mol (negative).
        t: Heterogeneity parameter at T_ref (0 < t <= 1), -.
        alpha: Temperature coefficient of t, -.
        chi: Temperature coefficient of the capacity, -.
        reference_temperature: T_ref, K.
        competitive: False when every component adsorbs on its own sites.
        pressure_based: True when b0 is a pressure-based constant in 1/bar.
        regularization: delta >= 0. With delta > 0 every power (b c)^t is replaced by (b c + delta)^t - delta^t, which
            is zero at c = 0 like the original but has the finite slope t delta^(t - 1) there instead of an infinite
            one, so that the Jacobian stays bounded in a column that is nearly free of a component. The loading
            changes by about delta^t relative to the term; delta = 1e-12 changes it by less than 1e-6 for t >= 0.5.
            The default, 0, is the exact isotherm.
    """

    qs: Sequence[float]
    b0: Sequence[float]
    dU: Sequence[float]
    t: Sequence[float]
    alpha: Sequence[float] = None
    chi: Sequence[float] = None
    reference_temperature: float = 298.15
    competitive: bool = True
    pressure_based: bool = False
    regularization: float = 0.0

    def __post_init__(self):
        if not self.regularization >= 0.0:
            raise ValueError(f"Toth: regularization must be non-negative, got {self.regularization}.")
        for name in ("qs", "b0", "dU", "t"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=float))
        self.alpha = np.zeros_like(self.qs) if self.alpha is None else np.asarray(self.alpha, dtype=float)
        self.chi = np.zeros_like(self.qs) if self.chi is None else np.asarray(self.chi, dtype=float)

        same_length("Toth", qs=self.qs, b0=self.b0, dU=self.dU, t=self.t, alpha=self.alpha, chi=self.chi)
        positive("Toth", "saturation capacity (mol/kg)", self.qs, allow_zero=True)
        positive("Toth", "b0", self.b0, allow_zero=True)
        if np.any(self.t <= 0.0) or np.any(self.t > 1.0):
            raise ValueError(f"Toth: the heterogeneity parameter t must lie in (0, 1], got {self.t}.")
    def _b(self, T):
        b = self.b0[:, None] * np.exp(-self.dU[:, None] / (GAS_CONSTANT * T))
        return b * GAS_CONSTANT * T / 1.0e5 if self.pressure_based else b

    def slopes(self, c, temperature):
        """Henry slopes q_i*/c_i in m3/kg, with the shape of ``c``."""
        T = np.asarray(temperature, dtype=float)
        c = np.asarray(c, dtype=float).reshape(len(self.qs), -1)
        b = self._b(T)
        t, qs = _temperature_terms(T, self.reference_temperature, self.t, self.alpha, self.qs, self.chi)
        bc = b * np.maximum(c, 0.0)
        slopes = np.empty_like(bc)
        d = self.regularization
        for i in range(len(self.qs)):
            powers = (bc + d) ** t[i] - d ** t[i] if d > 0.0 else bc ** t[i]
            terms = np.sum(powers, axis=0) if self.competitive else powers[i]
            slopes[i] = qs[i] * b[i] / (1.0 + terms) ** (1.0 / t[i])
        return slopes

    def loadings(self, c, temperature):
        """Equilibrium loadings q_i* in mol/kg, with the shape of ``c``."""
        c = np.asarray(c, dtype=float).reshape(len(self.qs), -1)
        return self.slopes(c, temperature) * np.maximum(c, 0.0)

    @property
    def total_saturation(self):
        """Saturation capacity at T_ref, mol/kg."""
        return self.qs


@dataclass
class ExtendedLangmuir:
    """
    Extended Langmuir isotherm with separate capacity and affinity constants,

        q_i* = A_i e_i c_i / (1 + sum_j B_j e_j c_j),   e_i = exp(-dU_i / R (1/T - 1/T_ref)),

    so that a component can adsorb in proportion to its concentration without
    taking up sites (B_i = 0, a "Henry" component: a weakly adsorbed gas in
    its linear range). With A_i = q_s,i B_i it is the competitive Langmuir isotherm.

    Attributes:
        henry: A_i at T_ref, m3/kg (or mol/(kg bar) with ``pressure_based``).
        affinity: B_i at T_ref, m3/mol (or 1/bar with ``pressure_based``).
        dU: Energy of adsorption in the exponent, J/mol (negative for adsorption).
        reference_temperature: T_ref, K.
        pressure_based: True when the constants multiply partial pressures in bar.
    """

    henry: Sequence[float]
    affinity: Sequence[float]
    dU: Sequence[float]
    reference_temperature: float = 298.15
    pressure_based: bool = False

    def __post_init__(self):
        for name in ("henry", "affinity", "dU"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=float))
        same_length("ExtendedLangmuir", henry=self.henry, affinity=self.affinity, dU=self.dU)
        positive("ExtendedLangmuir", "henry", self.henry, allow_zero=True)
        positive("ExtendedLangmuir", "affinity", self.affinity, allow_zero=True)

    def _factors(self, T):
        T = np.asarray(T, dtype=float)
        e = np.exp(-self.dU[:, None] / GAS_CONSTANT * (1.0 / T - 1.0 / self.reference_temperature))
        scale = GAS_CONSTANT * T / 1.0e5 if self.pressure_based else 1.0
        return self.henry[:, None] * e * scale, self.affinity[:, None] * e * scale

    def slopes(self, c, temperature):
        """Henry slopes q_i*/c_i in m3/kg, with the shape of ``c``."""
        c = np.asarray(c, dtype=float).reshape(len(self.henry), -1)
        A, B = self._factors(temperature)
        return A / (1.0 + np.sum(B * np.maximum(c, 0.0), axis=0))

    def loadings(self, c, temperature):
        """Equilibrium loadings q_i* in mol/kg, with the shape of ``c``."""
        c = np.asarray(c, dtype=float).reshape(len(self.henry), -1)
        return self.slopes(c, temperature) * np.maximum(c, 0.0)

    @property
    def total_saturation(self):
        """Capacity scale for the loading reference, mol/kg (A/B, or 1 for Henry components)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            capacity = np.where(self.affinity > 0.0, self.henry / np.where(self.affinity > 0, self.affinity, 1.0), 0.0)
        return np.where(capacity > 0.0, capacity, 1.0)


_GL_POINTS, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)
_GL_S = 0.5 * (_GL_POINTS + 1.0)
_GL_W = 0.5 * _GL_WEIGHTS


def _pure(isotherm, c0, T):
    """Loading q (mol/kg) and reduced spreading pressure pi = int_0^c0 q/c dc (mol/kg) of a pure component."""
    c0 = np.maximum(np.asarray(c0, dtype=float), 0.0)
    q = isotherm.loadings(c0[None, :], T)[0]
    if isinstance(isotherm, DualSiteLangmuir):
        b = isotherm.b0[0] * np.exp(-isotherm.dUb[0] / (GAS_CONSTANT * T))
        d = isotherm.d0[0] * np.exp(-isotherm.dUd[0] / (GAS_CONSTANT * T))
        return q, isotherm.qsb[0] * np.log1p(b * c0) + isotherm.qsd[0] * np.log1p(d * c0)
    if isinstance(isotherm, ExtendedLangmuir):
        A, B = (f[0] for f in isotherm._factors(T))
        with np.errstate(divide="ignore", invalid="ignore"):
            pi = np.where(B > 0.0, A / np.where(B > 0.0, B, 1.0) * np.log1p(B * c0), A * c0)
        return q, pi
    if isinstance(isotherm, Sips):
        b = isotherm.b0[0] * np.exp(-isotherm.dU[0] / (GAS_CONSTANT * T))
        if isotherm.pressure_based:
            b = b * GAS_CONSTANT * T / 1.0e5
        n, qs = (a[0] for a in isotherm._terms(T))
        return q, qs / n * np.log1p((b * c0) ** n)
    """
    Any other isotherm: pi = int_0^1 q(c0 s) / s ds by Gauss-Legendre quadrature (the integrand is finite at s = 0).
    """
    s = _GL_S[:, None] * c0[None, :]
    Ts = np.broadcast_to(np.asarray(T, dtype=float), c0.shape)
    qs_ = isotherm.loadings(s.reshape(1, -1), np.broadcast_to(Ts, s.shape).reshape(-1))[0].reshape(s.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = np.where(s > 0.0, qs_ * c0[None, :] / np.where(s > 0.0, s, 1.0), 0.0)
    return q, np.sum(_GL_W[:, None] * integrand, axis=0)


class IAST:
    """
    Ideal adsorbed solution theory: mixture equilibrium from pure-component isotherms.

    For a gas of concentrations c_i, IAST finds the concentrations c_i0 of
    the pure components that have the same spreading pressure and whose
    adsorbed mole fractions x_i = c_i / c_i0 add up to one; then
    1 / q_total = sum_i x_i / q_i0(c_i0) and q_i = x_i q_total. It needs only
    the pure-component isotherms and is the usual prediction of mixture
    adsorption when mixture data are lacking.

    The equations are solved in every cell by a damped Newton method on
    ln c_i0. Spreading pressures use closed forms for single-component
    DualSiteLangmuir, ExtendedLangmuir and Sips isotherms and Gauss-Legendre
    quadrature for any other (for example Toth).

    Args:
        pure: One single-component isotherm per gas component, in the order of
            the gas (for example ``Toth(qs=(5.1,), b0=(4.3e-4,), ...)``).
        tolerance: Convergence tolerance of the Newton iterations.
        max_iterations: Iteration limit.
    """

    def __init__(self, pure, tolerance=1.0e-10, max_iterations=50):
        self.pure = list(pure)
        for iso in self.pure:
            if len(np.atleast_1d(iso.total_saturation)) != 1:
                raise ValueError("IAST needs single-component isotherms, one per gas component.")
        self.tolerance, self.max_iterations = tolerance, max_iterations
        """Last solution, to start the next one from (consecutive calls change little)"""
        self._last = None

    @property
    def total_saturation(self):
        return np.array([float(np.atleast_1d(iso.total_saturation)[0]) for iso in self.pure])

    def _solve(self, c, temperature):
        n = len(self.pure)
        c = np.maximum(np.asarray(c, dtype=float).reshape(n, -1), 0.0)
        M = c.shape[1]
        T = np.broadcast_to(np.asarray(temperature, dtype=float), (M,)).astype(float)
        total = c.sum(axis=0)
        active = total > 1.0e-12
        """Initial guess: c_i0 = c_total."""
        u = np.log(np.where(active, total, 1.0))[None, :].repeat(n, axis=0)
        if self._last is not None and self._last.shape == u.shape and np.all(np.isfinite(self._last)):
            u = self._last.copy()
            """u: warm start."""
        q0 = np.zeros((n, M))
        for _ in range(self.max_iterations):
            c0 = np.exp(u)
            pis = np.empty((n, M))
            for i, iso in enumerate(self.pure):
                q0[i], pis[i] = _pure(iso, c0[i], T)
            residual = np.empty((n, M))
            residual[0] = np.sum(c / c0, axis=0) - 1.0
            residual[1:] = pis[1:] - pis[0]
            jacobian = np.zeros((M, n, n))
            jacobian[:, 0, :] = (-c / c0).T
            for k in range(1, n):
                jacobian[:, k, k] = q0[k]
                jacobian[:, k, 0] = -q0[0]
            jacobian[:, range(n), range(n)] += 1.0e-300
            step = np.linalg.solve(jacobian, -residual.T[..., None])[..., 0].T
            u += np.clip(step, -2.0, 2.0)
            if np.max(np.abs(step[:, active])) < self.tolerance if active.any() else True:
                break
        self._last = u.copy()
        c0 = np.exp(u)
        for i, iso in enumerate(self.pure):
            q0[i], _ = _pure(iso, c0[i], T)
        x = c / c0
        q_total = 1.0 / np.sum(np.where(x > 0.0, x / np.maximum(q0, 1e-300), 0.0), axis=0)
        slopes = np.empty((n, M))
        henry = np.array([iso.slopes(np.full((1, M), 1.0e-9), T)[0] for iso in self.pure])
        slopes[:, active] = (q_total[active] / c0[:, active])
        slopes[:, ~active] = henry[:, ~active]
        return slopes

    def slopes(self, c, temperature):
        """Henry slopes q_i*/c_i in m3/kg, with the shape of ``c``."""
        return self._solve(c, temperature)

    def loadings(self, c, temperature):
        """Equilibrium loadings q_i* in mol/kg, with the shape of ``c``."""
        c = np.asarray(c, dtype=float).reshape(len(self.pure), -1)
        return self._solve(c, temperature) * np.maximum(c, 0.0)
