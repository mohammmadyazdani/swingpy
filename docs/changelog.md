# Changelog

## 1.0.1

- Ergun pressure drop: the inertial coefficient uses the pressure and temperature clipped to positive values, so a
  trial state of the stiff solver with a negative pressure gives a finite velocity that the solver can reject instead
  of NaN. Physical states are unchanged.
- `ExponentialRamp` is held at its start before the step begins (the solver may evaluate at slightly negative times)
  and refuses negative or non-finite rates.
- `Toth(regularization=...)`: optional low-concentration regularization, (b c)^t replaced by
  (b c + delta)^t - delta^t, which keeps the cross derivatives of the competitive isotherm finite when a component is
  absent. Off by default; `regularization` in specifications.
- Docstring of `falling_vacuum_efficiency` with the values of Table 1 of Subraveti et al.

## 1.0.0

First public release: finite volume model of pressure, vacuum and
vacuum-pressure swing adsorption columns (PSA, VSA, VPSA), cycles to cyclic
steady state with coupled steps and vector acceleration, a data bank of
gases, problem specifications (`swingpy.spec`, with example input files and
setups in `examples`), Langmuir, Sips, Toth, extended Langmuir and IAST
isotherms, particle diffusion, a family of single-column VSA cycles
(`swingpy.cycles.vsa_cycle`) with presets for the seven cycle configurations
of Haghpanah et al. (2013), and a complete set of tables and figures of
every simulation.
