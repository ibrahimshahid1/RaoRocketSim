"""IBR-53 F6: the constraint-weight ladder must not recompile the LM per rung.

``optx.least_squares`` is an ``eqx.filter_jit`` keyed on the objective
function object.  The former per-rung closure baked the rung weights in as
constants, so every rung retraced and recompiled the whole Levenberg-
Marquardt solve (four compiles per solve with the default ladder).  The
weights now travel in ``args``; the residual is traced the same number of
times whether the ladder has one rung or four.
"""

from __future__ import annotations

import pytest

import lrekit.numerics.jax.assembly as assembly
from lrekit.components.nozzle.solvers.variational import RaoSolverConfig, solve_rao_bvp


def _config(ladder):
    return RaoSolverConfig(
        Rt=0.020, epsilon=10.0, gamma=1.4, pa_over_p0=0.0, length_pct=80.0,
        n_control=10, n_kernel=10, max_nfev=300, residual_tol=5e-3,
        evaluate_moc=False, starting_line_method="kliegel_levine",
        angle_boundary_mode="free", kernel_d_fraction_max=None,
        solver_backend="jax", jax_constraint_weight_ladder=ladder,
    )


def _count_residual_traces(monkeypatch, ladder) -> int:
    calls = {"n": 0}
    original = assembly.make_residual

    def counting_make_residual(sp):
        inner = original(sp)

        def residual(u, args=None):
            calls["n"] += 1          # Python side effect: runs per trace/eager call
            return inner(u, args)

        return residual

    monkeypatch.setattr(assembly, "make_residual", counting_make_residual)
    solve_rao_bvp(_config(ladder))
    monkeypatch.setattr(assembly, "make_residual", original)
    return calls["n"]


@pytest.mark.slow
def test_weight_ladder_reuses_one_lm_compile(monkeypatch):
    one = _count_residual_traces(monkeypatch, (1.0,))
    four = _count_residual_traces(monkeypatch, (1.0, 10.0, 30.0, 100.0))
    assert one > 0
    # Equal trace counts: rungs 2-4 hit the compile cache of rung 1.
    assert four == one, (one, four)
