"""IBR-53 round 2 / S10 (a): the C-D trace closes along the kernel start line.

Below eps ~3.3 (gamma 1.24, L80, n24) the reversed C+ characteristic from D
reaches the kernel's initial-value line ``rrcs[0]`` above the axis (foot at
r/Rt 0.005-0.082, builds/ibr53/r2/solver2/q1_s10_admap.log), so
``trace_kernel_cd`` had no axis point and the thrust surface was flagged
incomplete although its mass residual was <= 0.66 %.  The trace now closes
along the start line from its axis node to the foot.  Checks:

* a short trace closes along the start line, reaches the axis, stays
  monotone in r, and carries the same mass flux as the BD row from the
  axis to D (a closed region of the computed shock-free kernel flow);
* a trace that reaches the axis inside the kernel is unchanged;
* (slow) the eps 3.0 / L80 / gamma 1.24 valid design now has a complete
  C-D-E surface and is promoted with the unchanged gate thresholds.
"""

from __future__ import annotations

import math

import pytest

import lrekit.components.nozzle.solvers.nasa as nasa

GAMMA = 1.24
RT = 0.02


@pytest.fixture(scope="module")
def kernel():
    return nasa.build_kernel(RT, 0.382 * RT, math.radians(18.0), GAMMA, 10,
                             Ru=1.5 * RT, dtheta_limit=math.radians(0.25))


def _axis_to_d_mass(row, i):
    return nasa.curve_mass_flux(nasa._flow_node_seq(list(reversed(row[i:]))), GAMMA)


@pytest.mark.parametrize("index", [0, 2, 5])
def test_short_trace_closes_along_the_start_line(kernel, index):
    row = kernel.rrcs[-1]
    cd, diag = nasa.trace_kernel_cd(kernel, row[index].to_flow_node())
    assert diag["method"] == "nasa_kernel_row_connectivity+start_line_closure"
    assert diag["start_line_closure_points"] > 0
    assert 0.0 < diag["start_line_closure_foot_r_over_rt"] < 1.0
    assert diag["reached_axis"] and diag["monotone_axis_to_d_radius"]
    assert abs(cd[0].r) <= 1e-8 * RT
    assert cd[-1].x == row[index].x and cd[-1].r == row[index].r
    throat = kernel.massflow[0][0]
    # Measured 7.0e-4 / 4.3e-4 at n_kernel 10; the kernel's own BD-row vs
    # start-line mass difference is 6.8e-4 at this resolution.
    assert abs(nasa.curve_mass_flux(cd, GAMMA) - _axis_to_d_mass(row, index)) / throat < 2e-3


def test_trace_reaching_the_axis_inside_the_kernel_is_unchanged(kernel):
    row = kernel.rrcs[-1]
    index = len(row) // 2
    cd, diag = nasa.trace_kernel_cd(kernel, row[index].to_flow_node())
    assert diag["method"] == "nasa_kernel_row_connectivity"
    assert diag["start_line_closure_points"] == 0
    assert diag["start_line_closure_foot_r_over_rt"] == 0.0
    assert diag["reached_axis"]
    throat = kernel.massflow[0][0]
    assert abs(nasa.curve_mass_flux(cd, GAMMA) - _axis_to_d_mass(row, index)) / throat < 2e-5


@pytest.mark.slow
def test_low_area_ratio_valid_design_has_a_complete_thrust_surface():
    """eps 3.0 / L80 / gamma 1.24 / prod24: before S10 (a) the C-D-E surface
    was incomplete (reached_axis False, mass residual -0.199 %) and the design
    was geometric_approximation; measured after: complete, mass residual
    -8.8e-5, promoted (builds/ibr53/r2/solver3/dbg_s10a)."""
    import gc

    import jax

    import lrekit.components.nozzle.solvers.wall_stations as ws

    req = ws.RaoWallRequest(epsilon=3.0, gamma=GAMMA, length_pct=80.0)
    status, sol, _ = ws._solve(ws.rao_wall_config(req))
    try:
        assert status == "ok"
        ts = sol.construction_diagnostics["thrust_sanity"]
        assert ts["cde_reconstruction_complete"]
        assert abs(ts["cde_mass_residual_rel"]) < 1e-3
        assert sol.reliability.value == "rao_variational_residual_solved"
    finally:
        jax.clear_caches()
        gc.collect()
