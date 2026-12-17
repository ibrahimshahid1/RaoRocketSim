"""
tests/test_mdo_cooling_gate.py — Phase-4a AD-vs-FD acceptance gate.

Total derivatives of converged cooling outputs (throat wall temperature, jacket
Δp, coolant exit temperature) with respect to the differentiable design inputs
(P_c, ṁ_cool) must come from the implicit differentiation of the Newton root
(``solve_cooling``) and agree with re-solved central differences to ~1e-4 in the
smooth regime (plan §11 Phase-4a gate, §12.1 rule 4).  This is the property that
makes the block usable inside a gradient-based MDF optimizer: exact derivatives
through the converged state, free of finite-difference step-size noise.

IBR-54: the default mission now marches with the packaged RP-1 property table
(bulk properties at T_c, μ_w at T_wc*), so the gate covers the variable-
property path (≤ 1e-5 here, plus channel width and the gas transport inputs);
``_M_CONST`` keeps the constant-property path under the original 1e-4 gate.
"""

from __future__ import annotations

import numpy as np
import pytest

import lrekit.numerics.jax  # noqa: F401  -- float64
import jax
import jax.numpy as jnp

from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K
from lrekit.optimization.schema import MissionSpec
from lrekit.optimization.grid import build_station_grid
from lrekit.optimization.cooling import solve_cooling
from lrekit.thermochemistry.gas_transport import estimate_chamber_transport


_M = MissionSpec()                                    # RP-1 table (catalog)
_M_CONST = MissionSpec(coolant_property_table="constant")
_G = build_station_grid(jnp.asarray(0.025), jnp.asarray(8.0), _M)
_TI = _G.throat_index
# Gas transport test inputs: labelled SP-125 estimates (eqs. 4-15/4-16, PDF
# p. 110) for the constant-mode chamber M 22.5, gamma 1.222, Tc 6460 R.
_T = estimate_chamber_transport(gamma=1.222, MW_kg_per_kmol=22.5, Tc=6460.0 / 1.8)
_GAS = dict(gas_cp=jnp.asarray(_T.cp), gas_Pr=jnp.asarray(_T.Pr),
            gas_mu=jnp.asarray(_T.mu), gas_R=jnp.asarray(R_UNIVERSAL_J_KMOL_K / 22.5))
_BASE = dict(gamma=jnp.asarray(1.24), Tc=jnp.asarray(3550.0),
             c_star_del=jnp.asarray(1750.0))


def _out(T_wg, march):
    return jnp.stack([T_wg[_TI], march.dp_total, march.T_coolant_exit,
                      jnp.max(march.T_wc)])


def _outputs_of_Pc(Pc, mission=_M):
    T_wg, march = solve_cooling(_G, Pc=Pc, mdot_cool=jnp.asarray(1.02),
                                mission=mission, **_BASE, **_GAS)
    return _out(T_wg, march)


def _outputs_of_mdot(mdot, mission=_M):
    T_wg, march = solve_cooling(_G, Pc=jnp.asarray(3.0e6), mdot_cool=mdot,
                                mission=mission, **_BASE, **_GAS)
    return _out(T_wg, march)


def _outputs_of_width(w, mission=_M):
    T_wg, march = solve_cooling(_G, Pc=jnp.asarray(3.0e6),
                                mdot_cool=jnp.asarray(1.02), mission=mission,
                                channel_width=w, **_BASE, **_GAS)
    return _out(T_wg, march)


def _outputs_of_gas_Pr(Pr, mission=_M):
    gas = dict(_GAS, gas_Pr=Pr)
    T_wg, march = solve_cooling(_G, Pc=jnp.asarray(3.0e6),
                                mdot_cool=jnp.asarray(1.02), mission=mission,
                                **_BASE, **gas)
    return _out(T_wg, march)


def _outputs_of_p_out(p_out, mission=_M):
    T_wg, march = solve_cooling(_G, Pc=jnp.asarray(3.0e6),
                                mdot_cool=jnp.asarray(1.02), mission=mission,
                                coolant_outlet_pressure=p_out, **_BASE, **_GAS)
    return _out(T_wg, march)


def _central_fd(fn, x0, rel=1e-5):
    h = rel * x0
    return (np.asarray(fn(jnp.asarray(x0 + h)))
            - np.asarray(fn(jnp.asarray(x0 - h)))) / (2.0 * h)


@pytest.mark.parametrize("fn, x0", [(_outputs_of_Pc, 3.0e6),
                                    (_outputs_of_mdot, 1.02),
                                    (_outputs_of_width, 5.0e-4),
                                    (_outputs_of_gas_Pr, float(_T.Pr)),
                                    (_outputs_of_p_out, 3.6e6)])
def test_ad_matches_central_difference(fn, x0):
    """Variable-property (table) path: IFT derivatives vs central FD <= 1e-5."""
    ad = np.asarray(jax.jacfwd(fn)(jnp.asarray(x0)))
    fd = _central_fd(fn, x0)
    # relative agreement per output, with a small absolute floor
    denom = np.maximum(np.abs(fd), 1e-8)
    rel_err = np.abs(ad - fd) / denom
    print(fn.__name__, "rel err", rel_err)
    assert np.max(rel_err) < 1e-5, (
        f"AD-vs-FD rel err {rel_err} too large\n ad={ad}\n fd={fd}")


@pytest.mark.parametrize("fn, x0", [(_outputs_of_Pc, 3.0e6),
                                    (_outputs_of_mdot, 1.02)])
def test_ad_matches_central_difference_constant_mode(fn, x0):
    f = lambda x: fn(x, mission=_M_CONST)  # noqa: E731
    ad = np.asarray(jax.jacfwd(f)(jnp.asarray(x0)))
    fd = _central_fd(f, x0)
    denom = np.maximum(np.abs(fd), 1e-8)
    rel_err = np.abs(ad - fd) / denom
    assert np.max(rel_err) < 1e-4, (
        f"AD-vs-FD rel err {rel_err} too large\n ad={ad}\n fd={fd}")


def test_reverse_equals_forward_mode():
    """Adjoint (reverse) and direct (forward) total derivatives agree — the
    unified-derivatives identity (plan §4.3)."""
    x = jnp.asarray(3.0e6)
    fwd = np.asarray(jax.jacfwd(_outputs_of_Pc)(x))
    rev = np.asarray(jax.jacrev(_outputs_of_Pc)(x))
    np.testing.assert_allclose(fwd, rev, rtol=1e-8, atol=1e-8)


def test_block_is_jittable():
    """The converged-state evaluation is jit-safe (no host callbacks)."""
    jf = jax.jit(_outputs_of_Pc)
    out = np.asarray(jf(jnp.asarray(3.0e6)))
    ref = np.asarray(_outputs_of_Pc(jnp.asarray(3.0e6)))
    np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------- #
# IBR-54 round 3 C3-1: reverse == forward at an exactly sonic throat node      #
# --------------------------------------------------------------------------- #
# The single-start min-mass final iterate of round 2 (catalog coolant): at
# Rt = 0.035428784839519945 m, eps = 5.000000004814322 the throat node has
# (r/Rt)^2 == 1.0 exactly, where the 80-step Newton Mach inversion stalls on
# the double root and its unrolled derivative is singular (dM/dgamma ~ 1e28).
# Before the fix, reverse mode gave d(min coking)/dPc ~ -3e20 at the cooling
# level (con_jac coking/Pc ~ -4.5e24) against forward mode -2e-4 (-2.30).
_SONIC_RT = 0.035428784839519945
_SONIC_EPS = 5.000000004814322
_SONIC_PC = 2364891.103042865
#: round-2 NLP final iterate (unit box), free variables in
#: _OptimizationSpace.for_mission(MissionSpec()) order.
_U_FINAL_R2 = [0.19219802289841448, 1.0698493942603211e-10, 0.2589936189649792,
               0.2592480928686353, 0.31474767457036973, 0.4156199725114178,
               0.7333523111477698, 0.1728680102320759, 0.3449434819757606,
               1.0121772669145768e-11, 0.22267780135811158]


def _sonic_case():
    from lrekit.optimization.engine import chamber_surfaces_for
    from lrekit.optimization.grid import GridTopology
    from lrekit.optimization.nozzle import evaluate_contour

    s = chamber_surfaces_for(_M)

    def grid_of(th):
        return evaluate_contour(th[2], th[1], _M, GridTopology(),
                                gamma=s.gamma(th[0], _M.OF)).grid

    return s, grid_of


def test_sonic_safe_mach_pins_exactly_sonic_nodes():
    from lrekit.optimization.cooling import sonic_safe_mach

    _, grid_of = _sonic_case()
    th = jnp.asarray([_SONIC_PC, _SONIC_EPS, _SONIC_RT])
    g = grid_of(th)
    ti = g.throat_index
    assert float(g.area_ratio[ti]) == 1.0          # the exact-sonic precondition
    m = np.asarray(sonic_safe_mach(g))
    assert m[ti] == 1.0
    np.testing.assert_array_equal(np.delete(m, ti), np.delete(np.asarray(g.mach), ti))
    # derivative of the pinned node is exactly zero in both modes
    jr = np.asarray(jax.jacrev(lambda t: sonic_safe_mach(grid_of(t)))(th))
    jf = np.asarray(jax.jacfwd(lambda t: sonic_safe_mach(grid_of(t)))(th))
    assert np.all(jr[ti] == 0.0) and np.all(jf[ti] == 0.0)
    np.testing.assert_allclose(jr, jf, rtol=1e-10, atol=1e-12)


def test_sonic_node_tolerance_selects_only_the_throat_node():
    """SONIC_NODE_AREA_RATIO_TOL sits between float rounding at the throat
    node (|A/A* - 1| <= a few ulp, also under jit) and the geometric spacing
    of the nearest station (>= 1e-4) on sampled designs."""
    from lrekit.optimization.cooling import SONIC_NODE_AREA_RATIO_TOL
    from lrekit.optimization.grid import GridTopology

    topo = GridTopology()
    f = jax.jit(lambda Rt, eps, g: build_station_grid(Rt, eps, _M, topo, gamma=g).area_ratio)
    rng = np.random.default_rng(54)
    for _ in range(40):
        ar = np.asarray(f(rng.uniform(0.005, 0.08), rng.uniform(5.0, 50.0),
                          rng.uniform(1.12, 1.30)))
        ti = topo.throat_index
        assert abs(ar[ti] - 1.0) <= 1.0e-14 < SONIC_NODE_AREA_RATIO_TOL
        assert np.min(np.delete(ar, ti) - 1.0) >= 1.0e-4 > SONIC_NODE_AREA_RATIO_TOL


def test_sonic_safe_mach_pins_jit_rounded_throat():
    """Under jit the throat node can come out at A/A* = 1 + 4.4e-16 (IBR-54
    round 3, rand02); it must still be pinned, with zero derivative."""
    import dataclasses
    from lrekit.optimization.cooling import sonic_safe_mach

    ti = _G.throat_index
    g = dataclasses.replace(_G, area_ratio=_G.area_ratio.at[ti].set(1.0 + 4.440892098500626e-16))
    m = np.asarray(sonic_safe_mach(g))
    assert m[ti] == 1.0
    np.testing.assert_array_equal(np.delete(m, ti), np.delete(np.asarray(_G.mach), ti))


def test_cooling_reverse_equals_forward_at_exactly_sonic_throat():
    """min coking, max T_wg and dp_total w.r.t. (Pc, eps, Rt) at the sonic
    point: jacrev == jacfwd to 1e-8 relative (was ~1e20 vs O(1e-4))."""
    s, grid_of = _sonic_case()
    of = _M.OF

    def outs(th):
        Pc = th[0]
        gas = s.transport(Pc, of)
        T_wg, mar = solve_cooling(
            grid_of(th), Pc=Pc, gamma=s.gamma(Pc, of), Tc=s.Tc(Pc, of),
            c_star_del=0.97 * s.c_star_ideal(Pc, of), mdot_cool=jnp.asarray(1.5),
            mission=_M, gas_cp=gas.cp, gas_Pr=gas.Pr, gas_mu=gas.mu,
            gas_R=s.R_gas(Pc, of), coolant_outlet_pressure=1.26 * Pc)
        return jnp.stack([jnp.min(mar.coking_margin), jnp.max(T_wg), mar.dp_total,
                          mar.coolant_wall_subcritical_margin])

    th = jnp.asarray([_SONIC_PC, _SONIC_EPS, _SONIC_RT])
    jr = np.asarray(jax.jacrev(outs)(th))
    jf = np.asarray(jax.jacfwd(outs)(th))
    assert np.all(np.isfinite(jr))
    np.testing.assert_allclose(jr, jf, rtol=1e-8, atol=1e-12 * np.max(np.abs(jf)))
    # the NLP differentiates under jit, where the throat node may round to
    # A/A* = 1 + ulp: the jitted reverse Jacobian must agree as well
    jr_jit = np.asarray(jax.jit(jax.jacrev(outs))(th))
    np.testing.assert_allclose(jr_jit, jf, rtol=1e-8, atol=1e-12 * np.max(np.abs(jf)))


#: A random design (round-3 rev/fwd sweep point rand02, Pc 2.84 MPa, eps
#: 32.7) where the jitted throat node rounds to A/A* = 1 + 4.4e-16; before the
#: tolerance pin the jitted reverse Jacobian gave d(wall_temp)/d(eps) 1.7e3
#: against forward/FD -0.224.
_U_RAND02 = [0.29813315094913734, 0.6149758396371492, 0.9333997712226414,
             0.9354176641077089, 0.2821259378781251, 0.0590106855056203,
             0.04978022986972469, 0.4438679543592305, 0.6253233747053093,
             0.1815903222195823, 0.07346777643721726]


@pytest.mark.slow
@pytest.mark.parametrize("u_point", [_U_FINAL_R2, _U_RAND02], ids=["u_final_r2", "rand02"])
def test_nlp_constraint_jacobian_reverse_equals_forward_at_saved_iterate(u_point):
    """The NLP's con_jac (jacrev) equals jacfwd at the round-2 single-start
    final iterate (was coking/Pc -4.5e24 vs -2.30) and at the jit-rounded
    throat design, on every enforced row."""
    from lrekit.optimization.nlp import (
        CONSTRAINT_NAMES, DEFAULT_ENFORCED, _make_callables)

    idx = tuple(CONSTRAINT_NAMES.index(n) for n in DEFAULT_ENFORCED)
    _, _, _, con, con_jac = _make_callables(_M, 190.0, False, idx)
    u = jnp.asarray(u_point)
    jr = np.asarray(con_jac(u))
    jf = np.asarray(jax.jacfwd(con)(u))
    assert np.all(np.isfinite(jr))
    scale = np.maximum(np.maximum(np.abs(jr), np.abs(jf)), 1e-6)
    assert float(np.max(np.abs(jr - jf) / scale)) <= 1e-8
