"""IBR-54 C2: sampled coolant property surfaces (``coolant_properties``).

* JAX evaluation equals the NumPy host twin to <= 1e-13 relative;
* gradients w.r.t. (T, p) match central finite differences at >= 5 random
  off-grid points, and are finite everywhere inside the box;
* C1 continuity across interior knots (value and first derivative);
* hold-out points (generator backend truth stored in the table) are reproduced
  with max <= 1e-3 relative; max and RMS are reported per field;
* ``domain_margin`` is 0 on the box boundary, > 0 inside, < 0 outside, and the
  host twin raises a typed ``PropertyDomainError`` outside when strict;
* jit and vmap work;
* the selection rule (catalog / constant / path) and the identity strings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import lrekit.numerics.jax  # noqa: F401  -- float64
import jax
import jax.numpy as jnp

from lrekit.components.cooling import coolant_table as ctab
from lrekit.optimization.coolant_properties import (
    FIELDS,
    PropertyDomainError,
    coolant_property_identity,
    coolant_surfaces_for,
    coolant_surfaces_for_coolant,
    evaluate_coolant_state,
    load_coolant_table,
)


@pytest.fixture(scope="module")
def surf():
    return load_coolant_table(coolant="rp1")


def _interior_points(surf, n, seed):
    rng = np.random.default_rng(seed)
    T0, T1 = surf.T_bounds
    p0, p1 = surf.p_bounds
    T = rng.uniform(T0 + 1.0, T1 - 1.0, n)
    p = np.exp(rng.uniform(np.log(p0) + 1e-3, np.log(p1) - 1e-3, n))
    return T, p


def test_jax_matches_host_twin(surf):
    T, p = _interior_points(surf, 400, 1)
    jv = np.asarray(surf.props(jnp.asarray(T), jnp.asarray(p)))
    hv = surf.evaluate_host(T, p, strict=True)
    for k, name in enumerate(FIELDS):
        rel = np.abs(jv[:, k] / np.asarray(hv[name]) - 1.0)
        assert rel.max() <= 1e-13, (name, rel.max())


def test_holdout_reproduced_and_reported(surf):
    tab = surf.table
    out = surf.evaluate_host(tab.holdout_T, tab.holdout_p, strict=True)
    report = {}
    for name in FIELDS:
        rel = np.abs(np.asarray(out[name]) / tab.holdout[name] - 1.0)
        report[name] = (float(rel.max()), float(np.sqrt(np.mean(rel ** 2))))
        assert rel.max() <= 1e-3, (name, report[name])
    print("hold-out max/RMS relative:", report)


@pytest.mark.parametrize("name", FIELDS)
def test_gradient_matches_central_difference(surf, name):
    T, p = _interior_points(surf, 8, 11)
    f = lambda t, q: surf.spline.field(name, t, q)  # noqa: E731
    gT = jax.vmap(jax.grad(f, argnums=0))(jnp.asarray(T), jnp.asarray(p))
    gp = jax.vmap(jax.grad(f, argnums=1))(jnp.asarray(T), jnp.asarray(p))
    hT = 1e-4
    for i in range(T.size):
        # central FD on the same interpolant (host twin), step inside a cell
        fdT = (surf.spline.field_host(name, T[i] + hT, p[i])
               - surf.spline.field_host(name, T[i] - hT, p[i])) / (2 * hT)
        hp = 1e-7 * p[i]
        fdp = (surf.spline.field_host(name, T[i], p[i] + hp)
               - surf.spline.field_host(name, T[i], p[i] - hp)) / (2 * hp)
        assert np.isfinite(float(gT[i])) and np.isfinite(float(gp[i]))
        assert float(gT[i]) == pytest.approx(float(fdT), rel=2e-5, abs=1e-12 * abs(float(fdT)) + 1e-30)
        assert float(gp[i]) == pytest.approx(float(fdp), rel=2e-5, abs=1e-30)


def test_c1_continuity_across_knots(surf):
    T_nodes = surf.table.T_grid
    p_nodes = surf.table.p_grid
    eps = 1e-7
    rng = np.random.default_rng(5)
    iT = rng.integers(1, T_nodes.size - 1, 12)
    ip = rng.integers(1, p_nodes.size - 1, 12)
    for name in FIELDS:
        f = lambda t, q: surf.spline.field(name, t, q)  # noqa: E731
        dT = jax.grad(f, argnums=0)
        for i, j in zip(iT, ip):
            Tk = float(T_nodes[i])
            pm = float(np.sqrt(p_nodes[j] * p_nodes[j - 1]))
            lo, hi = f(Tk - eps, pm), f(Tk + eps, pm)
            assert float(hi) == pytest.approx(float(lo), rel=1e-6)
            glo, ghi = float(dT(Tk - eps, pm)), float(dT(Tk + eps, pm))
            assert ghi == pytest.approx(glo, rel=1e-4, abs=1e-9 * abs(float(lo)))


def test_domain_margin_and_typed_refusal(surf):
    T0, T1 = surf.T_bounds
    p0, p1 = surf.p_bounds
    edge = surf.domain_margin(jnp.asarray([T0, T1, 400.0, 400.0]),
                              jnp.asarray([5e6, 5e6, p0, p1]))
    np.testing.assert_allclose(np.asarray(edge), 0.0, atol=1e-12)
    inside = float(surf.domain_margin(jnp.asarray(400.0), jnp.asarray(5e6)))
    assert inside > 0.0
    for T, p in ((T0 - 5.0, 5e6), (T1 + 5.0, 5e6), (400.0, 0.5 * p0), (400.0, 2 * p1)):
        assert float(surf.domain_margin(jnp.asarray(T), jnp.asarray(p))) < 0.0
        with pytest.raises(PropertyDomainError):
            surf.evaluate_host(T, p, strict=True)
        out = surf.evaluate_host(T, p)
        assert out["status"] == "clamped_outside_table" and out["clamped_count"] == 1
        assert np.isfinite(out["rho"])
    assert float(surf.outside_count(jnp.asarray([T0 - 1.0, 400.0]),
                                    jnp.asarray([5e6, 5e6]))) == 1.0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_queries_never_report_success(surf, bad):
    for T, p in (([300., bad], 5e6), (300., [5e6, bad])):
        for strict in (False, True):
            with pytest.raises(PropertyDomainError, match="finite"):
                surf.evaluate_host(T, p, strict=strict)
        assert float(surf.outside_count(jnp.asarray(T), jnp.asarray(p))) == 1


def test_jit_vmap_and_shapes(surf):
    T, p = _interior_points(surf, 16, 3)
    direct = np.asarray(surf.props(jnp.asarray(T), jnp.asarray(p)))
    jitted = np.asarray(jax.jit(surf.props)(jnp.asarray(T), jnp.asarray(p)))
    mapped = np.asarray(jax.vmap(surf.props)(jnp.asarray(T), jnp.asarray(p)))
    np.testing.assert_allclose(jitted, direct, rtol=1e-14)
    np.testing.assert_allclose(mapped, direct, rtol=1e-14)
    assert direct.shape == (16, len(FIELDS))
    st = surf.state(jnp.asarray(300.0), jnp.asarray(5e6))
    assert set(st) == set(FIELDS) and np.shape(st["rho"]) == ()


def test_physical_trends(surf):
    """Liquid-side sanity of the interpolant (not a validation claim)."""
    T = jnp.linspace(280.0, 600.0, 33)
    p = jnp.full_like(T, 5e6)
    st = surf.state(T, p)
    assert np.all(np.diff(np.asarray(st["rho"])) < 0)   # density falls with T
    assert np.all(np.diff(np.asarray(st["mu"])) < 0)    # liquid viscosity falls
    assert np.all(np.diff(np.asarray(st["cp"])) > 0)    # liquid cp rises
    # viscosity at 293 K vs 373 K differs ~3x (Outcalt 2009 Table 4 trend)
    mu = surf.state(jnp.asarray([293.38, 373.15]), jnp.asarray([2.3e6, 2.3e6]))["mu"]
    assert 2.5 < float(mu[0] / mu[1]) < 3.5


def test_evaluate_coolant_state_contract():
    out = evaluate_coolant_state("RP-1", np.array([300.0, 450.0]), 5e6)
    for name in FIELDS:
        assert np.all(np.asarray(out[name]) > 0)
    assert out["status"] == "ok" and out["clamped_count"] == 0
    assert out["backend"].startswith("rp1_coolant_interim_v1:")
    assert len(out["content_sha256"]) == 64
    with pytest.raises(ctab.CoolantTableError):
        evaluate_coolant_state("methane", 120.0, 5e6)


@dataclass(frozen=True)
class _Mission:
    propellant_name: str = "LOX/RP-1"
    coolant_property_table: str = "catalog"


def test_selection_rule_catalog_constant_path(surf):
    assert coolant_surfaces_for(_Mission()) is surf
    assert coolant_surfaces_for(_Mission(coolant_property_table="constant")) is None
    # a coolant without a packaged table: constants, labelled
    assert coolant_surfaces_for(_Mission(propellant_name="LOX/LCH4")) is None
    backend, sha = coolant_property_identity(_Mission(propellant_name="LOX/LCH4"))
    assert backend.startswith("constant_screening(") and sha is None
    backend, sha = coolant_property_identity(_Mission())
    assert backend == f"rp1_coolant_interim_v1:{surf.content_sha256[:12]}"
    assert sha == surf.content_sha256
    # explicit path: same table, validated by its own hash
    by_path = coolant_surfaces_for(_Mission(coolant_property_table=surf.table.path))
    assert by_path.content_sha256 == surf.content_sha256
    # a table for a different coolant is refused
    with pytest.raises(ctab.CoolantTableError, match="coolant"):
        coolant_surfaces_for_coolant("methane", surf.table.path)


def test_selection_rule_propagates_missing_catalog(monkeypatch, tmp_path):
    from lrekit.optimization import coolant_properties as props

    props._catalog_coolants.cache_clear()
    original = ctab.read_catalog
    monkeypatch.setattr(ctab, "read_catalog", lambda path: original(tmp_path / "missing.json"))
    with pytest.raises(ctab.CoolantTableError, match="catalog missing"):
        coolant_surfaces_for(_Mission())
    assert coolant_surfaces_for(_Mission(coolant_property_table="constant")) is None


def test_envelope_report_is_informational(surf):
    rep = surf.envelope_report(np.array([300.0, 700.0]), 5e6)
    assert set(rep) >= {"rho", "mu", "k", "cp", "w"}
    assert rep["k"]["fraction_beyond_measured"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# IBR-54 round 3: pseudo-critical line, literature Tc, registry lookup (C3-3/6)
# --------------------------------------------------------------------------- #
# Reference T_pc(p) values of the packaged table (dense argmax_T cp, round-3
# plan; acceptance 0.5 K).
_TPC_REFERENCE = [(2.30e6, 683.5), (2.87e6, 701.7), (3.57e6, 721.8),
                  (4.45e6, 743.4), (5.54e6, 768.2)]


def _dense_argmax_T(surf, p, lo=600.0, n=150001):
    T = np.linspace(lo, surf.T_bounds[1], n)
    cp = surf.spline.field_host("cp", T, np.full_like(T, p), check_domain=False)
    return T[int(np.argmax(cp))], int(np.argmax(cp)) == n - 1


@pytest.mark.parametrize("p,T_ref", _TPC_REFERENCE)
def test_pseudo_critical_temperature_reference_values(surf, p, T_ref):
    T_jnp = float(surf.pseudo_critical_temperature(jnp.asarray(p)))
    T_host = float(surf.pseudo_critical_temperature_host(p))
    assert T_jnp == pytest.approx(T_host, abs=1e-9)
    assert abs(T_jnp - T_ref) <= 0.5
    T_dense, _ = _dense_argmax_T(surf, p)
    assert abs(T_jnp - T_dense) <= 0.05
    assert bool(surf.pseudo_critical_in_box(p))


def test_pseudo_critical_held_out_and_edge_flags(surf):
    """Held-out isobars midway between pressure nodes: |T_pc - dense argmax|
    max <= 0.6 K, RMS <= 0.15 K over the in-box range; isobars whose cp
    maximum sits on the 800 K edge (p >~ 6.9 MPa) are flagged; there the
    curve rings at most 0.3 K above the edge value and, in the one kink
    interval (6.64-7.13 MPa nodes), sits up to 2 K below it (conservative:
    a lower reference temperature)."""
    pn = np.asarray(surf.spline.y_nodes)
    mids = np.sqrt(pn[:-1] * pn[1:])
    err, flagged = [], []
    for p in mids:
        T_dense, at_edge = _dense_argmax_T(surf, p)
        assert bool(surf.pseudo_critical_in_box(p)) == (not at_edge)
        if at_edge:
            flagged.append(p)
            T_curve = float(surf.pseudo_critical_temperature_host(p))
            assert 798.0 < T_curve < 800.3
        else:
            err.append(float(surf.pseudo_critical_temperature_host(p)) - T_dense)
    err = np.asarray(err)
    assert np.max(np.abs(err)) <= 0.6 and np.sqrt(np.mean(err ** 2)) <= 0.15
    assert flagged and 6.5e6 < min(flagged) < 7.5e6
    assert bool(surf.pseudo_critical_in_box(2.3e6))
    assert not np.any(surf.pseudo_critical_in_box(np.array([8e6, 2e7])))
    meth = surf.pseudo_critical_method
    assert "not-a-knot" in meth["interpolant"]
    assert 6.5e6 < meth["edge_flagged_pressure_min_Pa"] < 7.5e6


def test_pseudo_critical_temperature_gradient_and_c1(surf):
    g = jax.grad(lambda p: surf.pseudo_critical_temperature(p))
    for p in (2.35e6, 2.9e6, 3.33e6, 4.0e6, 5.1e6, 6.0e6):
        h = 1e-6 * p
        fd = (float(surf.pseudo_critical_temperature_host(p + h))
              - float(surf.pseudo_critical_temperature_host(p - h))) / (2 * h)
        assert float(g(jnp.asarray(p))) == pytest.approx(fd, rel=1e-6)
    knots = surf._pseudo_critical_curve.knots
    for j in range(1, knots.size - 1):
        pk = float(np.exp(knots[j]))
        left = float(g(jnp.asarray(pk * (1.0 - 1e-10))))
        right = float(g(jnp.asarray(pk * (1.0 + 1e-10))))
        assert left == pytest.approx(right, rel=1e-6)


def test_tc_literature_and_evaluate_coolant_state_pseudo_critical(surf):
    from lrekit.core.coolants import RP1_HUBER2009_TC_K

    assert surf.Tc_literature() == RP1_HUBER2009_TC_K == 677.0
    out = evaluate_coolant_state("rp1", np.array([300.0, 450.0]),
                                 np.array([3.57e6, 8.0e6]))
    assert out["Tc_literature"] == 677.0
    np.testing.assert_allclose(
        out["T_pc"], surf.pseudo_critical_temperature_host([3.57e6, 8.0e6]))
    assert list(out["T_pc_in_box"]) == [True, False]


def test_mission_coolant_name_maps_only_the_registry_lookup_to_none():
    from lrekit.optimization.coolant_properties import mission_coolant_name

    assert mission_coolant_name(_Mission()) == "rp1"
    assert mission_coolant_name(_Mission(propellant_name="LOX/unobtainium")) is None

    class _NoName:
        coolant_property_table = "catalog"

    with pytest.raises(AttributeError):
        mission_coolant_name(_NoName())
