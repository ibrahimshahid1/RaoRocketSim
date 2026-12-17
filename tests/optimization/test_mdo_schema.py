"""Phase-1 gate (plan §11 row 1): schema pytrees + scaling are jit / jacfwd /
jacrev clean with no host callbacks."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from lrekit.core.gas_dynamics import characteristic_velocity  # noqa: E402
from lrekit.optimization.scaling import ScaledSpace  # noqa: E402
from lrekit.optimization.schema import (  # noqa: E402
    DesignLayout,
    DesignVector,
    MissionSpec,
    default_design_space,
)


def test_design_vector_pytree_roundtrip():
    # 4-keyword construction keeps the whole-engine vars at their defaults
    # (the skeleton-compatible path); the pytree still carries all six leaves.
    x = DesignVector(Pc=jnp.asarray(3.0e6), eps=jnp.asarray(8.0),
                     dp_f_frac=jnp.asarray(0.2), dp_o_frac=jnp.asarray(0.2))
    leaves, treedef = jax.tree_util.tree_flatten(x)
    assert len(leaves) == 13          # 12 hardware vars + O/F
    x2 = jax.tree_util.tree_unflatten(treedef, leaves)
    assert float(x2.eps) == 8.0
    # ``layout`` is pytree AUX, not a leaf, so it survives the
    # roundtrip without ever entering the traced graph.
    assert x2.of_is_variable is False
    assert x2.layout == DesignLayout.fixed_of()
    assert float(x2.D_pintle) == pytest.approx(0.020)     # defaulted
    assert float(x2.N_rpm) == pytest.approx(30000.0)      # defaulted
    assert float(x2.film_frac) == pytest.approx(0.0)      # defaulted (pure regen)
    # full 6-long array roundtrip sets all variables
    arr = DesignVector(
        Pc=jnp.asarray(3.0e6), eps=jnp.asarray(8.0), dp_f_frac=jnp.asarray(0.2),
        dp_o_frac=jnp.asarray(0.2), D_pintle=jnp.asarray(0.018),
        N_rpm=jnp.asarray(4.0e4)).to_array()
    x3 = DesignVector.from_contract_array(arr, DesignLayout.fixed_of())
    assert float(x3.Pc) == pytest.approx(3.0e6)
    assert float(x3.N_rpm) == pytest.approx(4.0e4)
    # a 4-long array still builds — defaults fill the rest (skeleton path)
    with pytest.warns(DeprecationWarning):
        x4 = DesignVector.from_array(jnp.asarray([3.0e6, 8.0, 0.2, 0.2]))
    assert float(x4.D_pintle) == pytest.approx(0.020)
    assert float(x4.film_frac) == pytest.approx(0.0)
    assert DesignVector.names() == (
        "Pc", "eps", "dp_f_frac", "dp_o_frac", "D_pintle", "N_rpm",
        "channel_width", "channel_height", "film_frac", "t_wall",
        "t_post", "D_cg", "OF")
    # Compatibility construction no longer creates a numerical sentinel.
    assert x4.of_is_variable is False
    assert float(x4.OF) == pytest.approx(MissionSpec().OF)


def test_explicit_layout_separates_active_and_contract_vectors():
    mission = MissionSpec.for_propellant("LOX/LCH4", 5_000.0)
    layout = mission.design_layout()
    active = jnp.asarray([s.ref() for s in default_design_space(mission)])
    x = DesignVector.from_active_array(active, layout, fixed_of=mission.OF)

    assert layout == DesignLayout.fixed_of()
    assert x.to_active_array().shape == (12,)
    assert x.to_contract_array().shape == (13,)
    assert float(x.to_contract_array()[-1]) == pytest.approx(mission.OF)

    variable_layout = DesignLayout.variable_of()
    variable = DesignVector.from_active_array(
        jnp.concatenate([active, jnp.asarray([2.6])]), variable_layout
    )
    assert variable.to_active_array().shape == (13,)
    assert float(variable.to_contract_array()[-1]) == pytest.approx(2.6)


def test_scaled_space_roundtrip_and_membership():
    space = default_design_space()
    S = ScaledSpace.from_specs(space)
    x = jnp.asarray([3.0e6, 8.0, 0.2, 0.25, 0.020, 3.0e4, 5.0e-4, 1.5e-3, 0.1,
                     8.0e-4, 1.5e-3, 0.017])
    z = S.to_unit(x)
    assert np.all((np.asarray(z) >= 0) & (np.asarray(z) <= 1))
    x2 = S.to_physical(z)
    np.testing.assert_allclose(np.asarray(x2), np.asarray(x), rtol=1e-14)
    assert bool(S.contains(x))
    bad = jnp.asarray([9.9e6, 8.0, 0.2, 0.25, 0.020, 3.0e4, 5.0e-4, 1.5e-3, 0.1,
                       8.0e-4, 1.5e-3, 0.017])
    assert not bool(S.contains(bad))


def test_mission_cstar_matches_gas_dynamics_oracle():
    # Re-baseline (IBR-54): MissionSpec.c_star_ideal() evaluates the selected
    # chamber surfaces.  In the explicit constant mode that is the CPG c* of
    # the scalar constants (now the SP-125 p94 set); with the packaged CEA
    # table (default) it is the CPG frozen c* of (gamma_fr, Ru/MW, Tc) at the
    # 3 MPa reference and the mission O/F.
    m = MissionSpec(cea_table_path="constant")
    oracle = characteristic_velocity(m.gamma, m.R_gas, m.Tc)
    assert m.c_star_ideal() == pytest.approx(oracle, rel=1e-14)

    t = MissionSpec()
    st = t.chamber_state_host(3.0e6)
    table_oracle = characteristic_velocity(st["gamma"], st["R_gas"], st["Tc"])
    assert t.c_star_ideal() == pytest.approx(table_oracle, rel=1e-12)


def test_mission_uses_distinct_traditional_top_throat_fillet_factors():
    m = MissionSpec()
    assert m.throat_ru_factor == pytest.approx(1.5)
    assert m.throat_rd_factor == pytest.approx(0.382)


def test_mission_can_override_recommended_pc_search_window():
    mission = MissionSpec(
        chamber_pressure_search_min_pa=2.0e6,
        chamber_pressure_search_max_pa=8.0e6,
    )
    pc = default_design_space(mission)[0]
    assert pc.name == "Pc"
    assert pc.lower == pytest.approx(2.0e6)
    assert pc.upper == pytest.approx(8.0e6)


@pytest.mark.parametrize(
    "overrides",
    [
        {"chamber_pressure_search_min_pa": 0.0},
        {"chamber_pressure_search_max_pa": np.inf},
        {
            "chamber_pressure_search_min_pa": 8.0e6,
            "chamber_pressure_search_max_pa": 2.0e6,
        },
    ],
)
def test_mission_rejects_invalid_pc_search_window(overrides):
    with pytest.raises(ValueError, match="search|finite|positive|min < max"):
        MissionSpec(**overrides)


def test_two_branch_fuel_architecture_rejects_an_untracked_third_bypass():
    with pytest.raises(ValueError, match="cooling_fraction must therefore equal 1.0"):
        MissionSpec(cooling_fraction=0.9)


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_mission_rejects_nonphysical_mixture_ratio(value):
    with pytest.raises(ValueError, match="finite and positive"):
        MissionSpec(OF=value)


def test_phase1_gate_jit_and_jacobians_no_callbacks():
    """A jitted scalar of the design pytree; jacfwd and jacrev both run and
    agree — the plan's Phase-1 completion gate on the schema layer."""
    space = default_design_space()
    S = ScaledSpace.from_specs(space)
    mission = MissionSpec()
    layout = mission.design_layout()

    @jax.jit
    def evaluate(z):
        x = DesignVector.from_active_array(
            S.to_physical(z), layout, fixed_of=mission.OF
        )
        # algebra spanning all twelve fields, smooth in the box
        return (x.Pc / 1e6) ** 0.8 * jnp.sqrt(x.eps) \
            + 10.0 * x.dp_f_frac * x.dp_o_frac \
            + 1.0e3 * x.D_pintle + x.N_rpm / 1.0e5 \
            + 1.0e3 * x.channel_width + 1.0e2 * x.channel_height \
            + 2.0 * x.film_frac + 1.0e2 * x.t_wall \
            + 1.0e2 * x.t_post + 10.0 * x.D_cg

    z0 = jnp.full((len(space),), 0.5)
    v = evaluate(z0)
    assert np.isfinite(float(v))
    g_fwd = jax.jacfwd(evaluate)(z0)
    g_rev = jax.jacrev(evaluate)(z0)
    np.testing.assert_allclose(np.asarray(g_fwd), np.asarray(g_rev),
                               rtol=1e-12)
    assert np.all(np.isfinite(np.asarray(g_fwd)))


def test_bare_mission_coolant_constants_are_the_generated_rp1_block():
    """IBR-54 G3-4: the class defaults are the same generated table values as
    the LOX/RP-1 catalog entry, so a bare MissionSpec and
    ``for_propellant('lox/rp-1')`` describe one fluid, and both say where the
    numbers come from."""
    import lrekit.optimization.propellants as props
    from lrekit.optimization.coolant_properties import evaluate_coolant_state

    m = MissionSpec()
    host = evaluate_coolant_state("rp1", 300.0, 5.0e6, strict=True)
    for attr, key in (("rho_cool", "rho"), ("cp_cool", "cp"),
                      ("k_cool", "k"), ("mu_cool", "mu"),
                      ("coolant_sound_speed", "w")):
        assert getattr(m, attr) == pytest.approx(float(host[key]), rel=1e-12)
    feed = evaluate_coolant_state("rp1", 300.0, 2.3e6, strict=True)
    assert m.rho_fuel == pytest.approx(float(feed["rho"]), rel=1e-12)
    rp1 = props.get_propellant("lox/rp-1")
    for attr in ("rho_cool", "cp_cool", "k_cool", "mu_cool",
                 "coolant_sound_speed", "rho_fuel", "film_latent_heat",
                 "cp_cool_vapor", "film_mu_vapor", "p_vapor_fuel"):
        assert getattr(m, attr) == getattr(rp1, attr), attr
    assert m.coolant_constants_source == props.RP1_COOLANT_CONSTANTS_SOURCE
    assert m.film_constants_source == "unsourced screening estimate (owner action)"
