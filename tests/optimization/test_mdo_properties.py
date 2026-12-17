"""ChamberSurfaces v2 gates (IBR-54).

The C2 interpolant itself (values vs SciPy's interpolating
RectBivariateSpline, node reproduction, C2 continuity, jax.grad vs FD of the
host twin, domain margin) is gated in ``test_spline_table.py``.  This file
gates the chamber bundle built on it: the frozen-chamber gas model (gamma =
gamma_fr, R = Ru/MW, CPG c*), the transport accessors, the explicit constant
mode, domain policy, table identity, and the v2-only loader.

Synthetic tables are written with
``chamber_table.write_synthetic_chamber_table`` and are labelled
``synthetic_chamber_table_v2:<sha12>`` -- never as CEA data.

Re-baseline note: the v1 file tested the retired PCHIP ``Pchip1D`` /
``PropertySurface2D`` classes and ``fritsch_carlson_slopes``/``save_tables``.
The PCHIP slope parity test now lives in test_spline_table (pchip method);
the v1 writer no longer exists.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K  # noqa: E402
from lrekit.core.gas_dynamics import characteristic_velocity  # noqa: E402
from lrekit.optimization.properties import (  # noqa: E402
    CONSTANT_UNBOUNDED,
    ChamberSurfaces,
    PropertyDomainError,
    constant_chamber_surfaces,
    load_chamber_surfaces,
    surfaces_for_mission,
)
from lrekit.optimization.schema import MissionSpec  # noqa: E402
from lrekit.thermochemistry.chamber_table import write_synthetic_chamber_table  # noqa: E402


def _write_table(path, *, propellant="LOX/RP-1", flat=False):
    Pc = np.geomspace(1.0e6, 6.0e6, 6)
    OF = np.linspace(1.5, 3.5, 6)
    P, O = np.meshgrid(Pc, OF, indexing="ij")
    write_synthetic_chamber_table(
        path, propellant=propellant, Pc_grid=Pc, OF_grid=OF,
        gamma_fr=1.22 + 1.0e-9 * P,
        Tc=3500.0 + 0.0 * P if flat else 3500.0 - 100.0 * O,
        MW=22.0 + 0.0 * P if flat else 20.0 + 1.0 * O,
        mu=1.0e-4, Pr_fr=0.62,
    )
    return path


def test_constant_surfaces_reproduce_constants_cstar_and_label():
    cs = constant_chamber_surfaces(gamma=1.24, Tc=3550.0, R_gas=346.0,
                                   source="unit-test constants")
    assert float(cs.gamma(3.0e6, 2.3)) == pytest.approx(1.24, rel=1e-12)
    assert float(cs.Tc(2.0e6, 3.0)) == pytest.approx(3550.0, rel=1e-12)
    assert float(cs.R_gas(2.0e6, 3.0)) == pytest.approx(346.0, rel=1e-12)
    cstar = float(cs.c_star_ideal(3.0e6, 2.3))
    assert cstar == pytest.approx(characteristic_velocity(1.24, 346.0, 3550.0), rel=1e-12)
    assert isinstance(cs, ChamberSurfaces)
    assert cs.domain_policy == CONSTANT_UNBOUNDED
    assert cs.label == "constant_screening(unit-test constants)"
    # transport is the labelled SP-125 estimate unless given explicitly
    assert cs.transport_is_estimate is True
    explicit = constant_chamber_surfaces(gamma=1.24, Tc=3550.0, R_gas=346.0,
                                         cp=2000.0, Pr=0.6, mu=1e-4, source="x")
    assert explicit.transport_is_estimate is False
    assert float(explicit.cp(3e6, 2.3)) == pytest.approx(2000.0, rel=1e-12)


def test_gas_model_is_frozen_gamma_ru_over_mw_and_cpg_cstar(tmp_path):
    s = load_chamber_surfaces(str(_write_table(tmp_path / "t.npz")),
                              expected_propellant="LOX/RP-1")
    Pc, OF = 2.5e6, 2.4
    g = float(s.gamma(Pc, OF))
    MW = float(s.MW(Pc, OF))
    R = float(s.R_gas(Pc, OF))
    assert R == pytest.approx(R_UNIVERSAL_J_KMOL_K / MW, rel=1e-14)
    assert float(s.c_star_ideal(Pc, OF)) == pytest.approx(
        characteristic_velocity(g, R, float(s.Tc(Pc, OF))), rel=1e-12)
    tr = s.transport(Pc, OF)
    assert float(tr.Pr) == pytest.approx(0.62, rel=1e-12)
    assert float(tr.mu) == pytest.approx(1.0e-4, rel=1e-12)
    assert float(s.k(Pc, OF)) == pytest.approx(float(tr.mu) * float(tr.cp) / 0.62, rel=1e-10)
    assert s.label.startswith("synthetic_chamber_table_v2:")
    assert s.thermochemistry_mode == "frozen_chamber"
    host = s.evaluate_host(Pc, OF)
    assert host["gamma"] == pytest.approx(g, rel=1e-13)
    assert host["c_star_ideal"] == pytest.approx(float(s.c_star_ideal(Pc, OF)), rel=1e-12)


def test_gradients_flow_through_cstar_and_transport(tmp_path):
    s = load_chamber_surfaces(str(_write_table(tmp_path / "t.npz")),
                              expected_propellant="LOX/RP-1")
    dcdof = jax.grad(lambda of: s.c_star_ideal(jnp.asarray(2.5e6), of))(jnp.asarray(2.4))
    h = 1e-6
    fd = (float(s.c_star_ideal(2.5e6, 2.4 + h)) - float(s.c_star_ideal(2.5e6, 2.4 - h))) / (2 * h)
    assert float(dcdof) == pytest.approx(fd, rel=1e-6)


def test_sampled_domain_margin_is_exact_on_the_boundary(tmp_path):
    s = load_chamber_surfaces(str(_write_table(tmp_path / "table.npz")))
    assert float(s.domain_margin(1.0e6, 2.0)) == 0.0
    assert float(s.domain_margin(3.0e6, 1.5)) == 0.0
    assert float(s.domain_margin(3.0e6, 2.0)) > 0.0
    assert float(s.domain_margin(0.9e6, 2.0)) < 0.0


def test_concrete_host_query_outside_the_box_raises(tmp_path):
    s = load_chamber_surfaces(str(_write_table(tmp_path / "table.npz")))
    with pytest.raises(PropertyDomainError):
        s.evaluate_host(0.9e6, 2.0)
    with pytest.raises(PropertyDomainError):
        s.evaluate_host(3.0e6, 3.6)


def test_constant_surface_axes_are_not_claimed_as_physical_bounds():
    s = constant_chamber_surfaces(gamma=1.24, Tc=3550.0, R_gas=346.0)
    assert float(s.domain_margin(1.0e12, 100.0)) == pytest.approx(1.0)
    assert s.evaluate_host(1.0e9, 50.0)["gamma"] == pytest.approx(1.24, rel=1e-12)


def test_property_table_propellant_identity_is_enforced(tmp_path):
    path = _write_table(tmp_path / "methane.npz", propellant="LOX/LCH4")
    with pytest.raises(ValueError, match="propellant identity mismatch"):
        load_chamber_surfaces(str(path), expected_propellant="LOX/RP-1")


def test_property_table_content_hash_detects_tampering(tmp_path):
    path = _write_table(tmp_path / "tampered.npz")
    with np.load(path, allow_pickle=False) as stored:
        data = {name: np.asarray(stored[name]) for name in stored.files}
    data["Tc"] = np.asarray(data["Tc"], dtype=float).copy()
    data["Tc"][0, 0] += 1.0
    np.savez(path, **data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_chamber_surfaces(str(path))


def test_property_table_identity_is_content_not_path(tmp_path):
    original = _write_table(tmp_path / "original.npz")
    copied = tmp_path / "renamed.npz"
    shutil.copyfile(original, copied)
    left = load_chamber_surfaces(str(original))
    right = load_chamber_surfaces(str(copied))
    assert left.content_sha256 == right.content_sha256
    assert left.source_path != right.source_path


def test_flat_table_cannot_grant_of_optimization_coverage(tmp_path):
    path = _write_table(tmp_path / "flat.npz", flat=True)
    with pytest.raises(ValueError, match="meaningful O/F dependence"):
        load_chamber_surfaces(str(path), require_of_dependence=True)


def test_mission_selection_catalog_default_constant_explicit_and_empty_refused():
    m = MissionSpec()
    assert m.cea_table_path == "catalog"
    assert m.of_is_pinned is True
    s = surfaces_for_mission(m)
    assert s.label.startswith("cea_frozen_chamber_v2:")
    assert s is surfaces_for_mission(m)          # packaged table is cached
    c = surfaces_for_mission(MissionSpec(cea_table_path="constant"))
    assert c.label.startswith("constant_screening(NASA SP-125 PDF p94")
    assert float(c.gamma(3e6, 2.27)) == pytest.approx(1.222, rel=1e-12)
    with pytest.raises(ValueError, match="cea_table_path"):
        MissionSpec(cea_table_path="")
    with pytest.raises(ValueError, match="does not exist"):
        surfaces_for_mission(MissionSpec(cea_table_path="/nonexistent/table.npz"))


def test_n2o_ethanol_has_no_table_and_constant_mode_is_explicit():
    m = MissionSpec.for_propellant("N2O/Ethanol", 5.0e3, cea_table_path="constant")
    s = surfaces_for_mission(m)
    assert s.domain_policy == CONSTANT_UNBOUNDED
    with pytest.raises(ValueError, match="N2O"):
        MissionSpec.for_propellant("N2O/Ethanol", 5.0e3)
