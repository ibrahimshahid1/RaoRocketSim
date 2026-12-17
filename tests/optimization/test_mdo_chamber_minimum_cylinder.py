"""IBR-53 M6: the MDO chamber row and the host chamber builder agree.

Root cause (IBR-53 round-2 lead probe, builds/ibr53/r2/lead_r2/
chamber_probe.json): the MDO row was barrel length >= 0 while the host
``chamber_contour`` requires barrel length >= ``minimum_cylindrical_length``
(1e-6 m placeholder).  Every minimum-mass optimum sits on the row, so every
converged design was refused post-solve with an excess volume of exactly
pi Rc^2 x 1 um.  The row is now ``Lc - MDO_MINIMUM_BARREL_LENGTH_M`` and the
re-evaluation hands the host half of that minimum explicitly.

These tests are host-only (NumPy chamber builder plus the closed-form JAX
barrel length); no engine solve.
"""

from __future__ import annotations

import math

import pytest

import lrekit.numerics.jax  # noqa: F401 -- float64
from lrekit.components.chamber.geometry import auto_shoulder_factor, chamber_contour
from lrekit.components.nozzle.throat import ThroatGeometrySpec
from lrekit.optimization.engine import (
    HOST_MINIMUM_CYLINDRICAL_LENGTH_M,
    MDO_MINIMUM_BARREL_LENGTH_M,
)
from lrekit.optimization.grid import chamber_barrel_length
from lrekit.optimization.schema import MissionSpec


def _rt_for_barrel(mission: MissionSpec, barrel_m: float) -> float:
    """Throat radius at which the MDO's closed-form barrel length is
    ``barrel_m``.  Lc(Rt) = L*/CR - c Rt exactly (the fixed upstream volume
    scales as Rt^3, L* A_t as Rt^2), so two evaluations fix the line."""

    r1, r2 = 0.02, 0.04
    l1 = float(chamber_barrel_length(r1, mission))
    l2 = float(chamber_barrel_length(r2, mission))
    slope = (l2 - l1) / (r2 - r1)
    return r1 + (barrel_m - l1) / slope


def _host_chamber(mission: MissionSpec, Rt: float, minimum: float) -> dict:
    """The host chamber build exactly as application/design.py calls it."""

    throat = ThroatGeometrySpec(
        upstream_radius_ratio=float(mission.throat_ru_factor),
        downstream_radius_ratio=float(mission.throat_rd_factor),
        convergent_half_angle_deg=float(mission.converging_half_angle_deg),
    )
    shoulder = auto_shoulder_factor(
        Rt, float(mission.contraction_ratio), throat_geometry=throat,
        fill_fraction=float(mission.shoulder_fill_fraction),
    )
    return chamber_contour(
        Rt, L_star=float(mission.l_star),
        contraction_ratio=float(mission.contraction_ratio),
        shoulder_radius_factor=shoulder,
        minimum_cylindrical_length=minimum, throat_geometry=throat,
    )


def test_constants_are_consistent():
    assert MDO_MINIMUM_BARREL_LENGTH_M == 1.0e-6
    assert 0.0 < HOST_MINIMUM_CYLINDRICAL_LENGTH_M < MDO_MINIMUM_BARREL_LENGTH_M
    assert HOST_MINIMUM_CYLINDRICAL_LENGTH_M == pytest.approx(
        0.5 * MDO_MINIMUM_BARREL_LENGTH_M, rel=0.0, abs=0.0
    )


def test_mdo_and_host_barrel_lengths_agree_at_the_active_row():
    """At the active MDO row (margin 0) the host builds the same chamber:
    the two pipelines integrate the identical polyline, so the host's
    bisected barrel equals the MDO closed form to the bisection tolerance."""

    mission = MissionSpec()
    Rt = _rt_for_barrel(mission, MDO_MINIMUM_BARREL_LENGTH_M)
    margin = float(chamber_barrel_length(Rt, mission)) - MDO_MINIMUM_BARREL_LENGTH_M
    assert abs(margin) < 1.0e-12
    chamber = _host_chamber(mission, Rt, HOST_MINIMUM_CYLINDRICAL_LENGTH_M)
    assert chamber["Lc"] == pytest.approx(MDO_MINIMUM_BARREL_LENGTH_M, abs=1.0e-10)
    assert chamber["volume_rel_error"] < 1.0e-10


def test_host_builds_within_the_slack_and_refuses_the_old_zero_barrel():
    mission = MissionSpec()
    # SLSQP may end slightly outside the row: 0.4 um inside the 0.5 um slack.
    rt_slack = _rt_for_barrel(mission, MDO_MINIMUM_BARREL_LENGTH_M - 0.4e-6)
    chamber = _host_chamber(mission, rt_slack, HOST_MINIMUM_CYLINDRICAL_LENGTH_M)
    assert chamber["Lc"] == pytest.approx(0.6e-6, abs=1.0e-10)

    # The pre-M6 optimum (zero-length barrel, the old row active) is the
    # design the host refused in every W7 run; it stays refused, so the fix
    # is the MDO row, not a laxer host.
    rt_zero = _rt_for_barrel(mission, 0.0)
    for minimum in (1.0e-6, HOST_MINIMUM_CYLINDRICAL_LENGTH_M):
        with pytest.raises(ValueError, match="infeasible chamber geometry"):
            _host_chamber(mission, rt_zero, minimum)


def test_old_refusal_excess_is_exactly_the_host_minimum_cylinder():
    """Reproduces the lead's diagnosis: at a zero-length MDO barrel the host's
    excess volume is pi Rc^2 times its 1 um minimum cylinder."""

    mission = MissionSpec()
    Rt = _rt_for_barrel(mission, 0.0)
    with pytest.raises(ValueError) as exc:
        _host_chamber(mission, Rt, 1.0e-6)
    text = str(exc.value)
    enclosed = float(text.split("enclose ")[1].split(" m^3")[0])
    target = float(text.split("L*At=")[1].split(" m^3")[0])
    Rc = Rt * math.sqrt(float(mission.contraction_ratio))
    assert enclosed - target == pytest.approx(math.pi * Rc**2 * 1.0e-6, rel=1e-6)


def test_to_design_input_hands_the_host_the_explicit_minimum():
    """The re-evaluation no longer relies on the design.py default (None ->
    1e-6 m placeholder): the DesignInput carries the M6 value explicitly."""

    from lrekit.optimization.postprocess import to_design_input
    from lrekit.optimization.schema import DesignVector

    mission = MissionSpec()
    design = DesignVector(
        Pc=3.0e6, eps=8.0, dp_f_frac=0.23, dp_o_frac=0.27, D_pintle=0.020,
        N_rpm=30_000.0, channel_width=5.0e-4, channel_height=1.5e-3,
        film_frac=0.10, t_wall=8.0e-4,
    )
    d = {key: float(value) for key, value in design.as_dict().items()}
    mapped = to_design_input(d, mission)
    assert mapped.minimum_cylindrical_length == HOST_MINIMUM_CYLINDRICAL_LENGTH_M
