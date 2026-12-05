"""Source-scoped thermal correlation choices and applicability reports.

The numeric bounds below are Bartz's preliminary-estimation guidance, not a
physical validation envelope. Original PDF identities and pages are recorded in
knowledge/reports/THERMAL_VERIFICATION_IMPLEMENTATION_2026-10-17.md.
"""

from __future__ import annotations

import math

import numpy as np

from lrekit.core.coolants import canonical_coolant_name


# Bartz 1957 Eq. [9], PDF p.2; SP-125 Eq. (4-16), PDF p.110.
# Exact international pound/inch definitions; source precision stays 3 digits.
GAS_VISCOSITY_SI_COEFFICIENT = 46.6e-10 * (0.45359237 / 0.0254) * 1.8**0.6
SP125_RP1_C1 = 0.0214  # SP-125 PDF p.119, printed p.110.
BARTZ_CONTRACTION_ANGLE_RANGE_DEG = (15.0, 45.0)
BARTZ_EXPANSION_ANGLE_RANGE_DEG = (7.5, 22.5)
BARTZ_MAX_DIAMETER_CURVATURE_RATIO = 3.0  # source says "about 3"


def resolve_sp125_c1(*, coolant: str | None = None,
                     c1: float | None = None) -> float:
    """Resolve a coolant-specific Eq. (4-23) coefficient, without guessing.

    A supplied value is an explicit user input; it does not acquire literature
    support by passing this function. Only the held RP-1 value is built in.
    """
    if c1 is not None:
        value = float(c1)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("coolant_heat_transfer_c1 must be finite and positive")
        return value
    if coolant is not None and canonical_coolant_name(coolant) == "rp1":
        return SP125_RP1_C1
    raise ValueError(
        "UNAVAILABLE: SP-125 Eq. (4-23) needs a coolant-specific C1; "
        "the held value 0.0214 is for RP-1 only. Supply "
        "coolant_heat_transfer_c1 with an appropriate source."
    )


def bartz_applicability(*, Dt: float, throat_curvature_radius: float,
                        contraction_half_angle_deg: float | None = None,
                        expansion_half_angle_deg: float | None = None,
                        includes_chamber: bool = False) -> dict:
    """Assess author-stated geometric guidance, preserving missing context.

    The source compares a nozzle with constant contraction/expansion half
    angles. A curved bell does not have one expansion angle; mapping its exit
    tangent to that quantity does not establish equivalence.
    """
    ratio = (float(Dt) / float(throat_curvature_radius)
             if throat_curvature_radius > 0.0 else float("nan"))
    supplied = {
        "diameter_over_curvature": ratio,
        "contraction_half_angle_deg": contraction_half_angle_deg,
        "expansion_half_angle_deg": expansion_half_angle_deg,
    }
    checks = [math.isfinite(ratio) and 0.0 < ratio <= BARTZ_MAX_DIAMETER_CURVATURE_RATIO]
    missing = []
    for key, bounds in (
        ("contraction_half_angle_deg", BARTZ_CONTRACTION_ANGLE_RANGE_DEG),
        ("expansion_half_angle_deg", BARTZ_EXPANSION_ANGLE_RANGE_DEG),
    ):
        value = supplied[key]
        if value is None:
            missing.append(key)
        else:
            checks.append(math.isfinite(float(value)) and bounds[0] <= float(value) <= bounds[1])
    state = "OUTSIDE_VALIDITY" if not all(checks) else "UNKNOWN" if missing else "PASS"
    return {
        "geometry_state": state,
        "state": state if state != "PASS" else "REPORT_ONLY",
        "source": "DOC_DOI_10_2514_8_12572",
        "source_pages": [2, 3],
        "basis": "AUTHOR_ESTIMATED_PRELIMINARY_GUIDANCE",
        "inputs": supplied,
        "missing_inputs": missing,
        "bounds": {
            "contraction_half_angle_deg": list(BARTZ_CONTRACTION_ANGLE_RANGE_DEG),
            "expansion_half_angle_deg": list(BARTZ_EXPANSION_ANGLE_RANGE_DEG),
            "diameter_over_curvature_max_approximate": BARTZ_MAX_DIAMETER_CURVATURE_RATIO,
        },
        "includes_chamber": bool(includes_chamber),
        "chamber_heat_flux_warning": (
            "Bartz reports chamber predictions only 40-50% of measured values "
            "for RFNA-ammonia tests; no universal multiplier is established."
            if includes_chamber else None
        ),
        "additional_unquantified_effects": [
            "strong gas radiation", "dissociation and near-wall recombination",
            "high-frequency flow instability", "insulating deposits",
            "incomplete chamber combustion",
        ],
        "authoritative_thermal_design_available": False,
        "physical_validation": "NOT_ESTABLISHED",
    }


# --------------------------------------------------------------------------- #
# Opt-in gas-side Bartz derate                                                 #
# --------------------------------------------------------------------------- #
# Back, Massier & Gier, JPL TR 32-415 (1965): heated-air nozzle, 30 deg
# convergent / 15 deg divergent, Dt = 45.8 mm, r_c/r* = 2.0.  The factors are
# 1 / (1 + mean signed error) of LREKit's own Bartz against the measured h for
# the 1500 R, p_t >= 100 psia runs (269, 275, 278), by section, computed by
# tests/experiments/validation/nasa_hotfire/t2_gas_bartz_compare.py (IBR-32,
# 2026-12-05): +37.5 % convergent, +75.1 % throat region, +56.6 % divergent.
# The sections and their area-ratio limits are those of that comparison.
BMG1965_AIR_DERATE = {
    "convergent": 0.727,
    "throat": 0.571,
    "divergent": 0.639,
}
BMG1965_THROAT_REGION_MAX_AREA_RATIO = 1.08      # z/L 0.573-0.664
BMG1965_CONVERGENT_START_AREA_RATIO = 1.23       # z/L <= 0.512
BMG1965_DIVERGENT_START_AREA_RATIO = 1.19        # z/L >= 0.693
BMG1965_MEASURED_AREA_RATIO_RANGE = {"convergent": 6.39, "divergent": 2.41}
BARTZ_DERATE_PRESETS = {"bmg1965_air": BMG1965_AIR_DERATE}
_DERATE_REGIONS = ("convergent", "throat", "divergent")
_DERATE_LIMITS = (0.05, 3.0)


def _check_derate_value(name: str, value) -> float:
    v = float(value)
    if not math.isfinite(v) or not _DERATE_LIMITS[0] <= v <= _DERATE_LIMITS[1]:
        raise ValueError(
            f"bartz_derate {name} must be finite and in "
            f"[{_DERATE_LIMITS[0]}, {_DERATE_LIMITS[1]}], got {value!r}")
    return v


def resolve_bartz_derate(spec) -> dict | None:
    """Normalise a ``bartz_derate`` setting to per-region multipliers.

    ``spec`` may be:

    * ``None``, ``"none"`` or ``1.0``: no derate (returns ``None``; Bartz is
      used exactly as before);
    * a number: a uniform multiplier on h_g, supplied by the user;
    * a mapping with ``convergent``, ``throat`` and ``divergent`` multipliers
      (missing regions default to 1.0), supplied by the user;
    * ``"bmg1965_air"``: the preset fitted to Back-Massier-Gier heated-air data.

    A multiplier below 1 lowers the predicted heat flux, so it is
    non-conservative for wall-temperature margins unless the engine's own
    data support it.  The preset comes from one subscale air-heated nozzle with
    no combustion, so it carries no rocket-chamber validation.
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in {"", "none", "off"}:
            return None
        if key not in BARTZ_DERATE_PRESETS:
            raise ValueError(
                f"unknown bartz_derate preset {spec!r}; known: "
                f"{sorted(BARTZ_DERATE_PRESETS)}, a number, or a mapping")
        factors = dict(BARTZ_DERATE_PRESETS[key])
        return {
            "model": key,
            "factors": factors,
            "basis": "FITTED_TO_SUBSCALE_AIR_DATA",
            "source": "Back, Massier & Gier, JPL TR 32-415 (1965), Table B-3",
            "fit_record": ("tests/experiments/validation/nasa_hotfire/"
                           "t2_gas_bartz_compare.py, runs 269/275/278"),
            "measured_area_ratio_range": dict(BMG1965_MEASURED_AREA_RATIO_RANGE),
        }
    if isinstance(spec, dict):
        unknown = set(spec) - set(_DERATE_REGIONS)
        if unknown:
            raise ValueError(f"bartz_derate mapping has unknown regions {sorted(unknown)}")
        factors = {r: _check_derate_value(r, spec.get(r, 1.0)) for r in _DERATE_REGIONS}
        if all(v == 1.0 for v in factors.values()):
            return None
        return {"model": "user_regions", "factors": factors,
                "basis": "USER_SUPPLIED", "source": None,
                "measured_area_ratio_range": None}
    v = _check_derate_value("value", spec)
    if v == 1.0:
        return None
    return {"model": "user_uniform", "factors": {r: v for r in _DERATE_REGIONS},
            "basis": "USER_SUPPLIED", "source": None,
            "measured_area_ratio_range": None}


def bartz_derate_factor(spec, area_ratio, supersonic) -> tuple[np.ndarray, dict | None]:
    """Per-station h_g multiplier for a ``bartz_derate`` setting.

    ``area_ratio`` is A/A* (>= 1) and ``supersonic`` marks stations downstream
    of the throat.  The throat multiplier holds for A/A* <= 1.08; it blends
    linearly in A/A* to the convergent multiplier by 1.23 and to the divergent
    multiplier by 1.19 (the section limits of the fit), then stays constant.
    Returns ``(factor, info)``; ``info`` is ``None`` and the factor is all ones
    when no derate is requested.
    """
    ar = np.maximum(np.asarray(area_ratio, dtype=float), 1.0)
    sup = np.broadcast_to(np.asarray(supersonic, dtype=bool), ar.shape)
    resolved = resolve_bartz_derate(spec)
    if resolved is None:
        return np.ones_like(ar), None
    f = resolved["factors"]
    t0 = BMG1965_THROAT_REGION_MAX_AREA_RATIO

    def blend(end, f_end):
        w = np.clip((ar - t0) / (end - t0), 0.0, 1.0)
        return f["throat"] + w * (f_end - f["throat"])

    factor = np.where(
        sup,
        blend(BMG1965_DIVERGENT_START_AREA_RATIO, f["divergent"]),
        blend(BMG1965_CONVERGENT_START_AREA_RATIO, f["convergent"]),
    )
    info = dict(resolved)
    rng = resolved.get("measured_area_ratio_range")
    if rng:
        outside = (~sup & (ar > rng["convergent"])) | (sup & (ar > rng["divergent"]))
        info["stations_outside_fitted_area_ratio_range"] = int(np.count_nonzero(outside))
    info["conservatism"] = (
        "NON_CONSERVATIVE" if np.any(factor < 1.0) else "CONSERVATIVE_OR_NEUTRAL")
    return factor, info
