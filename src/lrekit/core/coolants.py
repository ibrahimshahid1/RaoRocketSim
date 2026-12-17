"""Canonical coolant identities shared by every thermofluid path."""

from __future__ import annotations

from dataclasses import dataclass

#: RP-1 coking limit on the coolant-side (liquid) wall temperature [K].
#: Literature: NASA SP-8087 "Liquid Rocket Engine Fluid-Cooled Combustion
#: Chambers" (1972), sec. 3.1.1.5.4, PDF p. 78: "do not operate with
#: liquid-wall temperatures above 850°F (728 K) for RP-1" (quote verified in
#: docs/audits/LITERATURE_AUDIT_2026-07-24.md).  The MDO's
#: ``MissionSpec.rp1_coking_wall_temp_K`` carries the same number.
RP1_COKING_WALL_LIMIT_K = 728.0

#: Critical temperature of the Huber et al. (2009) RP-1 surrogate [K].
#: Literature: Huber, Lemmon, Ott & Bruno, Energy & Fuels 23 (2009) 3083,
#: Table 3, PDF p.4: "Tc (K) 677" (calculated from the surrogate mixture
#: model, not measured).  Reported next to the pseudo-critical temperature of
#: the packaged table by the ``coolant_wall_subcritical`` validity row.
RP1_HUBER2009_TC_K = 677.0


# --------------------------------------------------------------------------- #
# Coolant-side forced-convection correlations (liquid, turbulent)              #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CoolantCorrelation:
    """``Nu = C1 Re^0.8 Pr^pr_exponent (mu_b/mu_w)^wall_exponent``.

    Re = G D_h / mu_b, Pr = mu_b cp / k with bulk properties; mu_w is the
    viscosity at the coolant-side wall temperature.  ``h_c = Nu k / D_h``.
    """

    correlation_id: str
    C1: float
    re_exponent: float
    pr_exponent: float
    wall_exponent: float
    citation: str
    quote: str


#: Generic Sieder-Tate turbulent-liquid form.  Literature: Sieder & Tate,
#: "Heat Transfer and Pressure Drop of Liquids in Tubes", Ind. Eng. Chem. 28
#: (1936) 1429 (the repository's long-standing coefficient set; the primary
#: paper is not in the local corpus, so the coefficient set is carried as the
#: repository citation).
SIEDER_TATE_GENERIC = CoolantCorrelation(
    correlation_id="sieder_tate_generic",
    C1=0.027, re_exponent=0.8, pr_exponent=1.0 / 3.0, wall_exponent=0.14,
    citation="Sieder & Tate, Ind. Eng. Chem. 28 (1936) 1429",
    quote="Nu = 0.027 Re^0.8 Pr^(1/3) (mu_b/mu_w)^0.14",
)

#: NASA SP-125 eq. 4-23 with the RP-1 constant.  Literature: Huzel & Huang,
#: "Design of Liquid Propellant Rocket Engines", NASA SP-125 (1967/1971),
#: PDF p.115 (printed p.106) eq. 4-23 "Nu = C1 Re^0.8 Pr^0.4 (mu/mu_w)^0.14,
#: C1 = a constant (different values for various coolants)", and PDF p.119
#: (printed p.110), sample calculation 4-4: "experimental data for RP-1
#: (C1 = 0.0214): Nu = 0.0214 Re^0.8 Pr^0.4 (mu/mu_w)^0.14", with mu_w the
#: "coolant viscosity at coolant sidewall temperature" (PDF p.115).  Both
#: pages verified on the rendered page images (IBR-54).
SP125_EQ4_23_RP1 = CoolantCorrelation(
    correlation_id="sp125_eq4_23_rp1",
    C1=0.0214, re_exponent=0.8, pr_exponent=0.4, wall_exponent=0.14,
    citation=("NASA SP-125 (Huzel & Huang) eq. 4-23, PDF p.115; RP-1 "
              "constant C1 = 0.0214, sample calculation 4-4, PDF p.119"),
    quote=("experimental data for RP-1 (C1 = 0.0214): "
           "Nu = 0.0214 Re^0.8 Pr^0.4 (mu/mu_w)^0.14"),
)

#: Lower Reynolds bound of the turbulent Sieder-Tate range [-], used only by
#: the report-only ``coolant_reynolds_min_vs_sieder_tate_range`` diagnostic
#: and the traditional screen's warning.  Literature (verified_on_page =
#: false): the turbulent Sieder-Tate relation is commonly quoted for
#: Re >= 10,000 (e.g. Incropera & DeWitt, eq. 8.61 conditions); no held PDF
#: page was checked for this number.  Never gates.
SIEDER_TATE_RE_MIN = 1.0e4
SIEDER_TATE_RE_MIN_SOURCE = {
    "citation": "Sieder & Tate 1936; Incropera & DeWitt eq. 8.61 conditions",
    "verified_on_page": False,
}

COOLANT_CORRELATIONS: dict[str, CoolantCorrelation] = {
    c.correlation_id: c for c in (SIEDER_TATE_GENERIC, SP125_EQ4_23_RP1)
}

#: Coolant-specific default correlation.  Only coolants with a sourced,
#: coolant-specific constant are listed; every other coolant uses the generic
#: Sieder-Tate form.
_DEFAULT_CORRELATION_BY_COOLANT = {"rp1": SP125_EQ4_23_RP1.correlation_id}


def default_coolant_correlation(coolant: str | None) -> str:
    """Default coolant-side correlation id for a coolant (any alias)."""

    return _DEFAULT_CORRELATION_BY_COOLANT.get(
        canonical_coolant_name(coolant), SIEDER_TATE_GENERIC.correlation_id)


def coolant_correlation(correlation_id: str) -> CoolantCorrelation:
    """Look up a registered correlation (``KeyError`` names the known ids)."""

    try:
        return COOLANT_CORRELATIONS[str(correlation_id)]
    except KeyError:
        raise KeyError(
            f"unknown coolant correlation {correlation_id!r}; known: "
            f"{sorted(COOLANT_CORRELATIONS)}") from None


_COOLANT_ALIASES = {
    "rp1": "rp1",
    "rp-1": "rp1",
    "kerosene": "rp1",
    "methane": "methane",
    "ch4": "methane",
    "lch4": "methane",
    "lh2": "hydrogen",
    "hydrogen": "hydrogen",
    "h2": "hydrogen",
    "ethanol": "ethanol",
    "water": "water",
    "nitrogen": "nitrogen",
    "n2": "nitrogen",
    "gn2": "nitrogen",
}


def canonical_coolant_name(coolant: str | None) -> str:
    """Return the canonical key used by properties and real-fluid backends."""
    name = str(coolant or "rp1").strip().lower()
    return _COOLANT_ALIASES.get(name, name)
