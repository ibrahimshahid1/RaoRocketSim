"""
lrekit.thermochemistry.gas_transport -- chamber-gas transport properties for
the traditional (host) pipeline.

One resolver, :func:`chamber_gas_transport`, returns the chamber-stagnation
``(cp, Pr, mu)`` triple used by the Bartz correlation and the injector face
screen, with its provenance, in this precedence:

1. explicit keyword arguments (a caller holding measured or CEA values);
2. the propellant's own frozen chamber fields ``cp_frozen``, ``Pr_frozen``,
   ``mu_chamber`` (set from the packaged v2 CEA table or a live CEA solve,
   with ``transport_source`` naming where they came from);
3. labelled estimates, flagged ``is_estimate=True``:

   * ``cp = gamma R / (gamma - 1)`` -- the calorically perfect identity
     (derived; with gamma the frozen chamber gamma this reproduces the frozen
     cp exactly);
   * ``Pr = 4 gamma / (9 gamma - 5)`` -- NASA SP-125 eq. (4-15), PDF p. 110:
     "If Pr and mu data are not available for particular combustion gas
     mixtures, the following equations can be used for approximate results";
   * ``mu = 46.6e-10 M^0.5 T^0.6`` [lbm/(in s), T in deg R] -- NASA SP-125
     eq. (4-16), same page; converted exactly with 1 lbm/(in s) =
     0.45359237/0.0254 Pa s and T_R = 1.8 T_K.

The estimate path exists for user-defined gases with no table; every value it
returns says so.  Nothing here supplies a number without a source.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K

#: Exact unit conversion: 1 lbm/(in s) in Pa s (lbm = 0.45359237 kg exactly,
#: in = 0.0254 m exactly).
LBM_PER_IN_S_TO_PA_S = 0.45359237 / 0.0254
#: Exact: degrees Rankine per kelvin.
RANKINE_PER_KELVIN = 1.8
#: NASA SP-125 eq. (4-16) coefficient, lbm/(in s) per (M^0.5 T_R^0.6).
SP125_VISCOSITY_COEFFICIENT = 46.6e-10

SOURCE_EXPLICIT = "explicit_argument"
SOURCE_ESTIMATE = (
    "estimate: cp = gamma*R/(gamma-1) (derived, calorically perfect); "
    "Pr = 4*gamma/(9*gamma-5) NASA SP-125 eq. 4-15 PDF p110; "
    "mu = 46.6e-10*M^0.5*T_R^0.6 lbm/(in s) NASA SP-125 eq. 4-16 PDF p110"
)


@dataclass(frozen=True)
class GasTransport:
    """Chamber-stagnation transport properties, SI, with provenance."""

    cp: float        # J/(kg K)
    Pr: float        # 1
    mu: float        # Pa s
    source: str
    is_estimate: bool

    def __post_init__(self) -> None:
        for name in ("cp", "Pr", "mu"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"GasTransport.{name} must be finite and positive")

    def as_tuple(self) -> tuple[float, float, float]:
        return float(self.cp), float(self.Pr), float(self.mu)

    @property
    def conductivity(self) -> float:
        """k = mu cp / Pr, W/(m K) (definition of Pr)."""

        return float(self.mu) * float(self.cp) / float(self.Pr)


def sp125_prandtl_estimate(gamma: float) -> float:
    """NASA SP-125 eq. (4-15), PDF p. 110: Pr = 4 gamma / (9 gamma - 5)."""

    g = float(gamma)
    return 4.0 * g / (9.0 * g - 5.0)


def sp125_viscosity_estimate(T_kelvin: float, MW_kg_per_kmol: float) -> float:
    """NASA SP-125 eq. (4-16), PDF p. 110, in Pa s.

    ``mu = 46.6e-10 M^0.5 T^0.6`` with mu in lbm/(in s), M the molecular
    weight and T in deg R; converted exactly to SI.
    """

    T = float(T_kelvin)
    M = float(MW_kg_per_kmol)
    if not (math.isfinite(T) and math.isfinite(M)) or T <= 0.0 or M <= 0.0:
        raise ValueError("viscosity estimate needs positive finite T and M")
    return (SP125_VISCOSITY_COEFFICIENT * math.sqrt(M)
            * (RANKINE_PER_KELVIN * T) ** 0.6 * LBM_PER_IN_S_TO_PA_S)


def estimate_chamber_transport(*, gamma: float, MW_kg_per_kmol: float,
                               Tc: float) -> GasTransport:
    """The labelled estimate path (precedence level 3)."""

    g = float(gamma)
    if not math.isfinite(g) or g <= 1.0:
        raise ValueError("gamma must exceed 1 for the transport estimate")
    R = R_UNIVERSAL_J_KMOL_K / float(MW_kg_per_kmol)
    return GasTransport(
        cp=g * R / (g - 1.0),
        Pr=sp125_prandtl_estimate(g),
        mu=sp125_viscosity_estimate(Tc, MW_kg_per_kmol),
        source=SOURCE_ESTIMATE,
        is_estimate=True,
    )


def _positive_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def chamber_gas_transport(prop: Any, *, cp: float | None = None,
                          Pr: float | None = None,
                          mu: float | None = None) -> GasTransport:
    """Resolve chamber ``(cp, Pr, mu)`` for ``prop`` (see module docstring).

    ``prop`` needs ``gamma`` and either ``Mw`` [kg/mol] or ``R_gas``
    [J/(kg K)], plus ``Tc``; optional ``cp_frozen``, ``Pr_frozen``,
    ``mu_chamber`` and ``transport_source`` take precedence over the
    estimates.  Each property is resolved independently; ``source`` lists the
    origin of all three and ``is_estimate`` is true if any one is estimated.
    """

    values: dict[str, float] = {}
    origins: dict[str, str] = {}
    for name, explicit in (("cp", cp), ("Pr", Pr), ("mu", mu)):
        if explicit is not None:
            number = _positive_or_none(explicit)
            if number is None:
                raise ValueError(f"explicit {name} must be finite and positive")
            values[name] = number
            origins[name] = SOURCE_EXPLICIT
    prop_fields = {"cp": "cp_frozen", "Pr": "Pr_frozen", "mu": "mu_chamber"}
    prop_source = str(getattr(prop, "transport_source", "") or "propellant record")
    for name, attr in prop_fields.items():
        if name in values:
            continue
        number = _positive_or_none(getattr(prop, attr, None))
        if number is not None:
            values[name] = number
            origins[name] = prop_source
    if len(values) < 3:
        gamma = float(prop.gamma)
        mw_kg_mol = getattr(prop, "Mw", None)
        if mw_kg_mol:
            MW = float(mw_kg_mol) * 1000.0
        else:
            R_gas = float(getattr(prop, "R_gas", 0.0) or 0.0)
            if R_gas <= 0.0:
                raise ValueError("propellant needs Mw or R_gas for the transport estimate")
            MW = R_UNIVERSAL_J_KMOL_K / R_gas
        estimate = estimate_chamber_transport(gamma=gamma, MW_kg_per_kmol=MW,
                                              Tc=float(prop.Tc))
        for name in ("cp", "Pr", "mu"):
            if name not in values:
                values[name] = float(getattr(estimate, name))
                origins[name] = "estimate"
    estimated = any(origin == "estimate" for origin in origins.values())
    distinct = sorted(set(origins.values()))
    if distinct == ["estimate"]:
        source = SOURCE_ESTIMATE
    elif len(distinct) == 1:
        source = distinct[0]
    else:
        parts = []
        for name in ("cp", "Pr", "mu"):
            origin = origins[name]
            parts.append(f"{name}: {SOURCE_ESTIMATE if origin == 'estimate' else origin}")
        source = "; ".join(parts)
    return GasTransport(cp=values["cp"], Pr=values["Pr"], mu=values["mu"],
                        source=source, is_estimate=estimated)


__all__ = [
    "GasTransport", "LBM_PER_IN_S_TO_PA_S", "RANKINE_PER_KELVIN",
    "SOURCE_ESTIMATE", "SOURCE_EXPLICIT", "SP125_VISCOSITY_COEFFICIENT",
    "chamber_gas_transport", "estimate_chamber_transport",
    "sp125_prandtl_estimate", "sp125_viscosity_estimate",
]
