"""
cea.py - Optional RocketCEA/NASA CEA thermochemistry integration.

RocketCEA is intentionally optional.  The default chamber state of every
catalog propellant pair is the packaged NASA CEA 3.3.4 v2 table
(frozen-at-chamber baseline, ``lrekit/data/cea_tables``), evaluated at the
requested (Pc, O/F).  A live RocketCEA solve uses the ``RP1_NASA`` card for
RP-1 and the frozen chamber gamma ``cp_fr/(cp_fr - Ru/MW)``; when it fails the
packaged table is used with a typed source and a warning, and with no table
the failure is raised. In preliminary constant-gamma mode, pairs without a
table and requests outside its domain use explicitly labelled constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from lrekit.core.constants import R_UNIVERSAL_J_KMOL_K, R_UNIVERSAL_J_MOL_K
from lrekit.core.gas_dynamics import characteristic_velocity
from lrekit.thermochemistry.propellants import Propellant, get_propellant

SOURCE_PACKAGED_TABLE = "packaged_cea_table_v2"
SOURCE_PACKAGED_AFTER_LIVE_FAILURE = "packaged_cea_table_v2_after_live_cea_failure"
SOURCE_BUILT_IN_NO_TABLE = "built_in_constant_gamma_no_table"
SOURCE_BUILT_IN_OUTSIDE_TABLE = "built_in_constant_gamma_outside_table_domain"
#: RocketCEA fuel cards: RP-1 uses the ``RP1_NASA`` card (rocketcea
#: input_cards.py: "fuel RP-1 C 1 H 1.95, h,cal=-5907.672, t(k)=298.15"),
#: i.e. the CEA thermo.inp RP-1 species (CH1.95, Hf -24717.7 J/mol, Mehta et
#: al. AIAA 95-2962) that generated the packaged tables.  RocketCEA's default
#: "RP-1" card (C1H1.9423, h -5430 cal) is 8.3 K hotter at 21.76 bar, O/F 2.27.
#: Checked (IBR-54, rocketcea 1.2.3): live RP1_NASA at (2.176 MPa, 2.27) gives
#: Tc 3421.49 K and frozen gamma 1.22197 vs the table's 3421.49 K / 1.22215.
ROCKETCEA_FUEL_CARDS = {"rp1": "RP1_NASA"}
_TRANSPORT_KEYS = ("cp_frozen", "mu_chamber", "Pr_frozen", "k_frozen")
#: ``Propellant.transport_source`` prefix recording a failed live-CEA
#: transport call (the transport fields then stay unset).
LIVE_TRANSPORT_UNAVAILABLE_PREFIX = "unavailable:"


THERMO_CONSTANT_GAMMA = "constant_gamma"
THERMO_CEA_FROZEN = "cea_frozen"
THERMO_CEA_EQUILIBRIUM = "cea_equilibrium"
THERMO_PINNED_CHAMBER = "pinned_chamber_state"
CEA_THERMO_MODES = {THERMO_CEA_FROZEN, THERMO_CEA_EQUILIBRIUM}
THERMO_MODES = {
    THERMO_CONSTANT_GAMMA,
    THERMO_PINNED_CHAMBER,
    *CEA_THERMO_MODES,
}


@dataclass(frozen=True)
class PinnedChamberState:
    """One immutable calorically-perfect chamber state used for parity.

    This is the host-side counterpart of the chamber-property values retained
    in ``raosim.mdo.state.EngineState``.  It lets ``design_nozzle_v2`` consume
    exactly the state solved by the MDO instead of silently resampling live CEA
    (or falling back to a different built-in propellant record).
    """

    gamma: float
    Tc: float
    R_gas: float
    c_star_ideal: float
    source: str
    surface_fingerprint: str | None = None
    #: Frozen chamber transport at the solved point (from the same surfaces).
    cp_frozen: float | None = None
    mu_chamber: float | None = None
    Pr_frozen: float | None = None
    k_frozen: float | None = None
    transport_source: str | None = None
    #: Content SHA-256 of the chamber table the MDO solved with.
    table_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in ("gamma", "Tc", "R_gas", "c_star_ideal"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"PinnedChamberState.{name} must be finite and positive")
        for name in _TRANSPORT_KEYS:
            value = getattr(self, name)
            if value is not None and (not math.isfinite(float(value)) or float(value) <= 0.0):
                raise ValueError(f"PinnedChamberState.{name} must be finite and positive")
        if float(self.gamma) <= 1.0:
            raise ValueError("PinnedChamberState.gamma must be greater than one")
        if not str(self.source).strip():
            raise ValueError("PinnedChamberState.source must identify its provenance")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PinnedChamberState":
        return cls(
            gamma=float(value["gamma"]),
            Tc=float(value["Tc"]),
            R_gas=float(value["R_gas"]),
            c_star_ideal=float(value["c_star_ideal"]),
            source=str(value["source"]),
            surface_fingerprint=(
                str(value["surface_fingerprint"])
                if value.get("surface_fingerprint") is not None
                else None
            ),
            **{
                name: (float(value[name]) if value.get(name) is not None else None)
                for name in _TRANSPORT_KEYS
            },
            transport_source=(str(value["transport_source"])
                              if value.get("transport_source") is not None else None),
            table_sha256=(str(value["table_sha256"])
                          if value.get("table_sha256") is not None else None),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "gamma": float(self.gamma),
            "Tc": float(self.Tc),
            "R_gas": float(self.R_gas),
            "c_star_ideal": float(self.c_star_ideal),
            "source": str(self.source),
            "surface_fingerprint": self.surface_fingerprint,
            **{name: (float(getattr(self, name)) if getattr(self, name) is not None
                      else None) for name in _TRANSPORT_KEYS},
            "transport_source": self.transport_source,
            "table_sha256": self.table_sha256,
        }


@dataclass
class ThermochemistryResult:
    """Resolved combustion-product properties and provenance."""

    propellant: Propellant
    mode: str
    source: str
    cea_available: bool
    chamber_state: dict[str, Any] = field(default_factory=dict)
    exit_state: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def rocketcea_fuel_card(fuel: str) -> str:
    """RocketCEA card for ``fuel`` (RP-1 -> ``RP1_NASA``; others unchanged)."""

    key = "".join(ch for ch in str(fuel).lower() if ch.isalnum())
    return ROCKETCEA_FUEL_CARDS.get(key, str(fuel))


def packaged_table_propellant(
    propellant_name: str,
    *,
    Pc: float,
    mixture_ratio: float | None,
    source: str = SOURCE_PACKAGED_TABLE,
) -> Propellant | None:
    """Chamber state from the packaged v2 CEA table at (Pc, O/F).

    Returns ``None`` only when the catalog has no table for the pair (blocked
    or unknown pair).  A query outside the table box raises
    :class:`~lrekit.optimization.spline_table.PropertyDomainError`; an
    integrity failure of an installed table raises ``ValueError``.
    """

    from lrekit.optimization.properties import (
        CatalogTableUnavailable,
        _catalog_surfaces_cached,
    )

    try:
        surfaces = _catalog_surfaces_cached(str(propellant_name))
    except CatalogTableUnavailable:
        return None
    base = get_propellant(propellant_name)
    of = float(mixture_ratio) if mixture_ratio is not None else float(base.OF)
    state = surfaces.evaluate_host(float(Pc), of,
                                   context=f"{surfaces.propellant} packaged chamber table")
    label = f"{source}:{surfaces.content_sha256[:12]}"
    prop = Propellant(
        name=str(base.name),
        gamma=state["gamma"],
        Mw=state["MW"] / 1000.0,
        Tc=state["Tc"],
        eta_cstar=base.eta_cstar,
        eta_CF=base.eta_CF,
        OF=of,
        source=(f"{label} (NASA CEA 3.3.4 frozen-at-chamber table, Pc={float(Pc):.6g} Pa, "
                f"O/F={of:.6g}); efficiencies: {base.source}"),
        cp_frozen=state["cp_fr"],
        mu_chamber=state["mu"],
        Pr_frozen=state["Pr_fr"],
        k_frozen=state["k_fr"],
        transport_source=label,
        table_sha256=surfaces.content_sha256,
    )
    # Exact table R (Ru/MW) and CPG c*, not a re-derivation from rounded Mw.
    prop.R_gas = state["R_gas"]
    prop.c_star = state["c_star_ideal"]
    return prop


def _chamber_state_dict(prop: Propellant) -> dict[str, Any]:
    return {
        "gamma": prop.gamma,
        "Mw": prop.Mw,
        "Tc": prop.Tc,
        "c_star": prop.c_star,
        "eta_cstar": prop.eta_cstar,
        "eta_CF": prop.eta_CF,
        "eta_Isp": prop.eta_Isp,
        "cp_frozen": prop.cp_frozen,
        "mu_chamber": prop.mu_chamber,
        "Pr_frozen": prop.Pr_frozen,
        "k_frozen": prop.k_frozen,
        "transport_source": prop.transport_source,
        "table_sha256": prop.table_sha256,
    }


def rocketcea_available() -> bool:
    try:
        import rocketcea  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def cea_propellant(
    *,
    oxidizer: str,
    fuel: str,
    Pc: float,
    mixture_ratio: float,
    eta_Isp: float = 0.95,
    eta_cstar: float | None = None,
    eta_CF: float | None = None,
    thermo_mode: str = THERMO_CEA_FROZEN,
    epsilon: float | None = None,
) -> Propellant:
    """
    Build a Propellant from RocketCEA chamber properties.

    Parameters use SI units except RocketCEA's mixture ratio convention.
    """
    try:
        from rocketcea.cea_obj_w_units import CEA_Obj  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "RocketCEA is not installed; install rocketcea or run without --cea."
        ) from exc

    if thermo_mode not in CEA_THERMO_MODES:
        raise ValueError("thermo_mode must be 'cea_frozen' or 'cea_equilibrium'")
    if thermo_mode == THERMO_CEA_EQUILIBRIUM:
        raise NotImplementedError(
            "cea_equilibrium is not implemented by the current constant-gamma "
            "nozzle model.  RocketCEA equilibrium exit properties cannot be "
            "represented by a single chamber gamma; use cea_frozen or add a "
            "variable-composition expansion model."
        )

    fuel_card = rocketcea_fuel_card(fuel)
    cea = CEA_Obj(
        oxName=oxidizer,
        fuelName=fuel_card,
        pressure_units="Pa",
        temperature_units="K",
        cstar_units="m/s",
        specific_heat_units="J/kg-K",
    )
    mw_gamma = cea.get_Chamber_MolWt_gamma(Pc=Pc, MR=mixture_ratio)
    if isinstance(mw_gamma, tuple) and len(mw_gamma) >= 2:
        mw = float(mw_gamma[0])
    else:
        raise RuntimeError("RocketCEA did not return chamber molecular weight/gamma.")
    # get_Chamber_MolWt_gamma's gamma is the EQUILIBRIUM gamma_s; the
    # frozen-chamber baseline needs gamma_fr = cp_fr / (cp_fr - Ru/MW).
    cp_fr = float(cea.get_Chamber_Cp(Pc=Pc, MR=mixture_ratio, frozen=1))
    R_gas = R_UNIVERSAL_J_KMOL_K / mw
    if not (math.isfinite(cp_fr) and cp_fr > R_gas):
        raise RuntimeError(f"RocketCEA returned an unusable frozen cp {cp_fr!r}")
    gamma = cp_fr / (cp_fr - R_gas)

    Tc = float(cea.get_Tcomb(Pc=Pc, MR=mixture_ratio))
    prop = Propellant(
        name=f"CEA {oxidizer}/{fuel} ({thermo_mode})",
        gamma=gamma,
        Mw=mw / 1000.0,
        Tc=Tc,
        eta_Isp=eta_Isp,
        OF=mixture_ratio,
        source=(f"rocketcea live solve (fuel card {fuel_card}); frozen chamber "
                "gamma = cp_fr/(cp_fr - Ru/MW)"),
    )
    transport_error: str | None = None
    try:
        transport = cea.get_Chamber_Transport(Pc=Pc, MR=mixture_ratio, frozen=1)
        cp_t, mu_t, k_t, pr_t = (float(v) for v in transport[:4])
    except Exception as exc:  # noqa: BLE001 -- transport is optional; recorded below
        transport = None
        transport_error = f"{type(exc).__name__}: {exc}"
    if transport is not None and not all(math.isfinite(v) and v > 0.0
                                         for v in (cp_t, mu_t, k_t, pr_t)):
        transport_error = (
            "non-finite or non-positive values (cp, visc, cond, Pr) = "
            f"{(cp_t, mu_t, k_t, pr_t)!r}"
        )
        transport = None
    if transport is None:
        # Recorded, not hidden: the chamber-state report and the resolver
        # warnings carry the failure, and the transport fields stay unset so
        # every consumer falls back to the *labelled* SP-125 estimate
        # (thermochemistry.gas_transport) rather than to unlabelled numbers.
        prop.transport_source = (
            f"{LIVE_TRANSPORT_UNAVAILABLE_PREFIX} rocketcea live frozen "
            f"transport failed (fuel card {fuel_card}): {transport_error}; "
            "downstream consumers use the labelled SP-125 transport estimate"
        )
    else:
        # rocketcea get_Chamber_Transport: cp, visc [millipoise], cond, Pr.
        # Units differ between rocketcea versions for cond; keep cp, mu, Pr,
        # and derive k = mu cp / Pr (definition) from the frozen cp.
        prop.cp_frozen = cp_fr
        prop.mu_chamber = mu_t * 1.0e-4
        prop.Pr_frozen = pr_t
        prop.k_frozen = prop.mu_chamber * cp_fr / pr_t
        prop.transport_source = f"rocketcea live frozen transport (fuel card {fuel_card})"
    # The CPG c* of the frozen gas is the baseline the efficiencies multiply
    # (Propellant.__post_init__ computes it from gamma, R, Tc).
    return _with_efficiency_overrides(
        prop,
        eta_cstar=eta_cstar,
        eta_CF=eta_CF,
    )


def _with_efficiency_overrides(
    propellant: Propellant,
    *,
    eta_cstar: float | None,
    eta_CF: float | None,
) -> Propellant:
    """Clone ``propellant`` with optional delivered-efficiency overrides.

    With neither override, return the provider's existing propellant unchanged:
    built-in constant-gamma entries retain their database split, while a CEA
    propellant retains the historical ``eta_Isp``-only convention.  A partial
    override inherits the other component from that resolved baseline.  This
    makes the explicit pair suitable for MDO/traditional parity without
    changing legacy callers.
    """
    if eta_cstar is None and eta_CF is None:
        return propellant

    clone = Propellant(
        name=propellant.name,
        gamma=propellant.gamma,
        Mw=propellant.Mw,
        Tc=propellant.Tc,
        eta_cstar=(
            float(propellant.eta_cstar)
            if eta_cstar is None else float(eta_cstar)
        ),
        eta_CF=(
            float(propellant.eta_CF)
            if eta_CF is None else float(eta_CF)
        ),
        OF=propellant.OF,
        source=propellant.source,
        cp_frozen=propellant.cp_frozen,
        mu_chamber=propellant.mu_chamber,
        Pr_frozen=propellant.Pr_frozen,
        k_frozen=propellant.k_frozen,
        transport_source=propellant.transport_source,
        table_sha256=propellant.table_sha256,
    )
    clone.R_gas = float(propellant.R_gas)
    # RocketCEA supplies c* directly; rebuilding a Propellant from its chamber
    # snapshot would otherwise replace that value with the constant-gamma
    # reconstruction.  Preserving it is harmless and exact for table entries.
    clone.c_star = float(propellant.c_star)
    return clone


def resolve_thermochemistry(
    *,
    thermo_mode: str,
    propellant_name: str | None,
    Pc: float,
    mixture_ratio: float | None = None,
    oxidizer: str | None = None,
    fuel: str | None = None,
    eta_Isp: float = 0.95,
    eta_cstar: float | None = None,
    eta_CF: float | None = None,
    epsilon: float | None = None,
    require_cea: bool = False,
    pinned_chamber_state: PinnedChamberState | Mapping[str, Any] | None = None,
) -> ThermochemistryResult:
    """Resolve thermochemistry for preliminary or validated design workflows."""
    if thermo_mode not in THERMO_MODES:
        raise ValueError(
            "thermo_mode must be one of: " + ", ".join(sorted(THERMO_MODES))
        )
    if not math.isfinite(float(Pc)) or Pc <= 0:
        raise ValueError("Pc must be finite and positive")
    if mixture_ratio is not None and (not math.isfinite(float(mixture_ratio)) or mixture_ratio <= 0):
        raise ValueError("mixture_ratio must be finite and positive")
    if pinned_chamber_state is not None and thermo_mode != THERMO_PINNED_CHAMBER:
        raise ValueError(
            "pinned_chamber_state requires thermo_mode='pinned_chamber_state'"
        )

    # Do not accept two public mode names that execute the same calculation.
    # The nozzle/performance stack presently carries one calorically-perfect
    # chamber gamma through the entire expansion, so an equilibrium-shifting
    # CEA expansion would be falsely labelled if allowed here.
    if thermo_mode == THERMO_CEA_EQUILIBRIUM:
        raise NotImplementedError(
            "cea_equilibrium is unsupported until the nozzle solver consumes "
            "station-dependent equilibrium composition/properties.  Select "
            "cea_frozen for the supported chamber-snapshot approximation."
        )

    warnings: list[str] = []
    if thermo_mode == THERMO_PINNED_CHAMBER:
        if require_cea:
            raise RuntimeError(
                "validated mode requires an independent CEA thermochemistry "
                "evaluation; a pinned MDO chamber state is parity evidence only"
            )
        if pinned_chamber_state is None:
            raise ValueError(
                "thermo_mode='pinned_chamber_state' requires "
                "pinned_chamber_state"
            )
        pinned = (
            pinned_chamber_state
            if isinstance(pinned_chamber_state, PinnedChamberState)
            else PinnedChamberState.from_mapping(pinned_chamber_state)
        )
        if not propellant_name:
            raise ValueError(
                "propellant_name is required with a pinned chamber state"
            )
        reconstructed_cstar = characteristic_velocity(
            float(pinned.gamma),
            float(pinned.R_gas),
            float(pinned.Tc),
        )
        if not math.isclose(
            reconstructed_cstar,
            float(pinned.c_star_ideal),
            rel_tol=1.0e-10,
            abs_tol=1.0e-9,
        ):
            raise ValueError(
                "pinned chamber c_star_ideal is inconsistent with its "
                "gamma/R_gas/Tc calorically-perfect convention"
            )
        prop = Propellant(
            name=str(propellant_name),
            gamma=float(pinned.gamma),
            Mw=R_UNIVERSAL_J_MOL_K / float(pinned.R_gas),
            Tc=float(pinned.Tc),
            eta_Isp=float(eta_Isp),
            eta_cstar=eta_cstar,
            eta_CF=eta_CF,
            OF=float(mixture_ratio) if mixture_ratio is not None else 0.0,
            source=str(pinned.source),
        )
        # Preserve the exact state values (R via Mw would round-trip through
        # a division; c* is the MDO's own CPG value).
        prop.R_gas = float(pinned.R_gas)
        prop.c_star = float(pinned.c_star_ideal)
        prop.cp_frozen = pinned.cp_frozen
        prop.mu_chamber = pinned.mu_chamber
        prop.Pr_frozen = pinned.Pr_frozen
        prop.k_frozen = pinned.k_frozen
        prop.transport_source = pinned.transport_source
        prop.table_sha256 = pinned.table_sha256
        warnings.append(
            "Using the chamber-property snapshot pinned in the solved MDO "
            "EngineState for common-input parity. This is not an independent "
            "RocketCEA re-evaluation and remains preliminary thermochemistry."
        )
        return ThermochemistryResult(
            propellant=prop,
            mode=thermo_mode,
            source=str(pinned.source),
            cea_available=rocketcea_available(),
            chamber_state={
                **pinned.as_dict(),
                "Mw": prop.Mw,
                "eta_cstar": prop.eta_cstar,
                "eta_CF": prop.eta_CF,
                "eta_Isp": prop.eta_Isp,
                "mixture_ratio": mixture_ratio,
            },
            warnings=warnings,
        )

    if thermo_mode == THERMO_CONSTANT_GAMMA:
        if require_cea:
            raise RuntimeError("validated mode requires CEA thermochemistry")
        if not propellant_name:
            raise ValueError("propellant_name is required for constant-gamma mode")
        from lrekit.optimization.spline_table import PropertyDomainError

        outside: str | None = None
        try:
            tabled = packaged_table_propellant(propellant_name, Pc=Pc,
                                               mixture_ratio=mixture_ratio)
        except PropertyDomainError as exc:
            tabled = None
            outside = str(exc)
        if tabled is not None:
            prop = _with_efficiency_overrides(tabled, eta_cstar=eta_cstar, eta_CF=eta_CF)
            warnings.append(
                "Chamber state from the packaged NASA CEA v2 table at the "
                "requested (Pc, O/F), frozen-at-chamber baseline; the nozzle "
                "carries that one calorically perfect gamma (preliminary)."
            )
            return ThermochemistryResult(
                propellant=prop,
                mode=thermo_mode,
                source=SOURCE_PACKAGED_TABLE,
                cea_available=rocketcea_available(),
                chamber_state={**_chamber_state_dict(prop),
                               "mixture_ratio": prop.OF},
                warnings=warnings,
            )
        prop = _with_efficiency_overrides(
            get_propellant(propellant_name),
            eta_cstar=eta_cstar,
            eta_CF=eta_CF,
        )
        if outside is not None:
            warnings.append(
                f"Requested point lies outside the packaged CEA chamber table "
                f"({outside}); using the built-in labelled constant-gamma "
                f"properties ({prop.source}) instead -- these are quoted at a "
                "different chamber pressure/O-F; use thermo mode 'cea_frozen' (live "
                "RocketCEA) for this point.  Results are preliminary only."
            )
        else:
            warnings.append(
                f"No packaged CEA chamber table exists for {propellant_name}; "
                "using its built-in labelled constant-gamma properties "
                f"({prop.source}); results are preliminary only."
            )
        return ThermochemistryResult(
            propellant=prop,
            mode=thermo_mode,
            source=(SOURCE_BUILT_IN_OUTSIDE_TABLE if outside is not None
                    else SOURCE_BUILT_IN_NO_TABLE),
            cea_available=rocketcea_available(),
            chamber_state=_chamber_state_dict(prop),
            warnings=warnings,
        )

    ox = oxidizer
    fu = fuel
    if (ox is None or fu is None) and propellant_name and "/" in propellant_name:
        ox, fu = propellant_name.split("/", 1)
    if not ox or not fu or mixture_ratio is None:
        raise ValueError(
            "CEA thermochemistry requires oxidizer, fuel, and mixture_ratio/O-F."
        )

    try:
        prop = cea_propellant(
            oxidizer=ox,
            fuel=fu,
            Pc=Pc,
            mixture_ratio=mixture_ratio,
            eta_Isp=eta_Isp,
            eta_cstar=eta_cstar,
            eta_CF=eta_CF,
            thermo_mode=thermo_mode,
            epsilon=epsilon,
        )
    except Exception as exc:
        if require_cea:
            raise RuntimeError(f"CEA thermochemistry required but unavailable/failed: {exc}") from exc
        if not propellant_name:
            raise RuntimeError(
                "CEA failed and no packaged chamber table can be selected "
                "without a propellant name."
            ) from exc
        from lrekit.optimization.spline_table import PropertyDomainError

        try:
            tabled = packaged_table_propellant(
                propellant_name, Pc=Pc, mixture_ratio=mixture_ratio,
                source=SOURCE_PACKAGED_AFTER_LIVE_FAILURE,
            )
        except PropertyDomainError as domain_exc:
            raise RuntimeError(
                f"live CEA thermochemistry failed ({exc}) and the requested "
                f"point is outside the packaged CEA chamber table: {domain_exc}"
            ) from exc
        if tabled is None:
            raise RuntimeError(
                f"live CEA thermochemistry failed ({exc}) and no packaged CEA "
                f"chamber table exists for {propellant_name}; select "
                "constant-gamma mode explicitly to use labelled constants"
            ) from exc
        fallback = _with_efficiency_overrides(tabled, eta_cstar=eta_cstar, eta_CF=eta_CF)
        warnings.append(f"Live CEA requested but unavailable/failed: {exc}")
        warnings.append(
            f"Using the packaged NASA CEA v2 chamber table for {fallback.name} "
            "at the requested (Pc, O/F) instead (frozen-at-chamber baseline)."
        )
        return ThermochemistryResult(
            propellant=fallback,
            mode=thermo_mode,
            source=SOURCE_PACKAGED_AFTER_LIVE_FAILURE,
            cea_available=False,
            chamber_state={**_chamber_state_dict(fallback),
                           "mixture_ratio": fallback.OF},
            warnings=warnings,
        )

    if str(prop.transport_source or "").startswith(
        LIVE_TRANSPORT_UNAVAILABLE_PREFIX
    ):
        warnings.append(prop.transport_source)
    warnings.append(
        "RocketCEA supplies the chamber thermochemical snapshot only. The "
        "downstream nozzle still uses one calorically-perfect chamber gamma; "
        "this is a constant-gamma frozen-composition approximation, not a "
        "station-resolved CEA frozen-performance expansion."
    )
    return ThermochemistryResult(
        propellant=prop,
        mode=thermo_mode,
        source="rocketcea",
        cea_available=True,
        chamber_state={
            **_chamber_state_dict(prop),
            "mixture_ratio": mixture_ratio,
            "oxidizer": ox,
            "fuel": fu,
        },
        exit_state={
            "epsilon": epsilon,
            "thermo_mode": thermo_mode,
            "expansion_model": "constant_gamma_chamber_snapshot",
            "station_resolved_cea_exit_properties": False,
            "composition_evolution": "frozen_by_approximation_at_chamber_state",
        },
        warnings=warnings,
    )


def propellant_from_request(
    *,
    propellant_name: str | None,
    use_cea: bool,
    Pc: float,
    mixture_ratio: float | None = None,
    oxidizer: str | None = None,
    fuel: str | None = None,
    eta_Isp: float = 0.95,
    eta_cstar: float | None = None,
    eta_CF: float | None = None,
) -> tuple[Propellant, list[str]]:
    """Resolve propellant data and return warnings from any fallback path."""
    mode = THERMO_CEA_FROZEN if use_cea else THERMO_CONSTANT_GAMMA
    result = resolve_thermochemistry(
        thermo_mode=mode,
        propellant_name=propellant_name,
        Pc=Pc,
        mixture_ratio=mixture_ratio,
        oxidizer=oxidizer,
        fuel=fuel,
        eta_Isp=eta_Isp,
        eta_cstar=eta_cstar,
        eta_CF=eta_CF,
        require_cea=False,
    )
    return result.propellant, result.warnings
