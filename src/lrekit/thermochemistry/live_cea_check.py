"""
lrekit.thermochemistry.live_cea_check -- optional live NASA CEA re-check of a
table-interpolated chamber state (IBR-54, G7).

The packaged v2 chamber tables are generated offline by NASA CEA 3.3.4.  When
the ``cea`` package happens to be installed, :func:`recheck_chamber_state`
re-solves the final design point with the generator's holdout recipe and reports
the deviation of the interpolated state from CEA.  It never changes a result;
it only reports.  ``cea`` is imported lazily inside the function, never at
module import, so runtime LREKit does not depend on it.

Status values:

* ``"ok"`` -- every compared field within its tolerance;
* ``"deviation_exceeds_tolerance"`` -- at least one field outside it;
* ``"unavailable"`` -- missing source checkout or CEA, failed solve, or
  incomplete comparison data, with the reason recorded.

Tolerances: the generator's hold-out gate (max relative interpolation error
1e-4 per field, ``scripts/generate_chamber_tables.py``) is an acceptance
threshold on the sampled data. It gives no global error bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

#: The sampled interpolation threshold of the packaged tables (generator
#: hold-out gate).  Numerical-method/acceptance choice, not physics.
DEFAULT_RELATIVE_TOLERANCE = 1.0e-4
COMPARED_FIELDS = ("Tc", "MW", "gamma_fr", "cp_fr", "mu", "k_fr", "Pr_fr")

STATUS_OK = "ok"
STATUS_DEVIATION = "deviation_exceeds_tolerance"
STATUS_UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class ChamberRecheck:
    status: str
    Pc: float
    OF: float
    propellant: str
    tolerance: float
    deviations: Mapping[str, float] = field(default_factory=dict)
    cea_values: Mapping[str, float] = field(default_factory=dict)
    table_values: Mapping[str, float] = field(default_factory=dict)
    reason: str = ""
    cea_version: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "Pc_Pa": self.Pc,
            "OF": self.OF,
            "propellant": self.propellant,
            "relative_tolerance": self.tolerance,
            "relative_deviation": dict(self.deviations),
            "cea": dict(self.cea_values),
            "table": dict(self.table_values),
            "reason": self.reason,
            "cea_version": self.cea_version,
        }


def _pair_key(propellant: str) -> str | None:
    key = "".join(ch for ch in str(propellant).lower() if ch.isalnum())
    return {
        "loxrp1": "lox_rp1", "loxlch4": "lox_lch4", "loxlh2": "lox_lh2",
        "n2o4mmh": "n2o4_mmh",
    }.get(key)


def _solve_with_cea(pair_key: str, Pc: float, OF: float) -> tuple[dict[str, float], str]:
    """The generator's solve-(a) recipe at one point (lazy cea import)."""

    import importlib
    import sys
    from pathlib import Path

    import cea  # noqa: F401  -- raises ImportError when absent

    scripts = Path(__file__).resolve().parents[3] / "scripts"
    if not (scripts / "generate_chamber_tables.py").is_file():
        # Installed (non-source) package: the generator recipe is not shipped.
        raise RuntimeError(
            f"generator recipe scripts/generate_chamber_tables.py not found under "
            f"{scripts.parent} (re-check needs a source checkout)"
        )
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    generator = importlib.import_module("generate_chamber_tables")
    node = generator.CEAPair(pair_key).node(float(Pc), float(OF), supar=(5.0,))
    return {name: float(node["fields"][name]) for name in COMPARED_FIELDS}, str(
        getattr(cea, "__version__", "unknown"))


def recheck_chamber_state(
    propellant: str,
    Pc: float,
    OF: float,
    table_values: Mapping[str, float],
    *,
    tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
) -> ChamberRecheck:
    """Compare a table-interpolated chamber state with a live CEA solve."""

    def comparison_values(values: Mapping[str, float]) -> dict[str, float]:
        checked = {}
        for name in COMPARED_FIELDS:
            value = float(values[name])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            checked[name] = value
        return checked

    common = dict(Pc=float(Pc), OF=float(OF), propellant=str(propellant),
                  tolerance=float(tolerance))
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    try:
        table = comparison_values(table_values)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        return ChamberRecheck(status=STATUS_UNAVAILABLE,
                              reason=f"invalid or missing table value: {exc}", **common)
    common["table_values"] = table
    key = _pair_key(propellant)
    if key is None:
        return ChamberRecheck(status=STATUS_UNAVAILABLE,
                              reason=f"no CEA recipe for {propellant}", **common)
    try:
        live, version = _solve_with_cea(key, Pc, OF)
        live = comparison_values(live)
    except ImportError as exc:
        return ChamberRecheck(status=STATUS_UNAVAILABLE,
                              reason=f"NASA CEA (pip 'cea') not installed: {exc}", **common)
    except Exception as exc:  # noqa: BLE001 -- the check must never break a run
        return ChamberRecheck(status=STATUS_UNAVAILABLE,
                              reason=f"live CEA solve failed: {exc}", **common)
    deviations = {name: abs(table[name] / live[name] - 1.0) for name in COMPARED_FIELDS}
    worst = max(deviations.values())
    status = STATUS_OK if worst <= tolerance else STATUS_DEVIATION
    return ChamberRecheck(status=status, deviations=deviations, cea_values=live,
                          cea_version=version, **common)


__all__ = [
    "COMPARED_FIELDS", "ChamberRecheck", "DEFAULT_RELATIVE_TOLERANCE",
    "STATUS_DEVIATION", "STATUS_OK", "STATUS_UNAVAILABLE", "recheck_chamber_state",
]
