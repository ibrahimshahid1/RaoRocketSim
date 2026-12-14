"""Canonical stage identifiers (plan §1.3) and their legacy execution order.

One registry, shared by the manifest (``stages[]``), the banner bridge, the
summary-key ownership split and, from M4, the extracted stage units.  The ids
follow the §1.3 table, with the table's combined rows split into one id each:

* ``S05/S06.contour`` is ``S05.contour`` (S06 reliability/topology is reported
  inside it; the runner computes both in one block);
* ``S07.wall_sizing / cooling / structural``, ``S09.pump / throttle_map`` and
  ``S11.wall_cad / regen_cad / assembly`` are separate ids;
* ``S14.summary / release / panel`` is the single id ``S14.summary``.

``LEGACY_STAGE_ORDER`` is the order in which the runner at 391385c *enters*
each stage (first line of its block), which is not numeric order: the contour
figures (S12) run before wall sizing (S07), and the injector package (S11) and
figures (S12) run before the interface screen (S10).  Two blocks are split in
the runner and are listed at their first entry: S02.resolve (4058–4133 and
4363–4439, around S03.thermo) and S04.performance (4440–4460 and 5093–5108,
around S05.contour).
"""

from __future__ import annotations

import re

__all__ = [
    "INITIAL_STAGE",
    "LEGACY_ALWAYS_RUN",
    "LEGACY_STAGE_ORDER",
    "LEGACY_RUNNER_STAGES",
    "STAGE_IDS",
    "STAGE_ID_RE",
    "STAGE_RUNNER_LINES",
    "check_stage_id",
    "legacy_index",
]

#: Well-formed stage id: ``S`` + two digits + ``.`` + snake_case name.
#: Unknown-but-well-formed ids are accepted by the records (future stage units
#: such as a split ``S11.pump_cad`` must not need a schema change); only the
#: legacy split and the banner map are restricted to :data:`STAGE_IDS`.
STAGE_ID_RE = re.compile(r"^S\d{2}\.[a-z][a-z0-9_]*$")

#: Every stage id the legacy adapter can report, in runner entry order.
LEGACY_STAGE_ORDER: tuple[str, ...] = (
    "S02.resolve",
    "S03.thermo",
    "S04.performance",
    "S05.contour",
    "S12.contour_figures",
    "S07.wall_sizing",
    "S07.cooling",
    "S07.structural",
    "S08.injector",
    "S09.pump",
    "S09.throttle_map",
    "S11.injector_package",
    "S12.injector_figures",
    "S10.interface",
    "S11.wall_cad",
    "S11.regen_cad",
    "S11.assembly",
    "S11.viewer",
    "S14.summary",
)

#: Stages the unmodified runner actually executes (``S11.viewer`` is new: the
#: service derives GLB/VTKJS after the runner exits, plan §5).
LEGACY_RUNNER_STAGES: tuple[str, ...] = tuple(
    stage for stage in LEGACY_STAGE_ORDER if stage != "S11.viewer"
)

STAGE_IDS: frozenset[str] = frozenset(LEGACY_STAGE_ORDER)

#: Stages the runner's design path executes on every run that gets that far:
#: no flag turns them off (``S11.wall_cad``'s ``wall.stl`` block at 6682 is not
#: inside any ``if``).  The legacy split marks an always-run stage
#: ``succeeded`` when a *later* stage has evidence, even if the stage itself
#: left none: S03.thermo prints no banner and, on a run that dies before
#: ``summary.json`` (the D-02 contour failures), owns no key either, yet
#: "▸ Performance" proves it finished.
LEGACY_ALWAYS_RUN: tuple[str, ...] = (
    "S02.resolve",
    "S03.thermo",
    "S04.performance",
    "S05.contour",
    "S11.wall_cad",
    "S14.summary",
)

#: Stage the banner bridge opens before the first banner.  With ``--no-banner``
#: (all four parity argfiles) the runner prints nothing until "▸ Build plan",
#: which comes *after* thermochemistry, so S02.resolve/S03.thermo share the
#: pre-banner region (see ``events.ERROR_STAGE_HINTS`` for S03 attribution).
INITIAL_STAGE = "S02.resolve"

#: Runner line ranges at 391385c, from the §1.3 table (documentation only;
#: they drift as soon as anyone edits the runner).
STAGE_RUNNER_LINES: dict[str, str] = {
    "S02.resolve": "4058-4133, 4363-4439",
    "S03.thermo": "4134-4362",
    "S04.performance": "4440-4460, 5093-5108",
    "S05.contour": "4461-5092",
    "S12.contour_figures": "5109-5200",
    "S07.wall_sizing": "5201-5431",
    "S07.cooling": "5432-5585",
    "S07.structural": "5586-5642",
    "S08.injector": "5643-6232",
    "S09.pump": "6233-6458",
    "S09.throttle_map": "6459-6536",
    "S11.injector_package": "6537-6583",
    "S12.injector_figures": "6584-6597",
    "S10.interface": "6598-6681",
    "S11.wall_cad": "6682-6904",
    "S11.regen_cad": "6905-6930",
    "S11.assembly": "6931-6981",
    "S11.viewer": "(new; post-runner)",
    "S14.summary": "4923 (dict born), 6982 (written), 6985 (panel)",
}


def check_stage_id(stage_id: object, *, known_only: bool = False) -> str:
    """Return *stage_id* if well formed (and registered when *known_only*).

    Raises ``ValueError`` otherwise.
    """

    if not isinstance(stage_id, str) or not STAGE_ID_RE.match(stage_id):
        raise ValueError(f"malformed stage id {stage_id!r}; expected e.g. 'S05.contour'")
    if known_only and stage_id not in STAGE_IDS:
        raise ValueError(f"unregistered stage id {stage_id!r}")
    return stage_id


def legacy_index(stage_id: str) -> int:
    """Position of *stage_id* in :data:`LEGACY_STAGE_ORDER` (``ValueError`` if absent)."""

    return LEGACY_STAGE_ORDER.index(stage_id)
