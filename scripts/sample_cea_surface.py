#!/usr/bin/env python3
"""Retired v1 chamber-table sampler (IBR-54).

The v1 tables this script wrote stored RocketCEA's EQUILIBRIUM chamber gamma
under a "frozen" label, used the RocketCEA ``RP-1`` card, and carried no
transport properties.  They are no longer accepted by the loaders.

Use the NASA CEA 3.3.4 generator instead (frozen-at-chamber baseline, C2
spline tables with transport, hold-out and gradient gates):

    builds/ibr54/venv-tools/bin/python scripts/generate_chamber_tables.py --pairs all

(any Python >= 3.11 environment with ``cea==3.3.4``, numpy and scipy).
"""

from __future__ import annotations

import sys

MESSAGE = (
    "scripts/sample_cea_surface.py is retired (IBR-54): v1 tables stored the "
    "equilibrium chamber gamma under a 'frozen' label and are refused by the "
    "loaders.  Run scripts/generate_chamber_tables.py (NASA CEA 3.3.4) instead."
)


def main(argv=None) -> int:
    raise SystemExit(MESSAGE)


if __name__ == "__main__":
    main(sys.argv[1:])
