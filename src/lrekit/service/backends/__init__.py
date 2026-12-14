"""Compute backends for the job service (plan §4).

``base`` holds the protocol and data contracts; ``local`` runs workers as
subprocesses (M1); ``slurm`` (M5, SSH to node01) and cloud come later.
Importing this package does not import any backend implementation.
"""

from __future__ import annotations

__all__: list[str] = []
