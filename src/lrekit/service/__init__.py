"""LREKit job service: run records, artifacts, events and compute backends.

Plan: ``docs/architecture/JOB_SERVICE_PLAN_2026-12-12.md`` (IBR-50, M0-M1).

Modules:

* ``store``          -- app store root (``$LREKIT_STORE``), run-dir layout, run ids
* ``record``         -- ``RunRecordV2`` (``manifest.json`` 2.0.0) and ``JobDocument`` (``job.json``)
* ``manifest``       -- ``ArtifactRecord``, summary-key ownership, the shared file classifier
* ``subassemblies``  -- built-in sub-assemblies keyed on the 27 ``PartSpec`` ids
* ``events``         -- ``Event``, ``EventSink``, the stdout ``BannerBridge``
* ``cancel``         -- ``CancelToken``; ``provenance`` -- git/deps/platform, ``software_id``
* ``api``            -- validate / submit / status / cancel / events / artifacts
* ``legacy``         -- run the unmodified runner behind the service
* ``backfill``       -- infer records for existing ``builds/`` folders
* ``worker``         -- ``python -m lrekit.service.worker <run_dir>``
* ``backends``       -- ``ComputeBackend`` protocol, ``LocalBackend``

The package is standard library only and never imports JAX, Matplotlib or the
runner at import time; only the worker process does, inside ``run_worker``.
FastAPI/Pydantic/trimesh belong to ``apps/api`` and are not imported here.
"""

from __future__ import annotations

__all__: list[str] = []
