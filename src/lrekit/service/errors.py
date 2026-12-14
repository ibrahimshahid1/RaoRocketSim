"""Exception types raised by the job service.

They live in one light module so the API layer (``apps/api`` later) can map
them to HTTP statuses without importing anything heavy.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BackendError",
    "JobRejectedError",
    "RunRecordImmutableError",
    "ServiceError",
    "UnknownRunError",
]


class ServiceError(Exception):
    """Base class for every error the service raises on purpose."""


class UnknownRunError(ServiceError, KeyError):
    """No run directory exists for the requested ``run_id`` in this store."""

    def __init__(self, run_id: str, store: Any = None) -> None:
        self.run_id = run_id
        self.store = store
        where = f" in store {store}" if store is not None else ""
        super().__init__(f"unknown run {run_id!r}{where}")

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return str(self.args[0])


class JobRejectedError(ServiceError, ValueError):
    """``submit`` refused a job; ``report`` is the :class:`ValidationReport`.

    Raised before any run directory is created, so a rejected job leaves no
    trace in the store.
    """

    def __init__(self, report: Any) -> None:
        self.report = report
        errors = getattr(report, "errors", ()) or ("job rejected",)
        super().__init__("; ".join(errors))


class RunRecordImmutableError(ServiceError, RuntimeError):
    """An ended run's record or manifest was about to change (plan §1.4)."""


class BackendError(ServiceError, RuntimeError):
    """A compute backend could not submit, query or cancel a job."""
