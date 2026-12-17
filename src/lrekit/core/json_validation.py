"""JSON decoding for metadata that must be unambiguous and finite."""

import json
import math
from typing import Any


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_number(token: str) -> None:
    raise ValueError(f"nonfinite JSON number {token!r}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        _reject_nonfinite_number(token)
    return value


def parse_unique_json(raw: str) -> Any:
    """Decode JSON and reject duplicate keys and nonfinite numbers."""
    return json.loads(
        raw, object_pairs_hook=_unique_object,
        parse_constant=_reject_nonfinite_number, parse_float=_finite_float,
    )
