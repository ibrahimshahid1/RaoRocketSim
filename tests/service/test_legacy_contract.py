"""Legacy-adapter contract (IBR-50, plan §3 Step 1): refused argv, path flags, failure text.

Pure functions only; the runner is read as text, never imported or run.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import lrekit
from lrekit.service.events import match_error_hint
from lrekit.service.legacy import (
    LEGACY_ALTERNATE_MODE_FLAGS,
    LEGACY_PATH_FLAGS,
    LEGACY_PROG,
    LEGACY_REFUSED_FLAGS,
    failure_message,
    normalise_prog,
    refused_tokens,
)

SRC = Path(lrekit.__file__).resolve().parent.parent
RUNNER_TEXT = (SRC / "lrekit" / "application" / "runner.py").read_text(encoding="utf-8")
_FLAG_DEF = re.compile(r'add_argument\(\s*"(-[^"]+)"(?:\s*,\s*"(-[^"]+)")?')


def _runner_flags() -> set[str]:
    flags: set[str] = set()
    for first, second in _FLAG_DEF.findall(RUNNER_TEXT):
        flags.add(first)
        if second:
            flags.add(second)
    return flags


RUNNER_FLAGS = _runner_flags()


def test_refused_tokens_exact_prefix_cluster_and_double_dash():
    assert refused_tokens(["--no-banner", "--pc", "3e6"]) == []
    assert refused_tokens(["-i"]) == ["-i"]
    assert refused_tokens(["--interactive", "--show", "--help", "--tags"]) == [
        "--interactive", "--show", "--help", "--tags"]
    assert refused_tokens(["--interact"]) == ["--interact"]            # allow_abbrev
    assert refused_tokens(["--engine-mdo-opt"]) == ["--engine-mdo-opt"]
    assert refused_tokens(["--isp-sweep=250,320,6"]) == ["--isp-sweep=250,320,6"]
    assert refused_tokens(["-ih"]) == ["-ih"]                          # short cluster
    assert refused_tokens(["--pc", "3e6", "--", "--out", "x"]) == ["--"]
    assert refused_tokens(["--out", "builds/x"]) == []
    for flag in LEGACY_ALTERNATE_MODE_FLAGS:
        assert refused_tokens([flag]) == [flag]


def test_refused_flags_exist_and_no_accepted_flag_is_refused():
    """Static: the refusal list names real flags and never blocks an exact legitimate one."""

    refused = set(LEGACY_REFUSED_FLAGS)
    assert refused - {"-h", "--help"} <= RUNNER_FLAGS  # argparse adds -h/--help itself
    assert len(RUNNER_FLAGS) > 300
    blocked = sorted(f for f in RUNNER_FLAGS - refused
                     if refused_tokens([f]) or refused_tokens([f + "=1"]))
    assert blocked == []


def test_resource_flags_exist_and_the_shadow_set_is_exact():
    """Static: estimate_resources expands abbreviations exactly as the runner's argparse does.

    Every flag it reads is a runner flag, and the runner flags that are a
    proper prefix of one (argparse takes an exact flag before an
    abbreviation) are exactly LEGACY_RESOURCE_FLAG_SHADOWS.
    """

    from lrekit.service.legacy import LEGACY_RESOURCE_FLAG_SHADOWS, LEGACY_RESOURCE_FLAGS

    # --no-electric-pump comes from BooleanOptionalAction, not a literal
    assert re.search(r'"--electric-pump",\s*action=argparse\.BooleanOptionalAction', RUNNER_TEXT)
    assert set(LEGACY_RESOURCE_FLAGS) - {"--no-electric-pump"} <= RUNNER_FLAGS
    shadows = {flag for flag in RUNNER_FLAGS - set(LEGACY_RESOURCE_FLAGS)
               if any(r.startswith(flag) for r in LEGACY_RESOURCE_FLAGS)}
    assert shadows == set(LEGACY_RESOURCE_FLAG_SHADOWS)


def test_path_flags_are_exactly_the_runners_path_typed_flags():
    """Static: every ``type=Path`` flag except --out is staged; inline-value flags are not."""

    typed = set()
    for match in re.finditer(r'add_argument\(\s*"(--[^"]+)"[^)]*?type=Path', RUNNER_TEXT, re.S):
        typed.add(match.group(1))
    assert typed - {"--out"} == set(LEGACY_PATH_FLAGS)
    assert "--radiation-bands-json" not in LEGACY_PATH_FLAGS   # inline JSON (json.loads)
    assert "--movable-cd-map" not in LEGACY_PATH_FLAGS         # inline F:CD pairs
    assert LEGACY_PATH_FLAGS["--mdo-chamber-property-table"] == ("catalog",)


def test_failure_patterns_name_real_runner_messages():
    for phrase in ("contour failed the export gate", "thrust-chamber geometry gates failed",
                   "chamber geometry rejected: ", "injector rejected: ", "gates FAILED",
                   "requested throttle map is not reachable", "CAD export failed: ",
                   "no channel geometry fits the throat", "needs --material",
                   "needs real propellant identities"):
        assert phrase in RUNNER_TEXT, phrase


def test_failure_message_precedence():
    tail = [("stdout", "▸ Injector  (pintle)"), ("stdout", "    injector sized with FAILING gates"),
            ("stderr", "UserWarning: something unrelated"),
            ("stdout", "    injector gates FAILED — blocking chamber export; re-run with x"),
            ("stdout", "")]
    assert failure_message(tail, exit_code=2, exception=None) == (
        "injector gates FAILED — blocking chamber export; re-run with x")
    # an escaped exception wins
    assert failure_message(tail, exit_code=None, exception="ValueError: eps 4.524") == (
        "ValueError: eps 4.524")
    # exit 2 with no known phrase: the last non-banner stdout line (the runner prints its reason last)
    plain = [("stdout", "▸ Sizing channels"), ("stderr", "warn"),
             ("stdout", "    requirement infeasible — best margin 0.8")]
    assert failure_message(plain, exit_code=2, exception=None) == (
        "requirement infeasible — best margin 0.8")
    # argparse error on stderr
    parse = [("stderr", "usage: lrekit [-h] ..."),
             ("stderr", "lrekit: error: nozzle expansion rejected: eps too low")]
    assert failure_message(parse, exit_code=2, exception=None) == (
        "lrekit: error: nozzle expansion rejected: eps too low")
    # unexpected status, stderr only
    assert failure_message([("stderr", "Segmentation fault")], exit_code=139, exception=None) == (
        "Segmentation fault")
    # nothing at all: never empty
    assert failure_message([], exit_code=3, exception=None) == "runner exited with status 3"
    # ANSI is stripped
    coloured = [("stdout", "\033[31m    injector rejected: bad state\033[0m")]
    assert failure_message(coloured, exit_code=2, exception=None) == "injector rejected: bad state"


def test_argparse_prog_is_normalised_for_failure_parity():
    assert LEGACY_PROG == "lrekit"
    assert normalise_prog("__main__.py: error: x") == normalise_prog("lrekit: error: x") == "error: x"
    assert normalise_prog("usage: lrekit\nworker.py: error: y\n") == "usage: lrekit\nerror: y\n"


@pytest.mark.parametrize("line, stage", [
    ("    injector gates FAILED — blocking chamber export; re-run with --allow-infeasible-injector",
     "S08.injector"),
    ("    injector rejected: InjectorUnsupportedState: x", "S08.injector"),
    ("    electric pump gates FAILED — blocking chamber export", "S09.pump"),
    ("    requested pump CAD package failed a required geometry/export gate: KeyError", "S09.pump"),
    ("    requested throttle map is not reachable: x", "S09.throttle_map"),
    ("    requested pintle CAD package failed a required gate: x", "S11.injector_package"),
    ("    contour failed the export gate; no contour or CAD artifacts were written.", "S05.contour"),
    ("    thrust-chamber geometry gates failed; no contour or CAD artifacts", "S05.contour"),
    ("    chamber geometry rejected: x", "S05.contour"),
])
def test_error_hints_attribute_gate_exits(line, stage):
    assert match_error_hint(line) == stage
