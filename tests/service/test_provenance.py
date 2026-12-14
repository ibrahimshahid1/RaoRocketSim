"""Provenance collection, ``software_id`` stability and the environment lock (plan §1.6, M0).

Fast unit tests: every git repository here is a throwaway in ``tmp_path``, and
git runs with the user's global and system config disabled, so the results do
not depend on the machine.  Nothing imports JAX.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

import lrekit
from lrekit.service import provenance as prov
from lrekit.service._io import json_text, sha256_bytes
from lrekit.service.provenance import (
    ENV_LOCK_RELPATH,
    FATAL_PROVENANCE_FIELDS,
    PROVENANCE_PACKAGES,
    SOFTWARE_ID_EXCLUDED_FIELDS,
    VOLATILE_PROVENANCE_FIELDS,
    Provenance,
    collect_provenance,
    provenance_differences,
    read_provenance,
    write_provenance,
)
from lrekit.service.store import canonical_path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
LOCK = REPO / ENV_LOCK_RELPATH
H = "a" * 64
H2 = "b" * 64
SHA = "391385c" + "0" * 33
TS = "2026-12-13T05:00:00.000000Z"

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.fixture(autouse=True)
def _hermetic_git(monkeypatch):
    """Keep the user's ~/.gitconfig and global excludes out of every git call."""

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _git(cwd: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=cwd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A committed checkout shaped like this one: pyproject, src/, a lock, an ignore rule."""

    root = tmp_path / "checkout"
    (root / "src").mkdir(parents=True)
    (root / "locks").mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (root / "src" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (root / "locks" / "lrekit-universal.txt").write_text("# lock\nnumpy==2.4.6\n", encoding="utf-8")
    (root / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "symbolic-ref", "HEAD", "refs/heads/main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--no-verify", "-m", "init")
    return root


def _provenance(**changes) -> Provenance:
    base = dict(
        python="3.12.14", platform="macOS-15.8-arm64-arm-64bit", arch="arm64",
        lrekit_version="0.1.1", lrekit_path="/repo/src/lrekit",
        packages={name: ("0.6.2" if name.startswith("jax") else None) for name in PROVENANCE_PACKAGES},
        git_sha=SHA, git_dirty=True, diff_sha256=H, branch="ibr-50", env_lock_sha256=H2,
        collected_at=TS,
    )
    base.update(changes)
    return Provenance(**base)


# --------------------------------------------------------------------------
# software_id
# --------------------------------------------------------------------------

def test_software_id_definition_is_pinned():
    # The exact bytes that are hashed.  A new identity field, a renamed
    # field or a change to canonical_json changes every software_id: this
    # test makes that a deliberate edit, not an accident.  lrekit_path and
    # numerics_env are not hashed (review 2026-12-13: location is not identity).
    expected = (
        '{"arch":"arm64","branch":"ibr-50","diff_sha256":"' + H + '",'
        '"env_lock_sha256":"' + H2 + '","git_dirty":true,"git_sha":"' + SHA + '",'
        '"lrekit_version":"0.1.1",'
        '"packages":{"CoolProp":null,"OCP":null,"cadquery":null,"equinox":null,'
        '"gmsh":null,"jax":"0.6.2","jaxlib":"0.6.2","matplotlib":null,"numpy":null,'
        '"optimistix":null,"rocketcea":null,"scipy":null,"trimesh":null},'
        '"platform":"macOS-15.8-arm64-arm-64bit","python":"3.12.14","schema_version":"1.0.0"}'
    )
    assert _provenance().software_id == "sw:" + sha256_bytes(expected.encode("utf-8"))


def test_software_id_ignores_timestamps_order_and_serialisation():
    reference = _provenance().software_id
    assert VOLATILE_PROVENANCE_FIELDS == ("collected_at",)
    assert _provenance(collected_at=None).software_id == reference
    assert _provenance(collected_at="2027-01-01T00:00:00Z").software_id == reference
    reordered = dict(reversed(list(_provenance().packages.items())))
    assert _provenance(packages=reordered).software_id == reference
    reloaded = Provenance.from_dict(json.loads(json.dumps(_provenance().to_dict())))
    assert reloaded == _provenance() and reloaded.software_id == reference


def test_documents_without_collected_at_still_load():
    doc = _provenance().to_dict()
    del doc["collected_at"]
    old = Provenance.from_dict(doc)
    assert old.collected_at is None
    assert old.software_id == _provenance().software_id


@pytest.mark.parametrize("change", [
    {"python": "3.12.15"},
    {"platform": "Linux-6.8.0-x86_64-with-glibc2.35"},
    {"arch": "x86_64"},
    {"lrekit_version": "0.1.2"},
    {"git_sha": "1" * 40},
    {"diff_sha256": H2},
    {"git_dirty": False, "diff_sha256": None},
    {"git_sha": None, "git_dirty": None, "diff_sha256": None},
    {"branch": None},
    {"env_lock_sha256": None},
    {"packages": {**_provenance().packages, "numpy": "2.4.6"}},
], ids=lambda change: ",".join(change))
def test_software_id_changes_with_every_non_volatile_field(change):
    assert _provenance(**change).software_id != _provenance().software_id


def test_software_id_is_the_same_wherever_the_checkout_lives():
    """Location and the recorded JAX/XLA environment are shown, compared, but not identity."""

    reference = _provenance()
    moved = _provenance(lrekit_path="/elsewhere/src/lrekit")
    tuned = _provenance(numerics_env={"XLA_FLAGS": "--xla_cpu_enable_fast_math=false"})
    assert moved.software_id == tuned.software_id == reference.software_id
    assert SOFTWARE_ID_EXCLUDED_FIELDS == ("collected_at", "lrekit_path", "numerics_env")
    assert provenance_differences(reference, moved) == ("lrekit_path",)
    assert provenance_differences(reference, tuned) == ("numerics_env",)
    assert FATAL_PROVENANCE_FIELDS == ("lrekit_path",)


def test_environment_id_covers_only_the_installed_environment():
    reference = _provenance().environment_id
    assert re.match(r"^env:[0-9a-f]{64}$", reference)
    for change in ({"git_sha": "1" * 40}, {"branch": None}, {"lrekit_path": "/x/src/lrekit"},
                   {"diff_sha256": H2}, {"lrekit_version": "0.1.2"}):
        assert _provenance(**change).environment_id == reference, change
    for change in ({"python": "3.12.15"}, {"env_lock_sha256": None},
                   {"packages": {**_provenance().packages, "jax": "0.7.0"}}):
        assert _provenance(**change).environment_id != reference, change


def test_collect_provenance_records_the_numerics_environment(monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=1")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("LREKIT_KILL_GRACE_S", "5")
    found = collect_provenance(git_timeout_s=10)
    assert found.numerics_env["XLA_FLAGS"] == "--xla_force_host_platform_device_count=1"
    assert found.numerics_env["JAX_PLATFORMS"] == "cpu"
    assert "LREKIT_KILL_GRACE_S" not in found.numerics_env
    assert list(found.numerics_env) == sorted(found.numerics_env)


def test_provenance_differences_skip_the_timestamp():
    submitted = _provenance()
    later = _provenance(collected_at="2026-12-13T06:00:00Z")
    assert provenance_differences(submitted, later) == ()
    changed = _provenance(collected_at=None, env_lock_sha256=None, branch="main")
    assert provenance_differences(submitted, changed) == ("branch", "env_lock_sha256")


@pytest.mark.parametrize("bad", [
    {"collected_at": "2026-12-13T05:00:00"},  # no UTC offset
    {"collected_at": "yesterday"},
    {"branch": ""},
    {"env_lock_sha256": "ABC"},
])
def test_invalid_documents_are_refused(bad):
    with pytest.raises(ValueError):
        _provenance(**bad)


# --------------------------------------------------------------------------
# collect_provenance on throwaway repositories
# --------------------------------------------------------------------------

@needs_git
def test_collecting_twice_from_an_unchanged_checkout_gives_one_software_id(repo):
    first = collect_provenance(repo)
    second = collect_provenance(repo)
    assert first.collected_at and first.collected_at.endswith("Z")
    assert first.software_id == second.software_id
    assert provenance_differences(first, second) == ()


@needs_git
def test_collect_describes_the_checkout(repo):
    found = collect_provenance(repo)
    head = _git(repo, "rev-parse", "HEAD").decode().strip()
    assert (found.git_sha, found.git_dirty, found.diff_sha256, found.branch) == (
        head, False, None, "main")
    assert found.env_lock_sha256 == hashlib.sha256(
        (repo / ENV_LOCK_RELPATH).read_bytes()).hexdigest()
    assert found.python == platform.python_version()
    assert found.arch == (platform.machine() or "unknown")
    assert found.lrekit_version == lrekit.__version__
    assert found.lrekit_path == str(canonical_path(Path(lrekit.__file__).parent))
    assert list(found.packages) == list(PROVENANCE_PACKAGES)


@needs_git
def test_dirty_state_tracks_tracked_untracked_and_ignored_files(repo):
    clean = collect_provenance(repo)

    (repo / "ignored").mkdir()
    (repo / "ignored" / "big.bin").write_bytes(b"\0" * 1024)
    assert collect_provenance(repo).software_id == clean.software_id  # ignored files never count

    (repo / "src" / "mod.py").write_text("X = 2\n", encoding="utf-8")
    edited = collect_provenance(repo)
    assert edited.git_dirty is True and edited.diff_sha256 is not None
    assert edited.software_id != clean.software_id

    (repo / "src" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    assert collect_provenance(repo).software_id == clean.software_id  # reverting restores the id

    (repo / "src" / "new.py").write_text("Y = 1\n", encoding="utf-8")
    untracked = collect_provenance(repo)
    assert untracked.git_dirty is True
    (repo / "src" / "new.py").write_text("Y = 2\n", encoding="utf-8")
    assert collect_provenance(repo).diff_sha256 != untracked.diff_sha256  # contents, not names


@needs_git
def test_untracked_part_of_diff_sha256_matches_the_definition(repo):
    (repo / "b.txt").write_bytes(b"beta")
    (repo / "a.txt").write_bytes(b"alpha")
    expected = hashlib.sha256(b"a.txt\0alpha\0b.txt\0beta\0").hexdigest()
    assert collect_provenance(repo).diff_sha256 == expected


@needs_git
def test_tracked_part_of_diff_sha256_is_git_diff_binary(repo):
    (repo / "src" / "mod.py").write_text("X = 3\n", encoding="utf-8")
    (repo / "locks" / "lrekit-universal.txt").write_bytes(b"\x00\x01binary\n")
    diff = _git(repo, "diff", "--binary", "HEAD")
    assert diff
    assert collect_provenance(repo).diff_sha256 == hashlib.sha256(diff).hexdigest()


@needs_git
def test_diff_sha256_ignores_diff_configuration(repo):
    (repo / "src" / "mod.py").write_text("X = 3\nZ = 4\n", encoding="utf-8")
    (repo / "src" / "renamed.py").write_text("X = 1\n", encoding="utf-8")
    _git(repo, "rm", "-q", "--cached", "src/mod.py")
    _git(repo, "add", "src/renamed.py")
    reference = collect_provenance(repo).diff_sha256
    order = repo / ".git" / "order.txt"
    order.write_text("src/renamed.py\n", encoding="utf-8")
    for key, value in [("diff.noprefix", "true"), ("diff.mnemonicPrefix", "true"),
                       ("diff.context", "9"), ("diff.renames", "copies"),
                       ("diff.algorithm", "histogram"), ("color.diff", "always"),
                       ("diff.orderFile", str(order)), ("diff.external", "false")]:
        _git(repo, "config", key, value)
    assert collect_provenance(repo).diff_sha256 == reference


@needs_git
def test_detached_head_has_no_branch(repo):
    _git(repo, "checkout", "-q", "--detach")
    found = collect_provenance(repo)
    assert found.branch is None and found.git_sha is not None


# --------------------------------------------------------------------------
# git-less operation: every git field None, everything else still recorded
# --------------------------------------------------------------------------

def _assert_gitless(found: Provenance) -> None:
    assert (found.git_sha, found.git_dirty, found.diff_sha256, found.branch) == (None,) * 4
    assert found.lrekit_path == str(canonical_path(Path(lrekit.__file__).parent))
    assert re.match(r"^sw:[0-9a-f]{64}$", found.software_id)
    assert Provenance.from_dict(found.to_dict()) == found


def test_gitless_when_git_is_not_installed(repo, tmp_path, monkeypatch):
    empty = tmp_path / "no-git-here"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    found = collect_provenance(repo)
    _assert_gitless(found)
    assert found.env_lock_sha256 is not None  # the lock does not need git


def test_gitless_outside_a_repository(tmp_path):
    root = tmp_path / "exported"
    (root / "locks").mkdir(parents=True)
    (root / ENV_LOCK_RELPATH).write_bytes(b"jax==0.6.2\n")
    found = collect_provenance(root)
    _assert_gitless(found)
    assert found.env_lock_sha256 == hashlib.sha256(b"jax==0.6.2\n").hexdigest()


def test_gitless_for_a_missing_root(tmp_path):
    found = collect_provenance(tmp_path / "does-not-exist")
    _assert_gitless(found)
    assert found.env_lock_sha256 is None


@needs_git
def test_a_directory_inside_another_repository_is_not_described_by_it(repo):
    nested = repo / "src"
    _assert_gitless(collect_provenance(nested))


@needs_git
def test_a_failed_git_query_never_claims_a_clean_tree(repo, monkeypatch):
    (repo / "src" / "mod.py").write_text("X = 9\n", encoding="utf-8")

    def broken(*_args, **_kwargs):
        raise prov._GitUnavailable("diff failed")

    monkeypatch.setattr(prov, "_git_hash_output", broken)
    _assert_gitless(collect_provenance(repo))


@needs_git
def test_a_hung_git_is_killed_after_the_timeout(repo, monkeypatch):
    real_argv = prov._git_argv
    sleep = shutil.which("sleep") or "/bin/sleep"
    monkeypatch.setattr(prov, "_git_argv", lambda root, args: (
        [sleep, "30"] if args[0] == "diff" else real_argv(root, args)))
    started = time.monotonic()
    found = collect_provenance(repo, git_timeout_s=2.0)
    assert time.monotonic() - started < 15.0  # killed, not waited out
    _assert_gitless(found)


@needs_git
def test_default_root_comes_from_the_package_never_the_cwd(repo, tmp_path, monkeypatch):
    # An installed wheel (no pyproject two levels up) has no checkout, even
    # when the cwd is a repository: the worker's cwd is the run directory.
    wheel_pkg = canonical_path(tmp_path / "site-packages" / "lrekit")
    wheel_pkg.mkdir(parents=True)
    assert prov._default_repo_root(wheel_pkg) is None
    assert prov._default_repo_root(canonical_path(SRC / "lrekit")) == canonical_path(REPO)

    monkeypatch.chdir(repo)
    monkeypatch.setattr(prov, "_locate_lrekit", lambda: (wheel_pkg, "0.1.1"))
    found = collect_provenance()
    assert (found.git_sha, found.env_lock_sha256) == (None, None)
    assert found.lrekit_path == str(wheel_pkg)


# --------------------------------------------------------------------------
# packages
# --------------------------------------------------------------------------

def test_package_versions_use_distribution_names(monkeypatch):
    installed = {"jax": "0.6.2", "cadquery-ocp-novtk": "7.8.1.1", "OCP": "0.1.9",
                 "CoolProp": "7.2.0"}
    asked: list[str] = []

    def fake_version(name: str) -> str:
        asked.append(name)
        if name == "scipy":
            raise RuntimeError("corrupt metadata")
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(prov.importlib.metadata, "version", fake_version)
    versions = prov._package_versions()
    assert list(versions) == list(PROVENANCE_PACKAGES)
    assert versions["jax"] == "0.6.2" and versions["CoolProp"] == "7.2.0"
    assert versions["OCP"] == "7.8.1.1"  # cadquery-ocp missing, the novtk build found
    assert versions["scipy"] is None and versions["gmsh"] is None
    assert "OCP" not in asked  # the unrelated PyPI 'OCP' distribution is never consulted


# --------------------------------------------------------------------------
# this checkout, the import budget, and the files
# --------------------------------------------------------------------------

@needs_git
def test_collect_on_this_checkout():
    found = collect_provenance()
    assert found.lrekit_path == str(canonical_path(Path(lrekit.__file__).parent))
    assert list(found.packages) == list(PROVENANCE_PACKAGES)
    if canonical_path(Path(lrekit.__file__).parent) == canonical_path(SRC / "lrekit"):
        assert found.git_sha is None or re.match(r"^[0-9a-f]{40}$", found.git_sha)
        if LOCK.is_file():
            assert found.env_lock_sha256 == hashlib.sha256(LOCK.read_bytes()).hexdigest()


def test_collect_imports_none_of_the_packages_it_versions():
    code = (
        "import sys\n"
        "from lrekit.service.provenance import collect_provenance\n"
        "collect_provenance()\n"
        "heavy = ['jax', 'jaxlib', 'numpy', 'scipy', 'matplotlib', 'cadquery', 'OCP',\n"
        "         'CoolProp', 'rocketcea', 'equinox', 'optimistix', 'lrekit.optimization',\n"
        "         'lrekit.application.runner']\n"
        "print(sorted(m for m in heavy if m in sys.modules))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-s", "-c", code], env=env, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    assert done.stdout.strip() == "[]"


def test_write_and_read_provenance(tmp_path, monkeypatch):
    document = _provenance()
    file_sha, software_id = write_provenance(tmp_path, document)
    written = tmp_path / "provenance.json"
    assert file_sha == hashlib.sha256(written.read_bytes()).hexdigest()
    assert software_id == document.software_id
    assert written.read_text(encoding="utf-8") == json_text(document.to_dict())
    assert read_provenance(written) == document

    write_provenance(tmp_path, document, filename="worker_provenance.json")
    assert read_provenance(tmp_path / "worker_provenance.json") == document
    with pytest.raises(ValueError):
        write_provenance(tmp_path, document, filename="../escape.json")

    monkeypatch.setattr(prov, "collect_provenance", lambda: _provenance(branch="collected"))
    _, collected_id = write_provenance(tmp_path, None, filename="auto.json")
    assert collected_id == _provenance(branch="collected").software_id


# --------------------------------------------------------------------------
# the environment lock
# --------------------------------------------------------------------------

def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _lock_entries(text: str) -> list[tuple[str, str, str, list[str]]]:
    """``(name, version, marker, hashes)`` per requirement of a uv requirements lock."""

    logical: list[str] = []
    current = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not current and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            current += line[:-1].strip() + " "
            continue
        logical.append(current + line)
        current = ""
    entries = []
    for entry in logical:
        head, *hashes = entry.split(" --hash=")
        requirement, _, marker = head.partition(";")
        name, sep, version = requirement.strip().partition("==")
        assert sep, f"lock line is not an exact pin: {entry!r}"
        entries.append((_norm(name), version.strip(), marker.strip(), [h.strip() for h in hashes]))
    return entries


def _declared_requirements() -> list[str]:
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project.get("optional-dependencies", {})
    return [*project["dependencies"], *extras.get("dev", ()), *extras.get("cad", ()),
            *extras.get("cea", ())]


@pytest.fixture(scope="module")
def lock_text() -> str:
    if not LOCK.is_file():
        pytest.skip(f"{ENV_LOCK_RELPATH} is not in this checkout")
    return LOCK.read_text(encoding="utf-8")


def test_lock_header_says_how_it_was_generated(lock_text):
    assert lock_text.startswith("# LREKit environment lock")
    header_lines = []
    for line in lock_text.splitlines():
        if not line.startswith("#"):
            break
        header_lines.append(line)
    header = "\n".join(header_lines)
    for needle in ("uv pip compile pyproject.toml", "--universal", "--extra dev",
                   "--extra cad", "--extra cea", "--generate-hashes", ".venv-jax",
                   "locks/overrides.txt"):
        assert needle in header, needle
    assert (REPO / "locks" / "overrides.txt").is_file()


def test_lock_pins_every_package_exactly_with_hashes(lock_text):
    entries = _lock_entries(lock_text)
    assert len(entries) > 40
    for name, version, _marker, hashes in entries:
        assert re.match(r"^[0-9A-Za-z.+!-]+$", version), (name, version)
        assert hashes and all(re.match(r"^sha256:[0-9a-f]{64}$", h) for h in hashes), name


def test_lock_agrees_with_pyproject(lock_text):
    pins: dict[str, list[str]] = {}
    for name, version, _marker, _hashes in _lock_entries(lock_text):
        pins.setdefault(name, []).append(version)
    for requirement in _declared_requirements():
        name = _norm(re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement).group(1))
        assert name in pins, f"{name} is declared in pyproject.toml but not locked"
        exact = re.search(r"==\s*([^\s,;]+)", requirement)
        if exact:
            assert set(pins[name]) == {exact.group(1)}, (name, pins[name])
    assert pins["jax"] == ["0.6.2"] and pins["jaxlib"] == ["0.6.2"]
