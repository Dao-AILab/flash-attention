"""Regression tests for FA4 packaging dependency floors (issue #3078)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "flash_attn" / "cute" / "pyproject.toml"
ASSERT_DSL_FLOOR_PATH = REPO_ROOT / "tools" / "ci" / "assert_dsl_floor.py"
RUN_FA4_CI_PATH = REPO_ROOT / "tools" / "ci" / "run_fa4_ci.py"

BAD_QUACK_VERSIONS = ("0.5.3", "0.6.0", "0.6.1", "0.6.2", "0.6.3")
MIN_SAFE_QUACK_VERSION = Version("0.6.4")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _read_pyproject_requirements() -> dict[str, Requirement]:
    with open(PYPROJECT_PATH, "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    reqs: dict[str, Requirement] = {}
    for dep in deps:
        req = Requirement(dep)
        assert req.name not in reqs, f"Duplicate dependency {req.name} in {PYPROJECT_PATH}"
        reqs[req.name] = req
    return reqs


def _satisfying_version(specifier: SpecifierSet) -> str:
    """Synthesize a PEP 440 version string that satisfies ``specifier``."""
    lower_bounds: list[Version] = []
    for spec in specifier:
        if spec.operator in ("==", "===") and not spec.version.endswith(".*"):
            candidate = Version(spec.version)
            if specifier.contains(candidate, prereleases=True):
                return str(candidate)
        if spec.operator in (">=", ">", "~="):
            lower_bounds.append(Version(spec.version))

    base = max(lower_bounds) if lower_bounds else Version("0.0.0")
    major, minor, micro = (base.release + (0, 0, 0))[:3]
    candidates = [
        base,
        Version(f"{major}.{minor}.{micro}"),
        *(Version(f"{major}.{minor}.{micro + delta}") for delta in range(1, 11)),
        Version(f"{major}.{minor + 1}.0"),
        Version(f"{major + 1}.0.0"),
    ]
    for candidate in candidates:
        if specifier.contains(candidate, prereleases=True):
            return str(candidate)
    raise AssertionError(f"Could not synthesize a version satisfying {specifier!s}")


@pytest.mark.parametrize("bad_version", BAD_QUACK_VERSIONS)
def test_pyproject_rejects_hanging_quack_versions(bad_version: str):
    req = _read_pyproject_requirements()["quack-kernels"]
    assert not req.specifier.contains(Version(bad_version), prereleases=True)


def test_pyproject_has_satisfiable_quack_floor():
    req = _read_pyproject_requirements()["quack-kernels"]
    assert len(req.specifier) > 0
    valid = Version(_satisfying_version(req.specifier))
    assert req.specifier.contains(valid, prereleases=True)
    assert valid >= MIN_SAFE_QUACK_VERSION


def test_assert_dsl_floor_accepts_satisfying_versions(monkeypatch):
    mod = _load_module("_test_assert_dsl_floor", ASSERT_DSL_FLOOR_PATH)
    reqs = _read_pyproject_requirements()
    fake_versions = {
        name: _satisfying_version(reqs[name].specifier) for name in mod.CHECKED if name in reqs
    }
    monkeypatch.setattr(mod, "version", lambda pkg: fake_versions[pkg])
    assert mod.main(str(PYPROJECT_PATH)) == 0


@pytest.mark.parametrize("bad_version", BAD_QUACK_VERSIONS)
def test_assert_dsl_floor_enforces_quack_floor(monkeypatch, bad_version: str):
    mod = _load_module("_test_assert_dsl_floor", ASSERT_DSL_FLOOR_PATH)
    reqs = _read_pyproject_requirements()
    fake_versions = {
        name: _satisfying_version(reqs[name].specifier) for name in mod.CHECKED if name in reqs
    }
    fake_versions["quack-kernels"] = bad_version
    monkeypatch.setattr(mod, "version", lambda pkg: fake_versions[pkg])
    assert mod.main(str(PYPROJECT_PATH)) == 1


def test_run_fa4_ci_read_dep_spec():
    mod = _load_module("_test_run_fa4_ci", RUN_FA4_CI_PATH)
    reqs = _read_pyproject_requirements()

    quack_spec = mod.read_dep_spec(PYPROJECT_PATH, "quack-kernels")
    cutlass_spec = mod.read_dep_spec(PYPROJECT_PATH, "nvidia-cutlass-dsl")

    assert SpecifierSet(quack_spec) == reqs["quack-kernels"].specifier
    assert SpecifierSet(cutlass_spec) == reqs["nvidia-cutlass-dsl"].specifier
    for bad_version in BAD_QUACK_VERSIONS:
        assert not SpecifierSet(quack_spec).contains(Version(bad_version), prereleases=True)
