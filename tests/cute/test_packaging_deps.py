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


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _read_quack_requirement() -> Requirement:
    with open(PYPROJECT_PATH, "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    reqs = [Requirement(d) for d in deps]
    matches = [r for r in reqs if r.name == "quack-kernels"]
    assert len(matches) == 1
    return matches[0]


@pytest.mark.parametrize("bad_version", ["0.5.3", "0.6.0", "0.6.1", "0.6.2", "0.6.3"])
def test_pyproject_rejects_hanging_quack_versions(bad_version: str):
    req = _read_quack_requirement()
    assert not req.specifier.contains(Version(bad_version), prereleases=True)


@pytest.mark.parametrize("good_version", ["0.6.4", "0.6.5"])
def test_pyproject_accepts_fixed_quack_versions(good_version: str):
    req = _read_quack_requirement()
    assert req.specifier.contains(Version(good_version), prereleases=True)


@pytest.mark.parametrize(
    "quack_version,expected_rc",
    [
        ("0.6.3", 1),
        ("0.6.4", 0),
        ("0.6.5", 0),
    ],
)
def test_assert_dsl_floor_enforces_quack_floor(monkeypatch, quack_version: str, expected_rc: int):
    mod = _load_module("_test_assert_dsl_floor", ASSERT_DSL_FLOOR_PATH)
    fake_versions = {
        "nvidia-cutlass-dsl": "4.6.2",
        "quack-kernels": quack_version,
        "apache-tvm-ffi": "0.1.16",
    }
    monkeypatch.setattr(mod, "version", lambda pkg: fake_versions[pkg])
    assert mod.main(str(PYPROJECT_PATH)) == expected_rc


def test_run_fa4_ci_read_dep_spec():
    mod = _load_module("_test_run_fa4_ci", RUN_FA4_CI_PATH)

    quack_spec = mod.read_dep_spec(PYPROJECT_PATH, "quack-kernels")
    cutlass_spec = mod.read_dep_spec(PYPROJECT_PATH, "nvidia-cutlass-dsl")

    assert quack_spec == ">=0.6.4"
    assert not SpecifierSet(quack_spec).contains(Version("0.6.3"), prereleases=True)
    assert SpecifierSet(quack_spec).contains(Version("0.6.4"), prereleases=True)

    assert cutlass_spec == ">=4.6.2"
    assert SpecifierSet(cutlass_spec).contains(Version("4.6.2"), prereleases=True)
