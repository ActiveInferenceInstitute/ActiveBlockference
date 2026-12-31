"""Shared pytest fixtures."""

import itertools
import os
import random
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    """Isolate Git for the entire test and keep fixture writes inside tmp_path."""
    for key in tuple(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    empty = tmp_path / "empty-git"
    empty.mkdir()
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(empty))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "0")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    # Some readers strip GIT_* themselves before querying the temporary checkout.
    monkeypatch.setenv("HOME", str(empty))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(empty))
    environment = os.environ.copy()

    def run(root: Path, *args: str) -> str:
        if not root.resolve().is_relative_to(tmp_path.resolve()):
            raise ValueError("Git fixture requires a directory inside tmp_path")
        result = subprocess.run(
            [
                "git", "-C", str(root),
                "-c", f"core.hooksPath={empty}",
                "-c", "core.fsmonitor=false",
                "-c", "commit.gpgSign=false",
                "-c", "tag.gpgSign=false",
                "-c", "user.name=Fixture",
                "-c", "user.email=fixture@example.invalid",
                *args,
            ],
            stdin=subprocess.DEVNULL,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    return run


@pytest.fixture(autouse=True)
def _seed_rng():
    """Seed numpy + random before each test for reproducibility."""
    np.random.seed(42)
    random.seed(42)


@pytest.fixture
def grid_3x3():
    """Standard 3x3 grid coordinate list used across tests."""
    return list(itertools.product(range(3), repeat=2))


@pytest.fixture
def grid_4x4():
    return list(itertools.product(range(4), repeat=2))
