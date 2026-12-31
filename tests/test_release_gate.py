"""Consumer-visible release gate failure reporting."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import scripts.release_check as gate
from blockference.gnn_source import BOOTSTRAP_SHA256, SOURCE_MANIFEST_SHA256

ROOT = Path(__file__).resolve().parents[1]


def test_checkout_runtime_comes_from_the_gnn_checkout(tmp_path, monkeypatch):
    relative = Path("Scripts" if os.name == "nt" else "bin") / (
        "python.exe" if os.name == "nt" else "python"
    )
    python = tmp_path / ".venv" / relative
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")

    monkeypatch.setenv("GNN_ROOT", str(tmp_path))
    monkeypatch.delenv("GNN_RUNTIME_PYTHON", raising=False)
    monkeypatch.delenv("GNN_PYTHON", raising=False)
    assert gate.resolve_gnn_runtime() == str(python)

    monkeypatch.delenv("GNN_ROOT")
    assert gate.resolve_gnn_runtime(required=False) is None


def test_gnn_arm_without_runtime_cannot_write_a_passing_receipt(tmp_path):
    environment = dict(os.environ, UV_OFFLINE="1", UV_NO_SYNC="1")
    for name in ("GNN_ROOT", "GNN_RUNTIME_PYTHON", "GNN_PYTHON"):
        environment.pop(name, None)
    receipt = tmp_path / "gate.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "release_check.py"),
            "--arm", "gnn", "--timings", str(receipt), "--json",
        ],
        cwd=ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "gnn validation not run" in result.stderr
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload["arms"]["gnn"]["status"] == "failed"
    summary = next(line for line in result.stdout.splitlines() if line.startswith('{"arms":'))
    assert json.loads(summary)["ok"] is False


@pytest.fixture
def gate_repo(tmp_path, monkeypatch, git):
    root = tmp_path / "source"
    root.mkdir()
    git(root, "init", "-q")
    monkeypatch.setattr(gate, "ROOT", root)
    return root


def test_gate_repository_ignores_inherited_git_paths(tmp_path, monkeypatch, request):
    sentinel = tmp_path / "foreign.index"
    foreign = tmp_path / "foreign.git"
    other = tmp_path / "foreign-worktree"
    other.mkdir()
    monkeypatch.setenv("GIT_INDEX_FILE", str(sentinel))
    monkeypatch.setenv("GIT_DIR", str(foreign))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    # Set the inherited paths before requesting the fixture that initializes Git.
    root = request.getfixturevalue("gate_repo")
    git = request.getfixturevalue("git")
    (root / "tracked").touch()
    git(root, "add", "tracked")
    git(root, "commit", "-qm", "source")
    assert (root / ".git/index").is_file()
    assert gate._changed_paths() == set()
    assert not sentinel.exists()
    assert not foreign.exists()
    assert not list(other.iterdir())


def test_render_receipt_identifies_the_produced_pdf(tmp_path, monkeypatch, gate_repo, git):
    pdf = gate_repo / "manuscript.pdf"
    content = b"%PDF-1.4\nrender receipt regression\n"
    receipt = tmp_path / "gate.json"
    monkeypatch.setitem(gate.RENDER_TARGETS, "pdf", pdf)
    git(gate_repo, "commit", "--allow-empty", "-qm", "source")
    commit = git(gate_repo, "rev-parse", "HEAD")

    def render(command):
        pdf.write_bytes(content)

    monkeypatch.setattr(gate, "_run", render)
    assert gate.main(["--arm", "render", "--timings", str(receipt)]) == 0
    recorded = json.loads(receipt.read_text(encoding="utf-8"))["arms"]["render"]
    assert recorded["status"] == "passed"
    assert recorded["artifact"] == {
        "path": "manuscript.pdf",
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "source_commit": commit,
    }


def test_render_provenance_requires_the_pdf(tmp_path, monkeypatch):
    monkeypatch.setitem(gate.RENDER_TARGETS, "pdf", tmp_path / "absent.pdf")
    with pytest.raises(FileNotFoundError):
        gate._render_artifact()


def test_manuscript_drift_counts_new_files_but_allows_rebuilt_figures(gate_repo, git):
    figures = gate_repo / "docs/manuscript/figures"
    figures.mkdir(parents=True)
    (gate_repo / ".gitignore").write_text("docs/_build/\n", encoding="utf-8")
    (figures / "tracked.svg").write_text("original", encoding="utf-8")
    (figures / "removed.png").write_bytes(b"original")
    git(gate_repo, "add", ".")
    git(gate_repo, "commit", "-qm", "source")
    (gate_repo / "pre-existing.txt").touch()
    before = gate._changed_paths()
    assert before == {"pre-existing.txt"}

    (figures / "tracked.svg").write_text("new rendering", encoding="utf-8")
    (figures / "removed.png").unlink()
    (figures / "new figure.svg").touch()
    (figures / "new.png").touch()
    (gate_repo / "docs/_build").mkdir()
    (gate_repo / "docs/_build/manuscript.md").touch()
    (gate_repo / "docs/manuscript/new.json").touch()
    assert gate._changed_paths() - before == {
        "docs/manuscript/figures/new figure.svg",
        "docs/manuscript/figures/new.png",
        "docs/manuscript/figures/removed.png",
        "docs/manuscript/new.json",
    }


def test_manuscript_requires_the_registered_figures_in_head(
    gate_repo, git, tmp_path, monkeypatch
):
    manuscript = gate_repo / "docs/manuscript"
    figures = manuscript / "figures"
    figures.mkdir(parents=True)
    svg = figures / "demo.svg"
    png = figures / "demo.png"
    png.write_bytes(b"original")
    entry = {"label": "fig:demo", "source": "01_demo.md", "svg": svg.name, "png": png.name}
    (manuscript / "figure-registry.json").write_text(
        json.dumps({"schema": "manuscript-figures/v1", "figures": [entry]}), encoding="utf-8"
    )
    git(gate_repo, "add", ".")
    git(gate_repo, "commit", "-qm", "missing SVG")
    (gate_repo / "unrelated.txt").touch()

    def rebuild(command):
        if command[-1] == "scripts/build_manuscript.py":
            svg.write_text("regenerated", encoding="utf-8")
            png.write_bytes(b"host-dependent rendering")

    monkeypatch.setattr(gate, "_run", rebuild)
    receipt = tmp_path / "gate.json"
    args = ["--arm", "manuscript", "--gnn-runtime", sys.executable, "--timings", str(receipt)]

    def assert_drift(name):
        assert gate.main(args) == 1
        arm = json.loads(receipt.read_text(encoding="utf-8"))["arms"]["manuscript"]
        assert arm["status"] == "failed"
        assert name in arm["error"]

    assert_drift(svg.name)
    assert svg.is_file()
    assert_drift(svg.name)  # Already untracked when the second build begins.
    (gate_repo / ".gitignore").write_text("demo.svg\n", encoding="utf-8")
    assert_drift(svg.name)
    git(gate_repo, "add", "-f", "--", svg.relative_to(gate_repo).as_posix())
    assert_drift(svg.name)  # Staged, still absent from HEAD.
    git(gate_repo, "commit", "-qm", "include SVG")
    assert gate.main(args) == 0

    obsolete = figures / "obsolete.png"
    obsolete.touch()
    git(gate_repo, "add", "--", obsolete.relative_to(gate_repo).as_posix())
    git(gate_repo, "commit", "-qm", "orphan")
    obsolete.unlink()
    assert_drift(obsolete.name)


def test_gate_guide_matches_setup_uv_pins():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    guide = (ROOT / "docs/development/gate.md").read_text(encoding="utf-8")
    jobs = yaml.safe_load(workflow)["jobs"]
    for name in ("test", "gnn-conformance"):
        setup = next(
            step
            for step in jobs[name]["steps"]
            if step.get("uses", "").startswith("astral-sh/setup-uv@")
        )
        assert f"`{setup['uses']}`" in guide
        assert f"uv `{setup['with']['version']}`" in guide
    for release in re.findall(r"# astral-sh/setup-uv (v[\d.]+)", workflow):
        assert f"`{release}`" in guide


def test_workflow_delivers_reviewed_resources_before_release():
    """Keep immutable resource delivery and release-environment forwarding together."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["gnn-conformance"]["steps"]
    resources = next(step for step in steps if step.get("id") == "resources")
    release = next(step for step in steps if "--arm all" in step.get("run", ""))
    assert steps.index(resources) < steps.index(release)
    script = resources["run"]
    assert "https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/e9fc507386259a6d04f45ae0e1e5991d0b0cec28" in script
    assert f"{BOOTSTRAP_SHA256}  gnn_bootstrap.py" in script
    assert f"{SOURCE_MANIFEST_SHA256}  v6.0.0-source-manifest.json" in script
    assert script.count("sha256sum --check --strict") == 2
    assert script.index("sha256sum --check --strict") < script.index('>> "$GITHUB_OUTPUT"')
    assert release["env"]["GNN_BOOTSTRAP"] == "${{ steps.resources.outputs.bootstrap }}"
    assert release["env"]["GNN_SOURCE_MANIFEST"] == "${{ steps.resources.outputs.manifest }}"
    assert release["env"]["GNN_RUNTIME_PYTHON"] == "${{ steps.runtime.outputs.python }}"


def test_failed_captured_command_keeps_real_diagnostics_and_exit(tmp_path, capsys):
    command = [
        sys.executable, "-c",
        "import sys; print('real failure detail'); "
        "print('real stderr detail', file=sys.stderr); sys.exit(7)",
    ]
    with pytest.raises(subprocess.CalledProcessError) as caught:
        gate._run(command, cwd=tmp_path, capture=True)
    assert caught.value.returncode == 7
    captured = capsys.readouterr()
    assert "real failure detail" in captured.out
    assert "real stderr detail" in captured.err


def test_python_floor_runs_the_runtime_only_wheel_gate():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = workflow["jobs"]["test"]
    assert "3.11" in job["strategy"]["matrix"]["python-version"]
    assert any(
        step.get("run") == "uv run python scripts/release_check.py --arm package"
        for step in job["steps"]
    )
