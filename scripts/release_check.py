"""Run the canonical ActiveBlockference gate, one arm at a time.

The release gate is one entry point with separately runnable arms so a
contributor can run the arm they need without paying for the whole gate. Every
arm is the exact command CI runs; CI invokes these arms instead of keeping a
second copy of any command.

Arms:

* ``lint`` -- Ruff over the package, tests, ``GRTs``, and scripts.
* ``types`` -- mypy over the package at the ``requires-python`` floor.
* ``test`` -- fast pytest selection (``-m "not slow"``), no coverage floor.
* ``test-full`` -- the whole suite with the 90% coverage floor.
* ``docs`` -- Markdown links/anchors and the generated gate metrics.
* ``manuscript`` -- variables freshness, source validation, build, and drift.
* ``gnn`` -- the shared ``gnn.importers`` pin check, specification drift, and
  pinned-parser conformance.
* ``smoke`` -- pipeline, validation, and standalone ``run`` JSON smoke checks.
* ``package`` -- wheel build, isolated import, radCAD pipeline, and artifact validation.
* ``render`` -- render the manuscript to PDF (needs Pandoc and XeLaTeX).
* ``fast`` -- ``lint``, ``types``, ``test``, ``docs``.
* ``all`` -- every release arm (``test`` and ``render`` are excluded).

``fast`` is the default; ``all`` is the release gate. Refresh the measured
numbers with ``--arm all --arm test --arm render --timings /tmp/gate-after.json``
and then ``uv run python scripts/gate_metrics.py --record-timings /tmp/gate-after.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

from blockference.gnn_runtime import resolve_gnn_runtime

if TYPE_CHECKING or __package__:
    from scripts.build_manuscript import RENDER_TARGETS
else:
    from build_manuscript import RENDER_TARGETS

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "activeblockference-gate/v1"

ARM_ORDER = (
    "lint",
    "types",
    "test",
    "test-full",
    "docs",
    "manuscript",
    "gnn",
    "smoke",
    "package",
    "render",
)
FAST_ARMS = ("lint", "types", "test", "docs")
RELEASE_ARMS = ("lint", "types", "test-full", "docs", "manuscript", "gnn", "smoke", "package")
ALIASES = {"fast": FAST_ARMS, "all": RELEASE_ARMS}

ARM_HELP = {
    "fast": "lint, types, fast tests, docs (default)",
    "all": "every release arm",
    "lint": "Ruff over blockference, tests, GRTs, scripts",
    "types": "mypy over blockference",
    "test": 'fast pytest selection (-m "not slow")',
    "test-full": "full pytest suite with the 90% coverage floor",
    "docs": "Markdown links/anchors and generated gate metrics",
    "manuscript": "manuscript variables, validation, build, and drift check",
    "gnn": "GNN pin/pointer check, specification drift, and pinned-parser conformance",
    "smoke": "pipeline, validation, and run JSON smoke checks",
    "package": "wheel build, isolated import, radCAD pipeline, and artifact validation",
    "render": "manuscript PDF render (Pandoc + XeLaTeX)",
}


def _run(
    command: list[str], *, cwd: Path = ROOT, capture: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run one gate command without re-synchronizing the prepared locked environment."""

    print("$", " ".join(command), flush=True)
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            check=True,
            text=True,
            capture_output=capture,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "UV_NO_SYNC": "1"},
            stdin=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        if capture:
            if exc.stdout:
                print(exc.stdout, end="", flush=True)
            if exc.stderr:
                print(exc.stderr, end="", file=sys.stderr, flush=True)
        raise


def _git_records(*args: str) -> list[bytes]:
    """Read NUL-delimited records without quoting or splitting unusual paths."""
    result = subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=ROOT, check=True, capture_output=True, stdin=subprocess.DEVNULL,
    )
    return result.stdout.split(b"\0")


def _figure_inventory_drift() -> set[str]:
    """Compare the validated registry with the committed tree, independent of the index."""
    registry = json.loads(
        (ROOT / "docs/manuscript/figure-registry.json").read_text(encoding="utf-8")
    )
    prefix = "docs/manuscript/figures/"
    required = {
        prefix + entry[kind] for entry in registry["figures"] for kind in ("svg", "png")
    }
    records = _git_records("ls-tree", "-r", "-z", "--name-only", "HEAD", "--", prefix)
    committed = {os.fsdecode(path) for path in records if path}
    return required ^ committed


def _changed_paths() -> set[str]:
    """Return changed and untracked paths, except rebuilt bytes of existing figures.

    ``docs/manuscript/figures/*.svg`` and ``*.png`` are regenerated by
    ``scripts/build_manuscript.py`` and both are written by the host toolchain:
    matplotlib changes glyph identifiers, text layout, coordinate formatting,
    and rasterizer output between releases, and the lock resolves different
    matplotlib versions for different Python versions. Their bytes therefore
    legitimately differ between the maintainer host and a runner. The committed
    figures keep structural checks (``build_manuscript.py --check``). New or
    removed figures still change the publication inventory and must be reported.
    """

    changed = set()
    for entry in _git_records(
        "status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all"
    ):
        if not entry:
            continue
        status, path = entry[:2], os.fsdecode(entry[3:])
        if (
            status in {b" M", b"M ", b"MM"}
            and path.startswith("docs/manuscript/figures/")
            and path.endswith((".svg", ".png"))
        ):
            continue
        changed.add(path)
    return changed


def _assert_json(command: list[str], *, cwd: Path = ROOT) -> None:
    """Run one command whose last output line must be a passing JSON verdict."""

    result = _run(command, cwd=cwd, capture=True)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"command emitted no JSON: {' '.join(command)}")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"command did not end in JSON: {lines[-1]!r}") from exc
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        raise ValueError(f"command returned a non-passing JSON verdict: {payload!r}")


def _pipeline_smoke(cli: list[str], config: Path, workdir: Path) -> list[list[str]]:
    """Exercise the same radCAD run and persisted artifacts from source and wheel."""

    output_root = workdir / "output"
    return [
        [
            *cli,
            "pipeline",
            "--config",
            str(config),
            "--output-root",
            str(output_root),
            "--run-name",
            "gate_smoke",
        ],
        [*cli, "validation", "--run-dir", str(output_root / "gate_smoke")],
    ]


def _plan(
    arm: str, *, workdir: Path, gnn_runtime: str | None
) -> list[list[str]] | None:
    """Return the commands for one arm, or ``None`` for a Python-driven arm."""

    if arm == "lint":
        return [["uv", "run", "ruff", "check", "blockference", "tests", "GRTs", "scripts"]]
    if arm == "types":
        return [["uv", "run", "mypy", "blockference"]]
    if arm == "test":
        return [["uv", "run", "pytest", "-m", "not slow"]]
    if arm == "test-full":
        return [
            [
                "uv",
                "run",
                "pytest",
                "--cov=blockference",
                # GRTs is a packaged console script with its own tests; leave it
                # outside the coverage gate and the gate stops measuring part of
                # what the wheel ships.
                "--cov=GRTs",
                "--cov-report=term",
                "--cov-report=xml",
                "--cov-fail-under=90",
            ]
        ]
    if arm == "docs":
        return [
            ["uv", "run", "python", "scripts/check_docs_links.py"],
            ["uv", "run", "python", "scripts/gate_metrics.py", "--check"],
        ]
    if arm == "manuscript":
        return [
            [
                "uv", "run", "python", "scripts/manuscript_variables.py", "--check",
                *(["--gnn-runtime", gnn_runtime] if gnn_runtime else []),
            ],
            ["uv", "run", "python", "scripts/validate_manuscript.py"],
            ["uv", "run", "python", "scripts/build_manuscript.py"],
            ["uv", "run", "python", "scripts/build_manuscript.py", "--check"],
        ]
    if arm == "gnn":
        commands = [["uv", "run", "python", "scripts/export_gnn_spec.py", "--check"]]
        # The validator owns both the deep parser verdict and the producer's
        # syntax/pointer check. Each runs in its own fully qualified external
        # lifetime; no direct ``-m gnn.importers`` path bypasses admission.
        validator = [
            "uv", "run", "python", "scripts/validate_gnn_spec.py", "--verify-tag-remote", "--json",
        ]
        if gnn_runtime:
            validator[-2:-2] = ["--gnn-runtime", gnn_runtime]
        commands.append(validator)
        return commands
    if arm == "smoke":
        cli = ["uv", "run", "blockference"]
        return [
            *_pipeline_smoke(cli, Path("configs/smoke.yml"), workdir),
            [
                "uv",
                "run",
                "blockference",
                "run",
                "--config",
                "configs/smoke.yml",
                "--output",
                str(workdir / "run.csv"),
            ],
        ]
    if arm == "render":
        return [["uv", "run", "python", "scripts/build_manuscript.py", "--render", "pdf"]]
    if arm == "package":
        return None
    raise ValueError(f"unknown arm {arm}")


def _package_smoke() -> list[list[str]]:
    """Build and exercise the wheel with only its declared runtime dependencies."""

    commands: list[list[str]] = []
    with tempfile.TemporaryDirectory(prefix="activeblockference-package-") as directory:
        wheel_dir = Path(directory) / "dist"
        commands.append(["uv", "build", "--wheel", "--out-dir", str(wheel_dir)])
        _run(commands[-1])
        wheels = [
            path for path in wheel_dir.glob("*.whl") if path.is_file() and not path.is_symlink()
        ]
        if len(wheels) != 1:
            raise ValueError(f"uv build must produce exactly one fresh wheel; found {len(wheels)}")
        constraints = Path(directory) / "constraints.txt"
        commands.append(
            [
                "uv", "export", "--locked", "--no-dev", "--no-emit-project", "--no-hashes",
                "--output-file", str(constraints),
            ]
        )
        _run(commands[-1], capture=True)
        venv = Path(directory) / "venv"
        commands.append(["uv", "venv", "--python", sys.executable, str(venv)])
        _run(commands[-1])
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        commands.append(
            [
                "uv", "pip", "install", "--python", str(python),
                "--constraint", str(constraints), str(wheels[0]),
            ]
        )
        _run(commands[-1])
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        package, version = project["name"], project["version"]
        commands.append(
            [
                str(python),
                "-I",
                "-c",
                "from importlib.metadata import version; "
                "from blockference import GridWorld, __version__; "
                f"assert __version__ == version({package!r}) == {version!r}; "
                "assert GridWorld(2, {'agent': (0, 0)}).current_state == {'agent': (0, 0)}",
            ]
        )
        _run(commands[-1], cwd=Path(directory))
        cli = [str(python), "-I", "-m", "blockference"]
        for command in _pipeline_smoke(cli, ROOT / "configs/smoke.yml", Path(directory)):
            commands.append(command)
            _assert_json(command, cwd=Path(directory))
    return commands


def _last_number(pattern: str, text: str) -> int | None:
    """Return the last integer matched by ``pattern`` in ``text``."""

    matches = re.findall(pattern, text)
    return int(matches[-1]) if matches else None


def _coverage_percent() -> float | None:
    """Return the line coverage recorded by the last ``test-full`` run."""

    path = ROOT / "coverage.xml"
    if not path.is_file():
        return None
    match = re.search(r'line-rate="([0-9.]+)"', path.read_text(encoding="utf-8"))
    return round(float(match.group(1)) * 100, 2) if match else None


def _selected(arms: list[str]) -> list[str]:
    """Expand aliases and return the selected arms in the canonical order."""

    expanded: set[str] = set()
    for arm in arms or ["fast"]:
        expanded.update(ALIASES.get(arm, (arm,)))
    unknown = sorted(expanded - set(ARM_ORDER))
    if unknown:
        raise ValueError("unknown arm(s): " + ", ".join(unknown))
    return [arm for arm in ARM_ORDER if arm in expanded]


def _render_artifact() -> dict[str, object]:
    """Identify the PDF bytes produced by the successful render command."""

    pdf = RENDER_TARGETS["pdf"]
    with pdf.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True,
        capture_output=True, stdin=subprocess.DEVNULL,
    ).stdout.strip()
    return {
        "path": pdf.relative_to(ROOT).as_posix(),
        "bytes": pdf.stat().st_size,
        "sha256": digest,
        "source_commit": commit,
    }


def _write_receipt(path: Path, receipt: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Execute the requested gate arms and optionally record their runtimes."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--arm",
        action="append",
        choices=[*ALIASES, *ARM_ORDER],
        help="arm to run; repeatable (default: fast)",
    )
    parser.add_argument("--list", action="store_true", help="list arms and their commands")
    parser.add_argument("--timings", type=Path, help="write a JSON runtime receipt")
    parser.add_argument("--json", action="store_true", help="print a JSON summary")
    parser.add_argument(
        "--gnn-runtime",
        help="interpreter with the pinned GNN distribution (default: $GNN_RUNTIME_PYTHON, "
        "else the GNN checkout's own .venv under $GNN_ROOT)",
    )
    args = parser.parse_args(argv)

    selected = _selected(args.arm or [])
    runtime_error = None
    try:
        gnn_runtime = resolve_gnn_runtime(args.gnn_runtime, required=False)
    except (OSError, ValueError) as exc:
        gnn_runtime, runtime_error = None, str(exc)
    if args.list:
        for arm in (*ALIASES, *ARM_ORDER):
            print(f"{arm:10s} {ARM_HELP[arm]}")
            if arm in ALIASES:
                continue
            plan = _plan(
                arm,
                workdir=Path("<temporary>"),
                gnn_runtime=gnn_runtime,
            )
            for command in plan or [["(python-driven arm)"]]:
                print("           $", " ".join(command))
        return 0

    receipt: dict[str, object] = {
        "schema": SCHEMA,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.platform(),
        "python": platform.python_version(),
    }
    arms_receipt: dict[str, dict[str, object]] = {}
    tests: dict[str, object] = {}
    failed = False
    with tempfile.TemporaryDirectory(prefix="activeblockference-gate-") as directory:
        workdir = Path(directory)
        for arm in selected:
            print(f"\n== {arm}: {ARM_HELP[arm]}", flush=True)
            started = time.perf_counter()
            commands: list[list[str]] = []
            try:
                if arm in {"gnn", "manuscript"} and (runtime_error or gnn_runtime is None):
                    raise ValueError(
                        "gnn validation not run: " + (
                            runtime_error or "select --gnn-runtime/GNN_RUNTIME_PYTHON or GNN_ROOT"
                        )
                    )
                if arm == "package":
                    commands = _package_smoke()
                else:
                    commands = (
                        _plan(
                            arm,
                            workdir=workdir,
                            gnn_runtime=gnn_runtime,
                        )
                        or []
                    )
                    before = _changed_paths() if arm == "manuscript" else None
                    for command in commands:
                        if arm == "smoke":
                            _assert_json(command)
                        elif arm in {"test", "test-full"}:
                            result = _run(command, capture=True)
                            print(result.stdout, flush=True)
                            if result.stderr:
                                print(result.stderr, file=sys.stderr, flush=True)
                            tests["passed"] = _last_number(r"(\d+) passed", result.stdout)
                            tests["skipped"] = _last_number(r"(\d+) skipped", result.stdout) or 0
                        else:
                            _run(command)
                    if before is not None:
                        new_changes = sorted(_changed_paths() - before)
                        if new_changes:
                            raise RuntimeError(
                                "generated files drifted during the manuscript arm: "
                                + ", ".join(new_changes)
                            )
                        figure_drift = _figure_inventory_drift()
                        if figure_drift:
                            raise RuntimeError(
                                "manuscript figure registry differs from HEAD: "
                                + ", ".join(sorted(figure_drift))
                            )
                    if arm == "test-full":
                        tests["coverage_percent"] = _coverage_percent()
                artifact = _render_artifact() if arm == "render" else None
            except (subprocess.CalledProcessError, FileNotFoundError, RuntimeError, ValueError) as exc:
                failed = True
                arms_receipt[arm] = {
                    "seconds": round(time.perf_counter() - started, 2),
                    "status": "failed",
                    "error": str(exc),
                    "commands": [" ".join(command) for command in commands],
                }
                print(f"{arm} failed: {exc}", file=sys.stderr, flush=True)
                break
            elapsed = time.perf_counter() - started
            arms_receipt[arm] = {
                "seconds": round(elapsed, 2),
                "status": "passed",
                "commands": [" ".join(command) for command in commands],
            }
            if artifact is not None:
                arms_receipt[arm]["artifact"] = artifact
            print(f"{arm} passed in {elapsed:.2f}s", flush=True)

    receipt["arms"] = arms_receipt
    if tests:
        receipt["tests"] = tests
    if args.timings:
        _write_receipt(args.timings, receipt)
    if args.json:
        print(json.dumps({"ok": not failed, "arms": arms_receipt}, sort_keys=True))
    if failed:
        print("release gate failed", file=sys.stderr)
        return 1
    print("fast gate passed" if selected == list(FAST_ARMS) else "release gate passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
