"""Build the ActiveBlockference manuscript and its publication figures.

The source manuscript follows the ordered-file convention used by the
repository template.  Labels are resolved locally so the checked-in source
does not depend on a particular Pandoc filter for numbering.  The optional
PDF/HTML renderers can consume ``docs/_build/manuscript/manuscript.md`` after this script
has composed the source files.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from blockference.config import load_manuscript_experiment
from blockference.manuscript_links import rebase_local_links
from blockference.viz.manuscript import render_front

if __package__:
    from scripts.validate_manuscript import figure_registry_errors
else:
    from validate_manuscript import figure_registry_errors

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "activeblockference-mpl")
)

MANUSCRIPT_DIR = REPO_ROOT / "docs" / "manuscript"
BUILD_DIR = REPO_ROOT / "docs" / "_build" / "manuscript"
FIGURE_DIR = MANUSCRIPT_DIR / "figures"
VARIABLES_PATH = REPO_ROOT / "docs" / "_generated" / "manuscript-variables.json"

TOKEN_RE = re.compile(r"\{\{(?P<key>[A-Za-z_][A-Za-z0-9_]*)\}\}")

LABEL_RE = re.compile(r"#(?P<kind>eq|def|prop|alg|fig|tbl|sec):(?P<label>[A-Za-z0-9_-]+)")
REF_RE = re.compile(r"\[@(?P<kind>eq|def|prop|alg|fig|tbl|sec):(?P<label>[A-Za-z0-9_-]+)\]")
NARRATIVE_REF_RE = re.compile(r"@(?P<kind>eq|def|prop|alg|fig|tbl|sec):(?P<label>[A-Za-z0-9_-]+)")
DIV_START_RE = re.compile(
    r"^::: (?P<kind>definition|proposition|algorithm|remark) \{#(?P<label>"
    r"(?:def|prop|alg|remark):[A-Za-z0-9_-]+)\}\s*$"
)
EQUATION_END_RE = re.compile(r"^\$\$ \{#(?P<label>eq:[A-Za-z0-9_-]+)\}\s*$")

KIND_NAMES = {
    "eq": "Equation",
    "def": "Definition",
    "prop": "Proposition",
    "alg": "Algorithm",
    "fig": "Figure",
    "tbl": "Table",
    "sec": "Section",
}


def _source_files() -> list[Path]:
    files = sorted(MANUSCRIPT_DIR.glob("[0-9][0-9]_*.md"))
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing manuscript source: " + ", ".join(map(str, missing)))
    return files


def _read_sources() -> list[tuple[Path, str]]:
    return [(path, path.read_text(encoding="utf-8")) for path in _source_files()]


def _collect_labels(sources: list[tuple[Path, str]]) -> dict[str, dict[str, int]]:
    counters: defaultdict[str, int] = defaultdict(int)
    labels: dict[str, dict[str, int]] = {}
    for path, text in sources:
        for match in LABEL_RE.finditer(text):
            kind = match.group("kind")
            label = f"{kind}:{match.group('label')}"
            if label in labels:
                raise ValueError(f"duplicate manuscript label {label} in {path}")
            counters[kind] += 1
            labels[label] = {"kind": kind, "number": counters[kind]}
    return labels


def _reference_text(kind: str, number: int, parenthetical: bool) -> str:
    name = KIND_NAMES[kind]
    return f"({name} {number})" if parenthetical else f"{name} {number}"


def _resolve_references(text: str, labels: dict[str, dict[str, int]]) -> str:
    def replace_parenthetical(match: re.Match[str]) -> str:
        key = f"{match.group('kind')}:{match.group('label')}"
        if key not in labels:
            raise ValueError(f"unresolved manuscript reference {key}")
        entry = labels[key]
        return _reference_text(entry["kind"], entry["number"], parenthetical=True)

    def replace_narrative(match: re.Match[str]) -> str:
        key = f"{match.group('kind')}:{match.group('label')}"
        if key not in labels:
            raise ValueError(f"unresolved manuscript reference {key}")
        entry = labels[key]
        return _reference_text(entry["kind"], entry["number"], parenthetical=False)

    text = REF_RE.sub(replace_parenthetical, text)
    return NARRATIVE_REF_RE.sub(replace_narrative, text)


def _resolve_formalism_divs(text: str, labels: dict[str, dict[str, int]]) -> str:
    lines = text.splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        match = DIV_START_RE.match(lines[index])
        if not match:
            output.append(lines[index])
            index += 1
            continue
        kind = {"definition": "def", "proposition": "prop", "algorithm": "alg", "remark": "remark"}[
            match.group("kind")
        ]
        label = match.group("label")
        if kind not in {"def", "prop", "alg"}:
            output.append(lines[index])
            index += 1
            continue
        if label not in labels:
            raise ValueError(f"unresolved formalism label {label}")
        body: list[str] = []
        index += 1
        while index < len(lines) and lines[index].strip() != ":::":
            body.append(lines[index])
            index += 1
        if index == len(lines):
            raise ValueError(f"unclosed formalism block {label}")
        number = labels[label]["number"]
        title = KIND_NAMES[kind]
        output.append(f"**{title} {number}.**")
        output.extend(body)
        output.append("")
        index += 1
    return "\n".join(output)


def _resolve_equations(text: str, labels: dict[str, dict[str, int]]) -> str:
    lines = text.splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        match = EQUATION_END_RE.match(lines[index])
        if not match:
            output.append(lines[index])
            index += 1
            continue
        label = match.group("label")
        if label not in labels:
            raise ValueError(f"unresolved equation label {label}")
        if not output or "$$" not in output:
            raise ValueError(f"equation label {label} is not attached to a display equation")
        number = labels[label]["number"]
        output.append(f"\\tag{{{number}}}\\label{{{label}}}\n$$")
        index += 1
    return "\n".join(output)


def _resolve_figure_and_table_captions(text: str, labels: dict[str, dict[str, int]]) -> str:
    lines = text.splitlines()
    output: list[str] = []
    image_re = re.compile(
        r"^(?P<prefix>!\[[^\]]*\]\([^)]*\))\{#(?P<label>fig:[A-Za-z0-9_-]+)(?P<attrs>[^}]*)\}$"
    )
    caption_re = re.compile(r"^: (?P<caption>.+) \{#(?P<label>tbl:[A-Za-z0-9_-]+\}\s*)$")
    for line in lines:
        image = image_re.match(line)
        if image:
            label = image.group("label")
            if label not in labels:
                raise ValueError(f"unresolved figure label {label}")
            prefix = image.group("prefix")
            output.append(prefix)
            continue
        caption = caption_re.match(line)
        if caption:
            label = caption.group("label").rstrip("}")
            if label not in labels:
                raise ValueError(f"unresolved table label {label}")
            output.append(f": {caption.group('caption')} {{#{label}}}")
            continue
        output.append(line)
    return "\n".join(output)


def _manuscript_variables() -> dict[str, str]:
    """Return the declared manuscript variables as substitution text.

    The values are produced by ``scripts/manuscript_variables.py`` from
    ``pyproject.toml``, the executable experiment configuration, the GNN pin,
    and the CI workflow rather than hand-copied prose values.
    """

    if not VARIABLES_PATH.is_file():
        raise FileNotFoundError(
            f"missing {VARIABLES_PATH.relative_to(REPO_ROOT)}; run "
            "scripts/manuscript_variables.py"
        )
    payload = json.loads(VARIABLES_PATH.read_text(encoding="utf-8"))
    return {
        key: str(value)
        for key, value in payload.items()
        if key not in {"schema", "sources"} and not isinstance(value, dict)
    }


def _substitute_variables(text: str, path: Path, values: dict[str, str]) -> str:
    """Replace ``{{token}}`` placeholders with declared variable values."""

    def replace(match: re.Match[str]) -> str:
        key = match.group("key")
        if key not in values:
            raise ValueError(f"undeclared manuscript variable {key} in {path.name}")
        return values[key]

    resolved = TOKEN_RE.sub(replace, text)
    leftover = TOKEN_RE.search(resolved)
    if leftover:
        raise ValueError(
            f"unresolved manuscript variable {leftover.group('key')} in {path.name}"
        )
    return resolved


def compose_manuscript(*, output_dir: Path | None = None) -> tuple[str, dict[str, dict[str, int]]]:
    variables = _manuscript_variables()
    destination = BUILD_DIR if output_dir is None else output_dir
    errors = figure_registry_errors(MANUSCRIPT_DIR, check_files=False)
    if errors:
        raise ValueError("; ".join(errors))
    registry = json.loads((MANUSCRIPT_DIR / "figure-registry.json").read_text(encoding="utf-8"))
    copied = {
        (FIGURE_DIR / entry[kind]).resolve(): destination / "figures" / entry[kind]
        for entry in registry["figures"] for kind in ("svg", "png")
    }
    for name in ("references.bib", "config.yaml"):
        resource = MANUSCRIPT_DIR / name
        if not resource.is_file():
            raise FileNotFoundError(f"missing manuscript resource: {resource}")
        copied[resource.resolve()] = destination / name
    sources = [
        (path, _substitute_variables(text, path, variables))
        for path, text in _read_sources()
    ]
    labels = _collect_labels(sources)
    sections: list[str] = [
        "<!-- Generated by scripts/build_manuscript.py; edit docs/manuscript/[0-9][0-9]_*.md. -->",
        "<!-- Formalism labels and cross-references are resolved deterministically. -->",
        "",
    ]
    for path, source in sources:
        source = rebase_local_links(
            source, source=path, output_dir=destination, copied=copied,
        )
        if path.name == "99_references.md":
            sections.append(source.strip())
            continue
        resolved = _resolve_formalism_divs(source, labels)
        resolved = _resolve_equations(resolved, labels)
        resolved = _resolve_references(resolved, labels)
        resolved = _resolve_figure_and_table_captions(resolved, labels)
        sections.append(f"<!-- source: {path.name} -->\n\n{resolved.strip()}")
    return "\n\n".join(sections) + "\n", labels


def _save_figure(fig: object, path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, format="svg", bbox_inches="tight")
        _normalise_svg(path)
        png_path = path.with_suffix(".png")
        fig.savefig(png_path, format="png", dpi=180, bbox_inches="tight")
        _normalise_png(png_path)
    finally:
        plt.close(fig)


def _normalise_png(path: Path) -> None:
    """Drop toolchain-version metadata chunks from a generated PNG.

    matplotlib records its own version in a ``tEXt`` chunk, which would make
    the committed bytes depend on the writer version rather than on the figure.
    Ancillary text and timestamp chunks are removed; image chunks are copied
    verbatim with their original CRCs.
    """

    import struct

    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    dropped = {b"tEXt", b"zTXt", b"iTXt", b"tIME"}
    kept = [data[:8]]
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk = data[offset : offset + 12 + length]
        if chunk[4:8] not in dropped:
            kept.append(chunk)
        offset += 12 + length
    path.write_bytes(b"".join(kept))


def _normalise_svg(path: Path) -> None:
    """Remove process, build-date, and writer-version metadata from a generated SVG.

    The result is byte-stable for one matplotlib version, which the test suite
    asserts, but it is not byte-stable across matplotlib versions: the writer
    also changes glyph identifiers, text layout, and coordinate formatting
    between releases. Committed SVGs are therefore verified structurally
    (:func:`svg_structure_failures`) instead of byte-for-byte.
    """

    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r"<dc:date>[^<]+</dc:date>",
        "<dc:date>1970-01-01T00:00:00</dc:date>",
        text,
    )
    # matplotlib writes its own version into the Dublin Core title, which would
    # make the committed bytes depend on the writer version rather than on the
    # figure (the lock resolves different versions for different Python
    # versions, so CI would drift on every toolchain update).
    text = re.sub(
        r"<dc:title>Matplotlib v[^<]+</dc:title>",
        "<dc:title>matplotlib, https://matplotlib.org/</dc:title>",
        text,
    )
    dynamic_id = re.compile(r"(?:p|m)[0-9a-f]{10}|C\d+_\d+_[0-9a-f]{10}")
    replacements: dict[str, str] = {}

    def replace_id(match: re.Match[str]) -> str:
        value = match.group(0)
        if value not in replacements:
            replacements[value] = f"generated_{len(replacements) + 1}"
        return replacements[value]

    text = dynamic_id.sub(replace_id, text)
    lines = text.splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def _box(ax, x: float, y: float, width: float, height: float, label: str, color: str) -> None:
    from matplotlib.patches import FancyBboxPatch

    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=color,
        edgecolor="#243447",
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=9, wrap=True)


def build_figures(output_dir: Path = FIGURE_DIR) -> list[Path]:
    """Generate the manuscript figures from the current implementation."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    metadata = yaml.safe_load((MANUSCRIPT_DIR / "config.yaml").read_text(encoding="utf-8"))
    _selected, cfg = load_manuscript_experiment(REPO_ROOT, metadata)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    nodes = [
        (0.02, "observe", "#dbeafe"),
        (0.21, "infer q(s)", "#dcfce7"),
        (0.40, "evaluate G(π)", "#fef3c7"),
        (0.59, "sample u", "#fce7f3"),
        (0.78, "propagate B", "#ede9fe"),
    ]
    for x, label, color in nodes:
        _box(ax, x, 0.38, 0.15, 0.25, label, color)
    for (x, _, _), (next_x, _, _) in zip(nodes, nodes[1:], strict=False):
        ax.add_patch(
            FancyArrowPatch(
                (x + 0.15, 0.505),
                (next_x, 0.505),
                arrowstyle="->",
                mutation_scale=15,
                linewidth=1.4,
            )
        )
    ax.add_patch(
        FancyArrowPatch(
            (0.855, 0.38),
            (0.095, 0.38),
            connectionstyle="arc3,rad=0.35",
            arrowstyle="->",
            mutation_scale=15,
            linewidth=1.2,
            color="#475569",
        )
    )
    ax.text(
        0.50,
        0.03,
        "the persisted trajectory records every state, posterior, EFE vector, and sampled action",
        ha="center",
        fontsize=9,
        color="#334155",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    path = output_dir / "fig1_active_inference_loop.svg"
    _save_figure(fig, path)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.grid(True, color="#94a3b8", linewidth=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.add_patch(Rectangle((0.5, 0.5), 1, 1, facecolor="#e2e8f0", edgecolor="none", alpha=0.8))
    ax.annotate(
        "A → (1, 1)",
        xy=(1, 1),
        xytext=(0, 0),
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 2},
        color="#1d4ed8",
        fontsize=10,
        ha="center",
    )
    ax.annotate(
        "B → (1, 1)",
        xy=(1, 1),
        xytext=(2, 2),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 2},
        color="#b91c1c",
        fontsize=10,
        ha="center",
    )
    ax.scatter(
        [0, 2], [0, 2], s=160, c=["#2563eb", "#dc2626"], edgecolor="white", linewidth=1.5, zorder=5
    )
    ax.text(0, 0, "A", color="white", ha="center", va="center", weight="bold", zorder=6)
    ax.text(2, 2, "B", color="white", ha="center", va="center", weight="bold", zorder=6)
    ax.set_title("Simultaneous collision resolution")
    path = output_dir / "fig2_collision_resolution.svg"
    _save_figure(fig, path)
    paths.append(path)

    from blockference.simulations.grid_sim import run_experiment
    from blockference.viz._common import (
        extract_agent_positions,
        extract_efe_history,
        extract_history_steps,
    )

    frame = run_experiment(cfg)


    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    try:
        for (run, agent_id), positions in extract_agent_positions(frame).items():
            ys, xs = zip(*positions, strict=True)
            axes[0].plot(xs, ys, "-o", label=f"run {run} / agent {agent_id}")
        border = cfg.grid.dimension - 1
        axes[0].set_xlim(-0.25, border + 0.25)
        axes[0].set_ylim(border + 0.25, -0.25)
        axes[0].set_xticks(range(cfg.grid.dimension))
        axes[0].set_yticks(range(cfg.grid.dimension))
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title("Seeded paths")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        axes[0].legend()
        steps = extract_history_steps(frame, "efe")
        for key, history in extract_efe_history(frame).items():
            axes[1].plot(
                [time for time, _substep in steps[key]], [float(vector.min()) for vector in history],
                "-o", label=f"run {key[0]} / agent {key[1]}",
            )
        axes[1].set_title("Persisted policy EFE")
        axes[1].set_xlabel("timestep")
        axes[1].set_ylabel("min G(π) (nats)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        path = output_dir / "fig3_seeded_run.svg"
        _save_figure(fig, path)
        paths.append(path)
    finally:
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    labels = [
        (0.02, "config", "#dbeafe"),
        (0.21, "simulation", "#dcfce7"),
        (0.40, "CSV + JSON + NPZ", "#fef3c7"),
        (0.59, "PNG + GIF", "#fce7f3"),
        (0.78, "aggregate\nvalidation", "#ede9fe"),
    ]
    for x, label, color in labels:
        _box(ax, x, 0.40, 0.15, 0.22, label, color)
    for (x, _, _), (next_x, _, _) in zip(labels, labels[1:], strict=False):
        ax.add_patch(
            FancyArrowPatch(
                (x + 0.15, 0.51), (next_x, 0.51), arrowstyle="->", mutation_scale=15, linewidth=1.4
            )
        )
    ax.text(
        0.50,
        0.12,
        "A release is valid only when the trajectory, model, diagnostics, artefacts, and renders agree",
        ha="center",
        fontsize=9,
        color="#334155",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    path = output_dir / "fig4_release_contract.svg"
    _save_figure(fig, path)
    paths.append(path)
    errors = figure_registry_errors(MANUSCRIPT_DIR, output_dir)
    if errors:
        raise ValueError("; ".join(errors))
    return paths


def _write_outputs(compiled: str) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    output = BUILD_DIR / "manuscript.md"
    output.write_text(compiled, encoding="utf-8")
    build_figures_dir = BUILD_DIR / "figures"
    build_figures_dir.mkdir(parents=True, exist_ok=True)
    for figure in FIGURE_DIR.glob("*.svg"):
        shutil.copy2(figure, build_figures_dir / figure.name)
    for figure in FIGURE_DIR.glob("*.png"):
        shutil.copy2(figure, build_figures_dir / figure.name)
    for name in ("references.bib", "config.yaml"):
        shutil.copy2(MANUSCRIPT_DIR / name, BUILD_DIR / name)
    return output


def png_structure_failures(path: Path) -> list[str]:
    """Return structural problems with a committed PNG figure, if any.

    Rasterized bytes are produced by the host toolchain, so a PNG is checked by
    structure rather than by byte equality: signature, a leading ``IHDR`` chunk,
    a plausible canvas, 8-bit samples, and RGB/RGBA colour. The SVG companion is
    checked structurally for the same reason; see :func:`svg_structure_failures`.
    """

    import struct

    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return [f"{path.name} is not a PNG with a leading IHDR chunk"]
    width, height, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    failures: list[str] = []
    if not (1 <= width <= 10000 and 1 <= height <= 10000):
        failures.append(f"{path.name} has an implausible canvas {width}x{height}")
    if bit_depth != 8:
        failures.append(f"{path.name} has bit depth {bit_depth}, expected 8")
    if color_type not in (2, 6):
        failures.append(f"{path.name} has colour type {color_type}, expected RGB or RGBA")
    return failures


def svg_structure_failures(path: Path) -> list[str]:
    """Return structural problems with a committed SVG figure, if any.

    Vector bytes are written by the host's matplotlib version, and the lock
    resolves different matplotlib versions for different Python versions, so an
    SVG is checked by structure rather than by byte equality: a well-formed
    document, a positive ``viewBox``, a Dublin Core title that records no
    toolchain version, and text drawn as glyph outlines so the figure does not
    depend on host fonts.
    """

    import xml.etree.ElementTree as ET

    svg_namespace = "{http://www.w3.org/2000/svg}"
    dc_title = "{http://purl.org/dc/elements/1.1/}title"
    text = path.read_text(encoding="utf-8")
    if not text.startswith("<?xml") or "<svg" not in text:
        return [f"{path.name} is not an SVG document"]
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return [f"{path.name} is not well-formed XML: {exc}"]

    failures: list[str] = []
    try:
        _, _, width, height = (float(value) for value in (root.get("viewBox") or "").split())
    except ValueError:
        failures.append(f"{path.name} has no usable viewBox {root.get('viewBox')!r}")
    else:
        if width <= 0 or height <= 0:
            failures.append(f"{path.name} has a non-positive viewBox {width}x{height}")

    title = next((element.text or "" for element in root.iter(dc_title)), None)
    if title is None or not title.strip():
        failures.append(f"{path.name} has no non-empty Dublin Core title")
    elif re.search(r"\d+\.\d+", title):
        failures.append(f"{path.name} records a toolchain version in its title: {title!r}")

    if next(iter(root.iter(f"{svg_namespace}text")), None) is not None:
        failures.append(f"{path.name} uses <text> elements; figures must draw text as paths")
    if next(iter(root.iter(f"{svg_namespace}use")), None) is None:
        failures.append(f"{path.name} draws no glyph outlines")
    return failures


def _check_figures_against_committed() -> list[str]:
    """Return committed figure problems against a fresh, content-identical build.

    Regenerates the figures into a temporary directory. Every committed figure
    must still be produced by that build and every fresh figure must be
    committed; each committed artefact is then checked structurally, because
    both SVG and PNG bytes depend on the host toolchain. matplotlib changes
    glyph identifiers, text layout, coordinate formatting, and rasterizer
    output between releases, and the lock resolves different matplotlib
    versions for different Python versions, so byte equality only holds inside
    one toolchain and is asserted there by ``tests/test_publication.py``. See
    ``docs/manuscript/README.md``.
    """
    import tempfile
    from pathlib import Path

    drift: list[str] = []
    with tempfile.TemporaryDirectory(prefix="activeblockference-figcheck-") as directory:
        build_figures(Path(directory))
        produced = {path.name for path in Path(directory).iterdir() if path.is_file()}
        committed = {
            path.name: path for path in sorted(FIGURE_DIR.iterdir()) if path.is_file()
        }
        for name in sorted(produced - committed.keys()):
            drift.append(f"{name} (generated but not committed)")
        for name, path in committed.items():
            if name not in produced:
                drift.append(f"{name} (missing from a fresh build)")
            elif path.suffix == ".svg":
                drift.extend(svg_structure_failures(path))
            elif path.suffix == ".png":
                drift.extend(png_structure_failures(path))
    return drift


RENDER_TARGETS = {
    "pdf": BUILD_DIR / "activeblockference.pdf",
    "html": BUILD_DIR / "manuscript.html",
}


def _byline(metadata: dict) -> tuple[str, str]:
    """Read this paper's one personal byline without silently dropping another author."""
    authors = metadata.get("authors")
    if not isinstance(authors, list) or len(authors) != 1 or not isinstance(authors[0], dict):
        raise ValueError("manuscript config must declare one author with an affiliation")
    name = authors[0].get("name")
    affiliation = authors[0].get("affiliation")
    if not isinstance(name, str) or not isinstance(affiliation, str):
        raise ValueError("manuscript author and affiliation must be text")
    name, affiliation = name.strip(), affiliation.strip()
    if not name or not affiliation or name.casefold() == affiliation.casefold():
        raise ValueError("manuscript author and affiliation must be distinct and nonempty")
    return name, affiliation


def render_manuscript(compiled: Path, fmt: str, output: Path | None = None) -> Path:
    """Render the composed manuscript with Pandoc.

    This is the authoritative render path: the source is the composed
    ``manuscript.md`` plus its copied figures, bibliography, and metadata file.
    ``pdf`` requires XeLaTeX (or pdfLaTeX); ``html`` uses Pandoc's standalone
    writer. A missing tool or a failed renderer is an explicit failure, never a
    skipped success.
    """

    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise FileNotFoundError("pandoc is required to render the manuscript")
    target = output or RENDER_TARGETS[fmt]
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = compiled.parent / "config.yaml"
    command = [
        pandoc,
        str(compiled),
        "--from",
        "markdown+tex_math_dollars",
        "--standalone",
        "--citeproc",
        "--bibliography",
        str(compiled.parent / "references.bib"),
        "--metadata-file",
        str(metadata_path),
        "--resource-path",
        str(compiled.parent),
        "-o",
        str(target),
    ]
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    paper = metadata.get("paper") if isinstance(metadata, dict) else None
    title = paper.get("title") if isinstance(paper, dict) else None
    if not isinstance(title, str) or not title.strip():
        raise ValueError("manuscript config must declare a nonempty paper.title")
    author, affiliation = _byline(metadata)
    command += ["--metadata", f"author={author}"]
    if fmt == "pdf":
        engine = shutil.which("xelatex") or shutil.which("pdflatex")
        if engine is None:
            raise FileNotFoundError("XeLaTeX or pdfLaTeX is required to render the PDF")
        # Pandoc uses title-meta for PDF metadata without emitting a title page.
        command += ["--metadata", f"title-meta={title.strip()}", "--pdf-engine", engine]
    with tempfile.TemporaryDirectory(prefix="grid-paper-") as folder:
        if fmt == "pdf":
            front = render_front(
                Path(folder) / "preface.pdf", author=author, affiliation=affiliation
            )
            prologue = Path(folder) / "preface.tex"
            prologue.write_text(
                r"\includepdf[pages=-]{\detokenize{" + front.as_posix() + "}}\n",
                encoding="utf-8",
            )
            header = Path(folder) / "packages.tex"
            header.write_text(r"\usepackage{pdfpages}", encoding="utf-8")
            command += ["--include-in-header", str(header), "--include-before-body", str(prologue)]
        else:
            # Pandoc keeps the plain author above for indexing. Its HTML template
            # renders the escaped display variable directly below the title.
            byline = (
                f'{html.escape(author)}<br><em class="affiliation">'
                f"{html.escape(affiliation)}</em>"
            )
            command += ["--metadata", f"title={title.strip()}", "--variable", f"author={byline}"]
        print("$", " ".join(command), flush=True)
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    if not target.is_file() or target.stat().st_size == 0:
        raise ValueError(f"renderer produced no usable output at {target}")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate source and existing publication assets without writing",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="compose the manuscript without regenerating figures",
    )
    parser.add_argument(
        "--render",
        choices=["none", "pdf", "html"],
        default="none",
        help="render the composed manuscript with Pandoc after building",
    )
    parser.add_argument("--output", type=Path, help="render target (default: docs/_build)")
    args = parser.parse_args(argv)
    if args.check and args.render != "none":
        parser.error("--check cannot be combined with --render")
    try:
        compiled, labels = compose_manuscript()
        if not args.check:
            if not args.no_figures:
                build_figures()
            else:
                registry_errors = figure_registry_errors(MANUSCRIPT_DIR, FIGURE_DIR)
                if registry_errors:
                    raise ValueError("; ".join(registry_errors))
            output = _write_outputs(compiled)
            print(f"wrote {output}")
            if args.render != "none":
                rendered = render_manuscript(output, args.render, args.output)
                print(f"rendered {rendered}")
        else:
            registry_errors = figure_registry_errors(MANUSCRIPT_DIR, FIGURE_DIR)
            if registry_errors:
                raise ValueError("; ".join(registry_errors))
            if not (BUILD_DIR / "manuscript.md").is_file():
                raise FileNotFoundError(
                    f"missing composed manuscript: {BUILD_DIR / 'manuscript.md'}"
                )
            if (BUILD_DIR / "manuscript.md").read_text(encoding="utf-8") != compiled:
                raise ValueError(
                    "composed manuscript is out of date; run scripts/build_manuscript.py"
                )
            figure_drift = _check_figures_against_committed()
            if figure_drift:
                raise ValueError(
                    "committed figures drift from a fresh build: " + ", ".join(figure_drift)
                )
            print(f"manuscript check passed ({len(labels)} numbered labels)")
        return 0
    except (FileNotFoundError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"manuscript build failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
