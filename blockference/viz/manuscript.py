"""Visual preface for the grid paper, computed from the scoring primitives."""

from __future__ import annotations

from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from blockference.maths import MIN_PROB
from blockference.utils.utils import calculate_G_policies, compute_prob_actions

__all__ = ["render_front"]

_INK = "#141414"
_RED = "#B3211D"


def _examples():
    identity = np.eye(2)
    collapse = np.array([[1.0, 1.0], [0.0, 0.0]])
    q = np.array([0.5, 0.5])
    score = calculate_G_policies(
        identity,
        np.stack([identity, collapse], axis=2),
        np.array([0.75, 0.25]),
        q,
        [np.array([[0]]), np.array([[1]])],
    )
    plans = [np.array([[a], [b]]) for a in range(2) for b in range(2)]
    posterior = np.array([0.30, 0.25, 0.40, 0.05])
    penalties = calculate_G_policies(
        identity,
        np.stack([identity, identity[::-1]], axis=2),
        np.array([0.0, 1.0]),
        np.array([1.0, 0.0]),
        plans,
    )
    return dict(
        score=score,
        wrong=score + [log(2), 0],
        posterior=posterior,
        marginal=compute_prob_actions([0, 1], plans, posterior),
        penalties=penalties,
    )


def _draw(ax, page, data, author, affiliation):
    from matplotlib.patches import Circle

    ax.set(xlim=(0, 612), ylim=(792, 0))
    ax.set_axis_off()

    def text(
        x, y, value, size=12, *, accent=False, bold=False, anchor="left", family="DejaVu Sans"
    ):
        ax.text(
            x,
            y,
            value,
            ha=anchor,
            va="center",
            fontsize=size,
            family=family,
            fontweight="bold" if bold else "normal",
            linespacing=1.55,
            color=_RED if accent else _INK,
        )

    def line(x, y, x2, y2, accent=False, width=1):
        ax.plot([x, x2], [y, y2], lw=width, color=_RED if accent else _INK, solid_capstyle="butt")

    def bar(y, label, x, maximum, accent=False):
        text(48, y, label, 12)
        line(204, y, 488, y, width=0.45)
        if x:
            line(204, y, 204 + 284 * x / maximum, y, accent, 13)
        text(561, y, f"{x:.3f}", 12, bold=True, anchor="right", accent=accent)

    if author:
        text(48, 30, author, 11, bold=True)
        text(48, 46, affiliation, 9)
    text(
        564,
        42,
        ("METHODS PAPER" if page == 0 else f"GRAPHICAL ABSTRACT    {page} / 4"),
        10,
        anchor="right",
    )
    line(48, 61, 564, 61)
    line(48, 724, 564, 724)
    text(48, 748, "ActiveBlockference", 10, bold=True)
    text(
        564,
        748,
        [
            "Discrete active inference",
            "Observation model",
            "Policy evaluation",
            "Numerical support",
            "Action selection",
        ][page],
        10,
        anchor="right",
    )
    if page == 0:
        text(48, 119, "ActiveBlockference", 43, bold=True)
        text(
            48,
            182,
            "Strict discrete active inference\non deterministic grid worlds",
            22,
            family="DejaVu Serif",
        )
        # A boundary-clamped path, with horizontal x and downward y.
        for i in range(4):
            line(51 + i * 99, 267, 51 + i * 99, 564, width=0.6)
            line(51, 267 + i * 99, 348, 267 + i * 99, width=0.6)
        for x, y in [
            (100.5, 316.5),
            (199.5, 316.5),
            (298.5, 316.5),
            (298.5, 415.5),
            (298.5, 514.5),
        ]:
            ax.add_patch(Circle((x, y), 7, facecolor=_RED))
        line(100.5, 316.5, 298.5, 316.5, True, 4)
        line(298.5, 316.5, 298.5, 514.5, True, 4)
        ax.add_patch(Circle((298.5, 514.5), 16, fill=False, edgecolor=_RED, lw=2))
        text(100, 292, "START", 9, bold=True, anchor="center")
        text(299, 545, "TARGET", 9, bold=True, anchor="center")
        text(385, 283, "ONE PATH", 11, bold=True, accent=True)
        text(385, 350, "Right, right,\ndown, down.", 17, family="DejaVu Serif")
        text(385, 473, "A sequence of four\ncontrols moves the\nagent from (0, 0)\nto (2, 2).", 12)
        text(
            48,
            639,
            "How does a model turn an observation into a movement?\nThe next four pages follow the sensor, the score, the cost of\nmissing a target and the probability of the first action.",
            13,
        )
        return
    titles = [
        "",
        "What does the sensor reveal?",
        "Which control costs less?",
        "How costly is a missed target?",
        "Which movement comes first?",
    ]
    text(48, 112, titles[page], 26, bold=True)
    if page == 1:
        text(
            48,
            176,
            "Imagine two equally likely locations. The sensor reports the\nlocation without error. Before the reading, either is possible.",
            13,
        )
        for k, label in enumerate(("LOCATION", "REPORT")):
            text(145 + 322 * k, 253, label, 11, anchor="center", bold=True)
        for k in range(2):
            y = 321 + 105 * k
            for x in (145, 467):
                ax.add_patch(Circle((x, y), 28, facecolor="white", edgecolor=_INK, lw=1.4))
                text(x, y, str(k), 21, anchor="center", bold=True)
            ax.annotate(
                "",
                xy=(434, y),
                xytext=(178, y),
                arrowprops=dict(arrowstyle="-|>", lw=2, color=_RED),
            )
            text(306, y - 16, "probability 1", 11, anchor="center", accent=True)
        text(48, 532, "Predictive entropy", 13, bold=True)
        text(340, 532, "Sensor ambiguity", 13, bold=True)
        text(48, 580, f"{log(2):.3f} nats", 26, accent=True)
        text(340, 580, "0 nats", 26, accent=True)
        text(
            48,
            664,
            "The report is uncertain before the location is known. Given\nthe location, only one report is possible. The scoring code\naverages this conditional entropy over possible locations.",
            12,
        )
    if page == 2:
        text(
            48,
            177,
            "Start with equal mass on two states. Prefer the first outcome\nwith probability ¾. The sensor reveals the state exactly.",
            13,
        )
        for i, (key, label) in enumerate(
            (
                ("score", "Risk plus sensor ambiguity"),
                ("wrong", "Substitute predictive entropy for ambiguity"),
            )
        ):
            y = 260 + 178 * i
            text(48, y, label, 14, bold=True)
            for j, name in enumerate(("Keep the belief", "Move both to first")):
                bar(y + 55 + j * 46, name, data[key][j], 1, j == np.argmin(data[key]))
        text(48, 608, "RED INDICATES THE LOWER COST    /    NATS", 10, bold=True, accent=True)
        text(
            48,
            664,
            "Adding log 2 to the first control reverses the ranking. This\ntwo-state diagnostic uses a soft preference to isolate the\nentropy choice. The grid task uses a point preference.",
            12,
        )
    if page == 3:
        text(
            48,
            181,
            "Start in state 0. The target is state 1. Stay keeps the current\nstate and flip switches states. Score after each movement.",
            13,
        )
        text(48, 252, "TWO MOVEMENTS", 10, bold=True)
        text(564, 252, "COST IN NATS", 10, bold=True, anchor="right")
        for i, label in enumerate(("Stay, stay", "Stay, flip", "Flip, stay", "Flip, flip")):
            bar(310 + 58 * i, label, data["penalties"][i], -2 * log(MIN_PROB), i == 2)
        text(48, 565, f"One miss costs {-log(MIN_PROB):.3f} nats.", 21, bold=True, accent=True)
        text(
            48,
            639,
            f"Exact KL would be infinite for a certain miss. The numerical\nlogarithm floors its input at {MIN_PROB:g}. Flip then stay reaches the\ntarget on the first step and stays there, with zero cost.",
            12,
        )
    if page == 4:
        text(
            48,
            180,
            "Suppose four two-step plans have the probabilities below.\nEach plan begins with one of two actions, A or B.",
            13,
        )
        text(48, 241, "COMPLETE PLAN", 10, bold=True)
        for i, label in enumerate(("AA", "AB", "BA", "BB")):
            bar(284 + i * 41, label, data["posterior"][i], 0.60, i == 2)
        text(48, 482, "FIRST ACTION", 10, bold=True)
        for i, label in enumerate(("A  =  AA + AB", "B  =  BA + BB")):
            bar(527 + i * 43, label, data["marginal"][i], 0.60, i == 0)
        text(
            48,
            660,
            "The most likely plan begins with B. Plans beginning with A\ncarry more mass together. The sampler uses the summed\nprobabilities, so either movement can occur.",
            12,
        )


def render_front(target: Path, *, author: str = "", affiliation: str = "") -> Path:
    """Write a vector cover and four diagnostic plates as one five-page PDF."""
    if target.suffix.lower() != ".pdf":
        raise ValueError("The manuscript preface requires a PDF target")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    target.parent.mkdir(parents=True, exist_ok=True)
    data = _examples()
    with TemporaryDirectory(dir=target.parent) as folder:
        path = Path(folder) / target.name
        with (
            matplotlib.rc_context({"pdf.fonttype": 42}),
            PdfPages(path, metadata={"CreationDate": None, "Author": author or None}) as pdf,
        ):
            for page in range(5):
                fig = plt.figure(figsize=(8.5, 11), facecolor="white")
                try:
                    _draw(fig.add_axes((0, 0, 1, 1)), page, data, author, affiliation)
                    pdf.savefig(fig)
                finally:
                    plt.close(fig)
        path.replace(target)
    return target
