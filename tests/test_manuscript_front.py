"""Controls for the five introductory manuscript pages."""

import re
from math import log

import pytest


def test_scoring_panels_use_implemented_cost_and_action_sum():
    from blockference.maths import MIN_PROB
    from blockference.viz.manuscript import _examples

    data = _examples()
    assert data["score"] == pytest.approx([log(4 / 3) / 2, log(4 / 3)])
    assert data["wrong"] == pytest.approx([log(4 / 3) / 2 + log(2), log(4 / 3)])
    assert data["marginal"] == pytest.approx([0.55, 0.45])
    assert data["penalties"] == pytest.approx(
        [-2 * log(MIN_PROB), -log(MIN_PROB), 0, -log(MIN_PROB)]
    )


def test_plates_are_five_pages_and_leave_no_open_figures(tmp_path):
    import matplotlib.pyplot as plt

    from blockference.viz.manuscript import render_front

    before = plt.get_fignums()
    target = tmp_path / "front.pdf"
    assert render_front(target) == target
    assert len(re.findall(rb"/Type /Page\b", target.read_bytes())) == 5
    assert before == plt.get_fignums()
    with pytest.raises(ValueError):
        render_front(tmp_path / "bad.png")


def test_personal_byline_is_distinct_from_affiliation(tmp_path):
    from blockference.viz.manuscript import render_front

    target = render_front(tmp_path / "front.pdf", author="Ada Example", affiliation="Test Lab")
    pdf = target.read_bytes()
    assert b"/Author (Ada Example)" in pdf
    assert b"/Author (Test Lab)" not in pdf


def test_manuscript_byline_rejects_affiliation_as_second_author():
    from scripts.build_manuscript import _byline

    name = "Daniel Ari Friedman"
    institute = "Active Inference Institute"
    assert _byline({"authors": [{"name": name, "affiliation": institute}]}) == (name, institute)
    for invalid in (
        [],
        [{"name": name}],
        [{"name": institute, "affiliation": institute}],
        [{"name": name}, {"name": institute}],
    ):
        with pytest.raises(ValueError, match="author"):
            _byline({"authors": invalid})
