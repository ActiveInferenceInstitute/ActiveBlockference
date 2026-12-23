"""Path-safety and reuse guards for the canonical run layout.

Experiment output trees are built from a user-supplied run name, so the
``RunPaths`` constructor is a filesystem boundary: it must refuse anything
that could escape the output root, and ``ensure`` must not silently reuse a
directory that already holds artifacts.
"""

import re

import pytest

from blockference.io.layout import RunPaths, build_run_paths


def test_defaults_place_one_run_under_output():
    paths = build_run_paths()
    assert paths.root == paths.run_dir.parent
    assert paths.run_name == "run"
    assert paths.run_dir == paths.root / "run"


@pytest.mark.parametrize(
    "name",
    ["", "   ", ".", "..", "a/b", "a\\b", "/absolute", "\x00", "bad\nname"],
)
def test_run_name_must_be_one_printable_component(name):
    with pytest.raises(ValueError):
        build_run_paths("output", name)


def test_output_root_may_not_traverse_upwards():
    with pytest.raises(ValueError, match="traversal"):
        build_run_paths("../elsewhere", "run")


def test_timestamped_names_keep_the_base_and_are_unique_in_shape():
    paths = build_run_paths("output", "trial", timestamped=True)
    assert re.fullmatch(r"trial-\d{8}T\d{6}Z", paths.run_name), paths.run_name


def test_every_artefact_stays_inside_the_run_directory(tmp_path):
    paths = build_run_paths(tmp_path, "run")
    artefacts = [
        getattr(paths, attribute)
        for attribute in (
            "config_path",
            "trajectory_csv",
            "trajectory_parquet",
            "summary_json",
            "validation_report",
            "manifest_json",
            "run_log",
            "matrices_json",
            "matrices_npz",
            "per_step_csv",
            "per_step_parquet",
            "policies_json",
        )
    ]
    for artefact in artefacts:
        assert paths.run_dir in artefact.parents


def test_documented_locations(tmp_path):
    paths = build_run_paths(tmp_path, "run")
    assert paths.config_path == paths.run_dir / "config.yml"
    assert paths.trajectory_csv == paths.run_dir / "data" / "trajectory.csv"
    assert paths.summary_json == paths.run_dir / "data" / "summary.json"
    assert paths.manifest_json == paths.run_dir / "manifest.json"
    assert paths.run_log == paths.run_dir / "run.log"


def test_ensure_creates_the_tree(tmp_path):
    paths = build_run_paths(tmp_path, "run")
    paths.ensure()
    for directory in (paths.run_dir, paths.data_dir, paths.viz_dir, paths.animations_dir):
        assert directory.is_dir()


def test_reuse_after_a_prepared_run_requires_opt_in(tmp_path):
    paths = build_run_paths(tmp_path, "run").ensure()
    # The run now holds its own subdirectories, so it is no longer empty.
    with pytest.raises(FileExistsError):
        paths.ensure()
    paths.ensure(allow_existing=True)


def test_an_existing_empty_run_directory_is_reusable(tmp_path):
    paths = build_run_paths(tmp_path, "run")
    paths.run_dir.mkdir()
    paths.ensure()


def test_ensure_refuses_a_directory_that_already_holds_artifacts(tmp_path):
    paths = build_run_paths(tmp_path, "run").ensure()
    paths.summary_json.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        paths.ensure()
    paths.ensure(allow_existing=True)


def test_require_tree_fails_before_creation_and_passes_after(tmp_path):
    paths = build_run_paths(tmp_path, "run")
    with pytest.raises(FileNotFoundError):
        paths.require_tree()
    paths.ensure()
    assert paths.require_tree() is paths


def test_direct_construction_applies_the_same_name_guard(tmp_path):
    with pytest.raises(ValueError):
        RunPaths(root=tmp_path, run_name="../escape")
