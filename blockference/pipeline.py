"""End-to-end run pipeline for ActiveBlockference experiments.

Composable stages — each stage is a small pure(ish) function so that
callers can mix-and-match (e.g. run only the viz stage on an existing
trajectory CSV, only the validation stage in CI, or replace the simulate
stage with a custom radCAD/cadCAD harness).

Stages
------

* :func:`simulate`               run radCAD/cadCAD and return the result frame
* :func:`persist`                write trajectory, summary, generative model
                                 (JSON + NPZ), policies, per-step records
* :func:`render_visualisations`  produce PNGs + GIF
* :func:`validate`               run schema + math + artefact validation

The convenience entry point :func:`run_pipeline` glues all four stages
together; tests / notebooks may call any subset directly.

Artefacts emitted
-----------------

* ``config.yml``                          — the config that produced this run
* ``data/trajectory.csv``                 — radCAD/cadCAD result frame
* ``data/trajectory.parquet``             — same, parquet (when pyarrow available)
* ``data/summary.json``                   — n_agents, final positions, …
* ``data/generative_model.json``          — A/B/C/D/E for every agent (JSON)
* ``data/generative_model.npz``           — A/B/C/D/E for every agent (binary)
* ``data/per_step.csv`` / ``.parquet``    — per-(agent, t) EFE / qs / Q_pi / P_u / action
* ``data/policies.json``                  — enumerated policy set
* ``viz/*.png`` and ``animations/trajectory.gif``
* ``manifest.json``                        — hashes and sizes for stable artifacts
* ``run.log``                             — structured logs from this run
* ``validation_report.json``              — schema + math + artefact validation
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd

from blockference.config import ExperimentConfig, OutputConfig, load_experiment_config
from blockference.io import (
    RunPaths,
    ValidationReport,
    build_run_paths,
    persist_config,
    persist_dataframe,
    persist_generative_model,
    persist_generative_model_npz,
    persist_manifest,
    persist_per_step_records,
    persist_policies,
    persist_summary,
    validate_generative_model,
    validate_per_step_records,
    validate_run_outputs,
    validate_trajectory_dataframe,
)
from blockference.logging_setup import configure_run_logging, get_logger, remove_handler
from blockference.viz import (
    animate_trajectory,
    plot_action_distribution,
    plot_belief_heatmap,
    plot_efe,
    plot_trajectory,
)
from blockference.viz._common import (
    extract_agent_positions,
    extract_belief_history,
    infer_grid_dimension,
    ordered_trajectory,
)

__all__ = [
    "PipelineResult",
    "PerStepRecord",
    "build_per_step_records",
    "persist",
    "render_visualisations",
    "run_pipeline",
    "simulate",
    "summarise_trajectory",
    "validate",
]


class PerStepRecord(TypedDict, total=False):
    """Lossless per-agent diagnostic record at one simulation step."""

    run: int
    substep: int
    timestep: int
    agent_id: Any
    env_state: tuple[int, int]
    action: int
    obs_idx: int
    posterior: list[float]
    prior: list[float]
    efe: list[float]
    efe_epistemic: list[float]
    efe_pragmatic: list[float]
    q_pi: list[float]
    p_u: list[float]


log = get_logger(__name__)


@dataclass
class PipelineResult:
    """Bundle of artefacts produced by :func:`run_pipeline`."""

    config: ExperimentConfig
    paths: RunPaths
    trajectory: pd.DataFrame
    summary: dict
    schema_report: ValidationReport
    artefacts_report: ValidationReport
    model_reports: dict[str, ValidationReport]
    per_step_report: ValidationReport
    visualisations: dict[str, Path]
    animations: dict[str, Path]
    validation_report: ValidationReport

    @property
    def ok(self) -> bool:
        """Return the aggregate validation verdict."""

        return self.validation_report.ok


def summarise_trajectory(df: pd.DataFrame) -> dict:
    """Summarise each run/agent without concatenating independent histories."""
    positions = extract_agent_positions(df)
    beliefs = extract_belief_history(df)
    ordered = ordered_trajectory(df)
    runs = {}
    for run, rows in ordered.groupby("run", sort=False):
        run_positions = {agent: history for (number, agent), history in positions.items() if number == run}
        runs[str(run)] = {
            "n_rows": int(len(rows)),
            "n_agents": len(run_positions),
            "final_positions": {str(agent): history[-1] for agent, history in run_positions.items()},
            "trajectory_lengths": {str(agent): len(history) for agent, history in run_positions.items()},
            "belief_history_lengths": {
                str(agent): len(history)
                for (number, agent), history in beliefs.items() if number == run
            },
            "max_timestep": int(rows["timestep"].max()),
        }
    return {
        "version": 2,
        "n_rows": int(len(df)),
        "n_runs": len(runs),
        "n_agents": len({agent for _run, agent in positions}),
        "grid_dimension": int(infer_grid_dimension(df)),
        "max_timestep": int(ordered["timestep"].max()),
        "max_run": int(ordered["run"].max()),
        "runs": runs,
    }


def _as_float_array(v: Any) -> np.ndarray | None:
    """Coerce a cell that may be list/tuple/ndarray/str-of-list into ``np.ndarray``."""
    if isinstance(v, np.ndarray):
        return v.astype(float, copy=False)
    if isinstance(v, (list, tuple)):
        return np.asarray(v, dtype=float)
    return None


def _entropy(p: np.ndarray) -> float:
    return float(-(p * np.log(np.clip(p, 1e-16, 1.0))).sum())


def build_per_step_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Flatten the cadCAD frame to one record per (agent, run, substep, timestep).

    Captures the **full** per-step diagnostic surface: ``q(s)`` posterior,
    prior, sampled action, observation index, per-policy ``G(π)`` with
    epistemic + pragmatic decomposition, policy posterior ``Q(π)``,
    action marginal ``P(u)``. Vector-valued columns are stored as Python
    lists so that the CSV form survives a round-trip via ``ast.literal_eval``;
    the parallel parquet form keeps them as nested arrays losslessly.
    """
    records: list[dict[str, Any]] = []
    if df.empty:
        return records
    for _, row in df.iterrows():
        env = row.get("env_states", {}) or {}
        actions = row.get("actions", {}) or {}
        inferences = row.get("inferences", {}) or {}
        priors = row.get("priors", {}) or {}
        efes = row.get("efe", {}) or {}
        efes_eps = row.get("efe_epistemic", {}) or {}
        efes_prag = row.get("efe_pragmatic", {}) or {}
        q_pis = row.get("q_pi", {}) or {}
        p_us = row.get("p_u", {}) or {}
        obs_idxs = row.get("obs_idx", {}) or {}
        for agent_id in env:
            qs_arr = _as_float_array(inferences.get(agent_id))
            prior_arr = _as_float_array(priors.get(agent_id))
            efe_arr = _as_float_array(efes.get(agent_id))
            eps_arr = _as_float_array(efes_eps.get(agent_id))
            prag_arr = _as_float_array(efes_prag.get(agent_id))
            q_pi_arr = _as_float_array(q_pis.get(agent_id))
            p_u_arr = _as_float_array(p_us.get(agent_id))

            if (
                row.get("timestep") == 0
                and qs_arr is None
                and efe_arr is None
                and q_pi_arr is None
                and p_u_arr is None
            ):
                continue

            rec: dict[str, Any] = {
                "run": row.get("run"),
                "substep": row.get("substep"),
                "timestep": row.get("timestep"),
                "agent_id": agent_id,
                "env_state": env.get(agent_id),
                "action": actions.get(agent_id),
                "obs_idx": obs_idxs.get(agent_id),
                "posterior": qs_arr.tolist() if qs_arr is not None else None,
                "prior": prior_arr.tolist() if prior_arr is not None else None,
                "efe": efe_arr.tolist() if efe_arr is not None else None,
                "efe_epistemic": eps_arr.tolist() if eps_arr is not None else None,
                "efe_pragmatic": prag_arr.tolist() if prag_arr is not None else None,
                "q_pi": q_pi_arr.tolist() if q_pi_arr is not None else None,
                "p_u": p_u_arr.tolist() if p_u_arr is not None else None,
                "posterior_entropy": _entropy(qs_arr) if qs_arr is not None else None,
                "posterior_max_prob": float(qs_arr.max()) if qs_arr is not None else None,
                "prior_entropy": _entropy(prior_arr) if prior_arr is not None else None,
                "efe_min": float(efe_arr.min()) if efe_arr is not None else None,
                "efe_argmin": int(efe_arr.argmin()) if efe_arr is not None else None,
                "q_pi_entropy": _entropy(q_pi_arr) if q_pi_arr is not None else None,
                "p_u_entropy": _entropy(p_u_arr) if p_u_arr is not None else None,
            }
            records.append(rec)
    return records


def render_visualisations(
    df: pd.DataFrame,
    paths: RunPaths,
    *,
    affordances: list[str] | None = None,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Render the standard PNG + GIF artefacts. Returns (viz, animations) maps."""
    paths.require_tree()
    viz: dict[str, Path] = {}
    anims: dict[str, Path] = {}

    log.info("rendering trajectory plot")
    viz["trajectory"] = plot_trajectory(df, paths.viz_dir / "trajectory.png")
    log.info("rendering action distribution")
    viz["actions"] = plot_action_distribution(
        df, paths.viz_dir / "action_distribution.png", affordances=affordances
    )
    log.info("rendering persisted expected free energy")
    viz["efe"] = plot_efe(df, paths.viz_dir / "efe.png")

    for run, agent_id in extract_belief_history(df):
        for label, index in (("first", 0), ("last", -1)):
            name = f"belief_heatmap_run_{run}_agent_{agent_id}_{label}"
            viz[name] = plot_belief_heatmap(
                df, paths.viz_dir / f"{name}.png",
                run=run, agent_id=agent_id, timestep=index,
            )

    log.info("rendering trajectory animation")
    anims["trajectory"] = animate_trajectory(df, paths.animations_dir / "trajectory.gif")
    return viz, anims


def _extract_run_agents(df: pd.DataFrame) -> dict[tuple[int, str], Any]:
    """Return each run's final agents, retaining its own immutable model."""
    models = {}
    for run, rows in ordered_trajectory(df).groupby("run", sort=False):
        agents = rows.iloc[-1]["agents"]
        if not isinstance(agents, dict) or not agents:
            raise ValueError(f"run {run} has no final agent registry")
        for agent_id, agent in agents.items():
            models[(int(run), str(agent_id))] = agent
    return models


def _extract_policies(agents: dict[tuple[int, str], Any]) -> dict[tuple[int, str], list]:
    """Reconstruct each model's exact ordered policy set under its actual cap."""
    from blockference.maths import construct_policies

    return {
        key: construct_policies(
            [agent.n_states], [len(agent.E)], policy_len=agent.policy_len,
            max_policies=agent.max_policies,
        )
        for key, agent in agents.items()
    }


# ---------------------------------------------------------------------------
# Composable stages
# ---------------------------------------------------------------------------


def simulate(cfg: ExperimentConfig) -> pd.DataFrame:
    """Stage 1: run the radCAD/cadCAD experiment and return the result frame."""
    from blockference.simulations import run_experiment

    log.info(
        "simulate: engine=%s timesteps=%d runs=%d",
        cfg.engine,
        cfg.simulation.timesteps,
        cfg.simulation.runs,
    )
    df = run_experiment(cfg)
    log.info("simulate: produced %d rows", len(df))
    return df


def persist(
    cfg: ExperimentConfig,
    df: pd.DataFrame,
    paths: RunPaths,
) -> tuple[dict, list[dict[str, Any]], dict]:
    """Stage 2: write every artefact to ``paths``.

    Returns ``(summary, per_step_records, agents_dict)`` so downstream
    stages can reuse the in-memory state without re-reading the CSV.
    """
    paths.require_tree()
    persist_config(cfg, paths)
    log.info("persisted config to %s", paths.config_path)

    agents = _extract_run_agents(df)
    written = persist_dataframe(df, paths, models=agents)
    log.info("persisted trajectory: %s", {k: str(v) for k, v in written.items()})

    summary = summarise_trajectory(df)
    persist_summary(summary, paths)
    log.info("persisted summary: %d agents, %d rows", summary["n_agents"], summary["n_rows"])

    persist_generative_model(agents, paths)
    persist_generative_model_npz(agents, paths)
    log.info("persisted generative models (JSON + NPZ) for %d run/agent pairs", len(agents))
    policies = _extract_policies(agents)
    persist_policies(policies, paths)
    log.info("persisted policy sets for %d run/agent pairs", len(policies))

    per_step = build_per_step_records(df)
    persist_per_step_records(per_step, paths)
    log.info("persisted %d per-step records", len(per_step))
    return summary, per_step, agents


def validate(
    df: pd.DataFrame,
    agents: dict,
    per_step: list[dict[str, Any]],
    paths: RunPaths,
    visualisations: dict[str, Path] | None = None,
    animations: dict[str, Path] | None = None,
) -> tuple[
    ValidationReport,
    dict[str, ValidationReport],
    ValidationReport,
    ValidationReport,
    ValidationReport,
]:
    """Stage 3: schema + math + per-step + on-disk validation.

    Writes ``validation_report.json`` covering all on-disk artefacts and
    returns the four sub-reports so callers can inspect each axis.
    """
    schema_report = validate_trajectory_dataframe(df)
    if not schema_report.ok:
        log.warning("trajectory schema issues: %s", schema_report.issues)
    else:
        log.info("trajectory schema OK")

    model_reports: dict[str, ValidationReport] = {}
    for (run, agent_id), agent in agents.items():
        rep = validate_generative_model(agent)
        model_reports[f"run_{run}/agent_{agent_id}"] = rep
        if not rep.ok:
            log.warning(
                "generative model invariant failures for agent %s: %s", agent_id, rep.issues
            )
        else:
            log.info("generative model invariants OK for agent %s", agent_id)

    first_agent = next(iter(agents.values()), None)
    per_step_report = validate_per_step_records(
        per_step,
        n_states=getattr(first_agent, "n_states", None),
        n_actions=len(getattr(first_agent, "E", [])) if first_agent is not None else None,
        n_policies=(
            len(first_agent.E) ** first_agent.policy_len if first_agent is not None else None
        ),
    )
    if not per_step_report.ok:
        log.warning("per-step diagnostics issues: %s", per_step_report.issues)
    else:
        log.info("per-step diagnostics OK")

    artefacts_report = validate_run_outputs(paths)
    if not artefacts_report.ok:
        log.warning("artefact validation issues: %s", artefacts_report.issues)
    else:
        log.info("artefact validation OK")
    aggregate = ValidationReport()
    aggregate.merge("trajectory", schema_report)
    aggregate.add("model.non_empty", bool(model_reports), "no generative models were validated")
    for agent_id, model_report in model_reports.items():
        aggregate.merge(f"model.{agent_id}", model_report)
    aggregate.merge("per_step", per_step_report)
    aggregate.merge("artefacts", artefacts_report)
    aggregate.add(
        "rendering.non_empty",
        bool(visualisations) and bool(animations),
        "no visualisation or animation outputs were registered",
    )
    for name, output in {**(visualisations or {}), **(animations or {})}.items():
        aggregate.add(
            f"rendering.{name}",
            output.is_file() and output.stat().st_size > 0,
            str(output),
        )
    aggregate.write(paths)
    return schema_report, model_reports, per_step_report, artefacts_report, aggregate


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------


def run_pipeline(
    cfg: ExperimentConfig | str | Path,
    *,
    output_root: str | Path = "output",
    run_name: str | None = None,
    timestamped: bool = False,
    reuse: bool = False,
) -> PipelineResult:
    """Run an experiment end-to-end and emit a fully populated ``output/`` tree."""
    if not isinstance(cfg, ExperimentConfig):
        cfg = load_experiment_config(cfg)

    paths = build_run_paths(
        root=output_root,
        run_name=run_name or cfg.name,
        timestamped=timestamped,
    )

    paths.ensure(allow_existing=reuse)
    log_handler = configure_run_logging(paths.run_log)
    try:
        log.info("=== ActiveBlockference run start: %s ===", paths.run_name)
        log.info("config: name=%s seed=%s engine=%s", cfg.name, cfg.seed, cfg.engine)
        log.info(
            "grid: dim=%d planning_length=%d max_policies=%d affordances=%s",
            cfg.grid.dimension,
            cfg.grid.planning_length,
            cfg.grid.max_policies,
            cfg.grid.affordances,
        )
        log.info(
            "simulation: timesteps=%d runs=%d n_agents=%d target=%s initial_states=%s",
            cfg.simulation.timesteps,
            cfg.simulation.runs,
            cfg.simulation.n_agents,
            cfg.simulation.target,
            cfg.simulation.resolved_initial_states,
        )

        # Only persistence can bind the trajectory to its serialized run/agent models.
        df = simulate(replace(cfg, output=OutputConfig(path=None)))
        run_cfg = replace(cfg, output=OutputConfig(path=str(paths.trajectory_csv)))
        summary, per_step, agents = persist(run_cfg, df, paths)

        # Visualisations after persistence so the run_log captures both phases.
        visualisations, animations = render_visualisations(
            df, paths, affordances=list(run_cfg.grid.affordances)
        )
        persist_manifest(paths)

        schema_report, model_reports, per_step_report, artefacts_report, aggregate_report = (
            validate(df, agents, per_step, paths, visualisations, animations)
        )

        log.info("=== ActiveBlockference run complete: %s ===", paths.run_name)

        return PipelineResult(
            config=run_cfg,
            paths=paths,
            trajectory=df,
            summary=summary,
            schema_report=schema_report,
            artefacts_report=artefacts_report,
            model_reports=model_reports,
            per_step_report=per_step_report,
            visualisations=visualisations,
            animations=animations,
            validation_report=aggregate_report,
        )
    finally:
        remove_handler(log_handler)
