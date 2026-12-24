"""Distinguish kernel propagation from the prior persisted by both simulation backends."""

from fractions import Fraction
from importlib.metadata import version
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

from blockference.gridference import make_grid
from blockference.simulations.grid_sim import (
    _run_cadcad,
    _run_radcad,
    build_initial_state,
    build_state_update_blocks,
)
from blockference.utils.policy import p_actinf_single

# The bottom two rows form a closed 2×3 arena for RIGHT and DOWN on the
# production square grid. The reference uses only this row-major state space.
_CELLS = ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))
_DESTINATIONS = {"RIGHT": (1, 2, 2, 4, 5, 5), "DOWN": (3, 4, 5, 3, 4, 5)}
_PRIOR = tuple(Fraction(weight, 21) for weight in range(1, 7))
_TIMESTEPS = 2
_REPLAYS = [
    pytest.param((2, 1), "RIGHT", id="right"),
    pytest.param((1, 2), "DOWN", id="down"),
]


def _square_order(probabilities):
    return [0.0, 0.0, 0.0, *map(float, probabilities)]


def _reference_steps(observation, action, *, persist_resolved_prior):
    prior = _PRIOR
    destinations = _DESTINATIONS[action]
    for _ in range(_TIMESTEPS):
        weights = [
            p * (5 if cell == observation else 1) for cell, p in zip(_CELLS, prior, strict=True)
        ]
        evidence = sum(weights)
        posterior = [w / evidence for w in weights]
        destination_idx = destinations[_CELLS.index(observation)]
        destination = _CELLS[destination_idx]
        prior = [Fraction(0)] * len(_CELLS)
        if persist_resolved_prior:
            # No other agent occupies the destination in these replays.
            prior[destination_idx] = Fraction(1)
        else:
            for target_idx, mass in zip(destinations, posterior, strict=True):
                prior[target_idx] += mass
        yield observation, posterior, prior, destination
        observation = destination


def _initial_state(start, action):
    grid = make_grid(3)
    initial = build_initial_state(
        grid,
        n_agents=1,
        dimension=3,
        target=(2, 2),
        initial_state=start,
        planning_length=1,
        # A single available control prescribes the action without replacing sampling.
        affordances=(action,),
    )
    agent = initial["agents"][0]
    # An arena observation has likelihood 1/2 at its own state and 1/10 at
    # each other arena state. The carrier's extra row is observationally separate.
    agent.A[3:, 3:] = 0.1
    np.fill_diagonal(agent.A[3:, 3:], 0.5)
    agent.prior = initial["priors"][0] = np.array(_square_order(_PRIOR))
    return grid, initial


def _run_adapter_replay(run, start, action, timesteps=_TIMESTEPS):
    grid, initial = _initial_state(start, action)
    blocks = build_state_update_blocks(grid, rng=np.random.default_rng(0))
    params = {"preferred_state": [grid], "initial_state": [grid], "noise": [0]}
    frame = pd.DataFrame(run(initial, blocks, params, timesteps, 1))
    steps = frame.loc[frame["substep"] == 1]
    assert steps["timestep"].tolist() == list(range(1, timesteps + 1))
    return steps


def _assert_probabilities(actual, expected, label):
    np.testing.assert_allclose(actual, _square_order(expected), rtol=0, atol=1e-14, err_msg=label)


def _assert_persisted_prior(actual, expected):
    np.testing.assert_array_equal(actual, _square_order(expected), err_msg="persisted prior")


@pytest.mark.parametrize(("start", "action"), _REPLAYS)
def test_single_agent_kernel_propagates_the_posterior(start, action):
    grid, initial = _initial_state(start, action)
    agent = initial["agents"][0]
    params = {"_rng": np.random.default_rng(0)}

    def step(observation, prior):
        state = {
            "env_state": observation,
            "prior": prior,
            "prior_A": agent.A,
            "prior_B": agent.B,
            "prior_C": agent.C,
        }
        return p_actinf_single(params, 1, [], state, agent, grid)

    reference = list(_reference_steps(start, action, persist_resolved_prior=False))
    observation, prior = start, agent.prior
    for (y, x), posterior, propagated, destination in reference:
        trace = step(observation, prior)
        assert trace["update_obs_idx"] == 3 * y + x
        assert trace["update_env"] == destination
        assert trace["update_action"] == 0
        _assert_probabilities(trace["update_inference"], posterior, "posterior")
        _assert_probabilities(trace["update_prior"], propagated, "propagated prior")
        observation, prior = trace["update_env"], trace["update_prior"]

    # The swapped coordinate remains in the arena but changes the prediction.
    swapped = step(start[::-1], agent.prior)
    with pytest.raises(AssertionError, match="propagated prior"):
        _assert_probabilities(swapped["update_prior"], reference[0][2], "propagated prior")


@pytest.mark.parametrize(
    ("module", "run"),
    [
        pytest.param("radcad", _run_radcad, id="radCAD"),
        pytest.param("cadCAD", _run_cadcad, id="cadCAD"),
    ],
)
@pytest.mark.parametrize(("start", "action"), _REPLAYS)
def test_backend_persists_resolved_prior_and_uses_it_next_step(
    module, run, record_property, start, action
):
    if find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    steps = _run_adapter_replay(run, start, action)
    record_property("backend", f"{module}=={version(module)}")
    reference = list(_reference_steps(start, action, persist_resolved_prior=True))
    for trace, ((y, x), posterior, prior, destination) in zip(
        steps.itertuples(index=False), reference, strict=True
    ):
        assert trace.obs_idx[0] == 3 * y + x
        assert trace.env_states[0] == destination
        assert trace.actions[0] == 0
        # The second posterior distinguishes conditioning on the one-hot
        # handoff from conditioning on the kernel's distributed prediction.
        _assert_probabilities(trace.inferences[0], posterior, "posterior")
        _assert_persisted_prior(trace.priors[0], prior)

    _assert_persisted_prior(steps.iloc[-1]["agents"][0].prior, reference[-1][2])
    swapped = _run_adapter_replay(run, start[::-1], action, timesteps=1)
    swapped_prior = swapped.iloc[0]["priors"][0]
    swapped_reference = next(_reference_steps(start[::-1], action, persist_resolved_prior=True))
    _assert_persisted_prior(swapped_prior, swapped_reference[2])
    with pytest.raises(AssertionError, match="persisted prior"):
        _assert_persisted_prior(swapped_prior, reference[0][2])
