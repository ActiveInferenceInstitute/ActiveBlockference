"""Independent calculations for the equations in the exported GNN model."""

from math import log

import numpy as np
import pytest

from blockference.gnn import render_spec
from blockference.maths import MIN_PROB
from blockference.utils.utils import calculate_G_policies_traced, compute_prob_actions


def test_spec_sums_over_states_and_conditions_on_first_action():
    model = render_spec()
    assert "sum_s q_k(s) H(A[:, s])" in model
    assert "sum over policies with pi[0] == u of Q(pi)" in model
    assert "log_eps(x) = log(max(x, eps))" in model


def test_conditional_entropy_changes_the_preferred_action():
    # Identity observation. The two controls preserve or collapse uncertainty.
    p = np.array([0.5, 0.5])
    C = np.array([0.75, 0.25])
    B = np.stack([np.eye(2), np.array([[1.0, 1.0], [0.0, 0.0]])], axis=2)
    plans = [np.array([[0]]), np.array([[1]])]
    score, trace = calculate_G_policies_traced(np.eye(2), B, C, p, plans)
    assert np.allclose(trace["epistemic"], 0)
    assert score == pytest.approx([log(4 / 3) / 2, log(4 / 3)])
    assert score[0] < score[1]
    assert score[0] + log(2) > score[1]


def test_observation_entropy_is_weighted_after_each_transition():
    # State 0 is noiseless, state 1 emits a fair bit. Flip and then stay.
    A = np.array([[1.0, 0.5], [0.0, 0.5]])
    B = np.stack([np.eye(2), np.eye(2)[::-1]], axis=2)
    C = np.array([0.5, 0.5])
    p = np.array([1.0, 0.0])
    plans = [np.array([[1], [0]]), np.array([[0], [1]])]
    score, trace = calculate_G_policies_traced(A, B, C, p, plans)
    assert trace["epistemic"] == pytest.approx([2 * log(2), log(2)])
    assert trace["pragmatic"] == pytest.approx([0.0, log(2)])
    assert score == pytest.approx([2 * log(2)] * 2)


def test_target_support_and_policy_marginal():
    plans = [np.array([[i], [j]]) for i in range(2) for j in range(2)]
    B = np.stack([np.eye(2), np.eye(2)[::-1]], axis=2)
    C = np.array([0.0, 1.0])
    score, _ = calculate_G_policies_traced(np.eye(2), B, C, np.array([1.0, 0.0]), plans)
    penalty = -log(MIN_PROB)
    assert score == pytest.approx([2 * penalty, penalty, 0.0, penalty])
    # Highest individual policy starts with 1. Action 0 has greater total mass.
    posterior = np.array([0.30, 0.25, 0.40, 0.05])
    marginal = compute_prob_actions([0, 1], plans, posterior)
    assert marginal == pytest.approx([0.55, 0.45])
