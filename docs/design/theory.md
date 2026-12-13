# Active Inference primer

This document explains the discrete-state Active Inference (AIF) loop
that ActiveBlockference implements. It is intentionally short — the
canonical references are listed at the end.

## Three questions about free energy

**What explains the observation?** Variational free energy for an observed
$o$ is $F(q;o)=\sum_s q(s)\log(q(s)/p(s,o))$. At the exact posterior
it equals negative log evidence when the event has positive probability.
The grid computes a finite-log state update directly.

**What might a control reveal or achieve?** Expected free energy $G$
scores predicted observations and states for each plan. The policy sampler
uses the risk and ambiguity convention below.

**Which future beliefs are being optimized?** Generalized free energy
requires specifying a joint model of past and future variables, including
which future outcomes remain latent. The grid has no separate optimizer for
that functional. Adding the two reported traces reconstructs $G$ only.

## Runtime fields and the GNN representation

The grid has four probability arrays and an ordered action vocabulary.
The [GNN export](../../specs/gridworld_3x3.gnn.md) uses `E` for the uniform
prior over complete plans. The table uses runtime names.

| Matrix | Math                                                | Meaning                                                                            |
|--------|-----------------------------------------------------|------------------------------------------------------------------------------------|
| **A**  | `P(o ∣ s)`                                          | Likelihood — probability of an observation given a hidden state.                   |
| **B**  | `P(s_t ∣ s_{t-1}, u_{t-1})`                         | Controllable transitions — how actions move hidden state.                          |
| **C**  | `P̃(o)` (normalised preferences over observations)  | Prior preference — what the agent *wants* to observe.                              |
| **D**  | `P(s_0)`                                            | Prior over the initial hidden state.                                               |
| **E**  | action labels                                        | Affordances — the action set; in `ActiveGridference`: `UP, DOWN, LEFT, RIGHT, STAY`. |

In `ActiveGridference` for an `n×n` grid:
* `A.shape == (n_obs, n_states) == (n², n²)` (identity = fully observed).
* `B.shape == (n_states, n_states, len(E)) == (n², n², 5)`.
* `C.shape == (n_obs,) == (n²,)`.
* `D.shape == (n_states,) == (n²,)`.

## The inference + planning loop

For each timestep `t`:

1. **Observe** `o_t`, get its index in `grid`.
2. **Infer** the state law from the likelihood row and prior with finite
   logarithms. Label this initial posterior $q_0$.
3. **Predict** $q_k=B^{(u_{k-1})}q_{k-1}$ and $m_k=Aq_k$ after each action.
4. **Accumulate** observation ambiguity and preference risk over these steps.
5. **Weight plans** with $Q(\pi)=\operatorname{softmax}(-G(\pi))$.
6. **Sample a movement** from $P(u)=\sum_{\pi:\pi_0=u} Q(\pi)$ and propagate
   the prior with the sampled transition applied to $q_0$.

The corresponding code paths:

* Steps 2–6 single-agent: `actinf_planning_single` in
  `blockference/gridference.py`.
* Steps 2–6 multi-agent (graph): `actinf_graph` in the same file.
* Steps 2–6 multi-agent (dict): `p_actinf_dict` in
  `blockference/utils/policy.py`.

### Sign and normalisation conventions

The implementation stores lower expected free energy as better: policy
posteriors are `Q(π) = softmax(-G(π))`, and action marginalisation preserves
that posterior mass. `G` is the elementwise sum of the persisted epistemic
and pragmatic vectors; both components may be inspected independently, while
the total is the quantity minimised. `norm_dist` normalises each non-negative
slice and represents an all-zero slice by a uniform distribution. This
explicit fallback is deterministic and prevents an undefined posterior from
entering the loop.

## Conditional entropy and predictive entropy

For positive preferences and exact logs, a single predicted step contributes

$$
\sum_s q_k(s)H(A_{\cdot,s}) + D_{\mathrm{KL}}(m_k\Vert C)
= -\sum_o m_k(o)\log C(o) - I(S_k;O_k).
$$

The identity follows by expanding KL and using
$I(S_k;O_k)=H(m_k)-\sum_s q_k(s)H(A_{\cdot,s})$.
The stored `epistemic` vector contains the accumulated conditional entropy.
On an identity grid this vector vanishes even if the next state is uncertain.
The stored `pragmatic` vector contains accumulated preference risk.

The code uses `log(max(x, MIN_PROB))` throughout. A one-hot preference
penalizes a deterministic miss by `-log(MIN_PROB)`. Exact KL is infinite
in that case. The finite score should be compared with other implementations
only after aligning their treatment of zero probabilities.

The [two-state example](../manuscript/02_formal_model.md) shows a change of
action ranking if the wrong entropy is used. Run
`uv run pytest -q tests/test_scoring_semantics.py` to check it alongside
the control timing and first-action marginal.

## Mapping to cadCAD

In cadCAD vocabulary, an Active Inference loop becomes a **partial state
update block**:

* `policies = { "p_actinf": <policy fn> }` — the AIF inference function.
* `variables = { "agents": ..., "priors": ..., "env_states": ..., "actions": ..., "inferences": ... }`
   — five state variables updated by the policy's emitted updates.

See `blockference/simulations/grid_sim.py` for a complete worked example.

## Implementation note: self-contained math layer

The numerical primitives implementing the loop above (``softmax``,
``log_stable``, ``infer_states``, ``calculate_G_policies``,
``compute_prob_actions``, ``sample``, ``onehot``, ``construct_policies``)
all live in :mod:`blockference.maths` and :mod:`blockference.utils.utils`.
They are pure NumPy and do not depend on pymdp, so the grid pipeline uses its
own validated numerical contract while :class:`BlockferenceAgent` remains a
narrow adapter for callers that need the upstream pymdp ecosystem.

## References

* Friston, K., Daunizeau, J., & Kiebel, S. (2009). *Reinforcement
  learning or active inference?*
* Friston, K., et al. (2017). *Active inference: a process theory*.
* Sajid, N., Ball, P. J., Parr, T., & Friston, K. J. (2021). *Active
  Inference: Demystified and Compared*.
* Heins, C., Tschantz, A., et al. (2022). *pymdp: A Python library for
  active inference in discrete state spaces*.
* Active Inference Institute → <https://activeinference.org/>
