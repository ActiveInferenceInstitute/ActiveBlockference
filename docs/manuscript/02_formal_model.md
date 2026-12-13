# Grid states, sensor uncertainty and policy choice {#sec:formal-model}

## State spaces and generative model

::: definition {#def:state-space}
**Discrete state space.** Let $S = \{0, \ldots, n-1\}$ be the finite hidden
state set, $O = \{0, \ldots, n-1\}$ the observation set, and
$U = \{0, \ldots, m-1\}$ the configured affordance set. A grid of side length
$d$ has $n=d^2$ states, ordered row-major by coordinates $(y,x)$.
:::

::: definition {#def:generative-model}
**Validated generative model.** A model is the tuple $(A,B,C,D,E)$, where
$A \in [0,1]^{|O|\times |S|}$ is column-stochastic,
$B \in [0,1]^{|S|\times |S|\times |U|}$ is column-stochastic for every
action, $C \in [0,1]^{|O|}$ is a normalized preference distribution,
$D \in [0,1]^{|S|}$ is a normalized initial prior, and $E$ is the ordered
affordance vocabulary. Every array is finite, non-negative, non-empty, and
shape-compatible with the other arrays.
:::

For the current grid implementation, $A$ is the identity matrix. Thus an
observation identifies a grid location, while uncertainty can still enter
through the prior used during inference. A configured affordance subset changes
both the action dimension of $B$ and the policy enumeration; it is not merely a
display preference.

## Conditioning on a fixed observation

The observed location $o_t$ selects a row of $A$. Its entries index
the candidate states. Write $\ell(x)=\log\max(x,\varepsilon)$ for the
elementwise finite logarithm in `log_stable`, with floor `MIN_PROB`.
The update in `infer_states` is

$$
q_0(s) = \operatorname{softmax}_s\left(\ell(A_{o_t,s})+\ell(D_t(s))\right).
$$ {#eq:state-inference}

The subscript zero in [@eq:state-inference] marks the start of planning at
time $t$. For positive inputs above the floor this is Bayes' rule. A
zero-likelihood state may receive a small positive weight under the finite
logarithm. This numerical convention also returns a vector when the observed
event has zero probability under the prior. Such an event has no unique
Bayesian update from the specified joint law.

## Predicting observations after each control

For a plan $\pi=(u_0,\ldots,u_{H-1})$, first apply the transition indexed by
the next action. Then compute the observation law. The first cost therefore
uses the state after one action. Define, for $1\le k\le H$,

$$
q_k=B^{(u_{k-1})}q_{k-1},\qquad m_k=Aq_k.
$$ {#eq:state-prediction}

With [@eq:state-prediction], the risk and ambiguity convention
[@ParrFriston2019] gives the following implementation of expected free
energy. Write $h_s=-\sum_o A_{o,s}\ell(A_{o,s})$ for the entropy of
one likelihood column.

$$
G(\pi)=\sum_{k=1}^{H}\left[
 \sum_s q_k(s)h_s+
 \sum_o m_k(o)\left(\ell(m_k(o))-\ell(C(o))\right)\right].
$$ {#eq:expected-free-energy}

The `epistemic` trace stores the first sum, conditional observation
entropy weighted by the predicted state probabilities. The `pragmatic`
trace stores the second. With exact logarithms and compatible support,
the latter is a KL divergence. A point preference assigns zero mass to
other outcomes. In the code a deterministic miss costs $-\ell(0)$,
whereas the exact divergence for that miss is infinite.

## A sensor whose ambiguity vanishes even when the state is uncertain

For an identity likelihood the first term in [@eq:expected-free-energy]
vanishes for every belief. The predictive entropy $H(m_k)$ can still be
positive. Under exact logarithms their difference is the mutual information
between the predicted state and the outcome.

Consider a diagnostic with two states, a uniform initial belief and
preference $(3/4,1/4)$. One control preserves the belief and another sends
both states to the first state. With the identity sensor the two costs
are $\tfrac12\log(4/3)$ and $\log(4/3)$. Replacing ambiguity by predictive
entropy would add $\log 2$ to the first cost and reverse the ordering.
This calculation exercises the scoring primitive separately from the
grid's point preference. The test `test_scoring_semantics.py` also
alternates a noisy and a noiseless state to check the order of the updates.

## From complete plans to the first movement

With a uniform prior over the enumerated policies, define

$$
Q(\pi) = \operatorname{softmax}_{\pi}\left(-G(\pi)\right), \qquad
P(u_t=u) = \sum_{\pi:\,\pi_0=u} Q(\pi).
$$ {#eq:policy-and-action-posteriors}

The sampler draws from the marginal in [@eq:policy-and-action-posteriors].
Several plans can begin with the same movement. Their combined probability
can exceed the probability assigned to the first movement of the most
likely plan. Each simulation owns a NumPy generator for stochastic targets
and actions.

## Model fields and implementation mapping

| Field | Mathematical object | ActiveBlockference representation |
|---|---|---|
| `A` | $P(o\mid s)$ | identity likelihood over grid locations |
| `B` | $P(s'\mid s,u)$ | deterministic affordance-indexed tensor |
| `C` | preferred observations | one-hot target preference |
| `D` | $P(s_0)$ | one-hot initial state prior |
| `E` | control labels | ordered validated strings |

: Generative-model fields and their concrete implementation. {#tbl:model-fields}

The runtime field `E` lists affordances. In the exported GNN document,
`E` instead denotes a uniform prior over complete plans, with one entry per
plan. Control labels index the action slices of `B` in both representations.

The `ActiveGridference` object owns the model dimensions and rebuilds `B` when
the affordance vocabulary changes. The separate `BlockferenceAgent` adapter
is intentionally narrow: it delegates to the installed pymdp API when a user
needs that ecosystem, while the grid pipeline remains a NumPy implementation
with its own checked primitives.
