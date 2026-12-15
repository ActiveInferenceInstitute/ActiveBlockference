# Shaded-disc model and observation swap

## Predict and run

1. At the pinned Step-by-Step revision, read the shaded-disc GNN model. Identify hidden causes, observed categories, `D` (prior), `A` (likelihood), and the declared observation. For each hidden cause, multiply its prior weight by the likelihood of the observed category. Sum the products to obtain model evidence, then normalize each by that sum.
2. Run the baseline, keeping its exact inputs and outputs. Use a clean checkout or fresh output paths for each run.

```sh
uv python install 3.14
uv sync --locked
uv run --locked step-by-step validate
uv run --locked step-by-step lesson foundations --output output/foundations
```

3. In a copy of `models/perception.md`, change only `ObservedOutcomes={(0)}` to `ObservedOutcomes={(1)}`. Predict and recalculate the posterior before running the edited case.

```sh
cp models/perception.md output/disc.md
uv run --locked gnn validate --strict output/disc.md
uv run --locked step-by-step run --scenario perception --model output/disc.md --output output/disc-lab
uv run --locked step-by-step compare output/foundations output/disc-lab
```

4. Inspect `output/foundations/summaries/perception.csv` and the comparison report. Upstream documents evidence `0.46` for the baseline and the concave posterior changing from approximately `0.8804` to `0.0833`. Compare the two normalized posterior vectors and identify the changed likelihood row. Retain the original model, edited model, validation result, summary, and comparison report. [Shaded-disc model](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/models/perception.md) · [Step-by-Step commands and expected results](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/README.md)

## Predict an update with unequal priors

Set the prior over bright and dark to `[0.25, 0.75]` and the likelihood of the observed cue to `[0.8, 0.2]` in that order. Numerators are `0.20` and `0.15`. The posterior is `[4/7, 3/7]`. If the reported result is `[0.8, 0.2]`, check whether the prior was multiplied in. If the observation is impossible under both states, report a zero normalizer and review the observation model.

## Check the effect of the same cue in a different prior

As a paper control, retain the likelihood of the observed cue `[0.8, 0.2]` and swap the prior to `[0.75, 0.25]`. Products are now `[0.60, 0.05]` and the normalizer is 0.65. The posterior is `[12/13, 1/13]`. Record this as a prior-only contrast separate from the model's observation-only trace. It can expose a worksheet or implementation that normalizes only the likelihood.
