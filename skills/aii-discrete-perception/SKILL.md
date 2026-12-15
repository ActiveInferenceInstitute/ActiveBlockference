---
name: aii-discrete-perception
description: "Use the Step-by-Step shaded-disc lesson to calculate a categorical Bayes update, change one observation in a model copy, and explain the trace difference."
---


# Run a discrete perception model

Use the `foundations` lesson and its `perception` scenario in the Step-by-Step lesson registry. A learner should be able to interpret conditional probability and normalize positive weights. Use `cognitive/bayesian_inference` and `cognitive/generative_model` for terminology. [Lesson registry](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/catalog/lessons.json) · [Cognitive Bayesian inference](https://github.com/ActiveInferenceInstitute/cognitive/blob/ed2259834f590634ee69590824c0e89e2423dda3/knowledge_base/cognitive/bayesian_inference.md) · [Cognitive generative model](https://github.com/ActiveInferenceInstitute/cognitive/blob/ed2259834f590634ee69590824c0e89e2423dda3/knowledge_base/cognitive/generative_model.md)

## Procedure

1. Identify the hidden causes, observed categories, prior `D`, likelihood `A`, and declared observation. Multiply the prior weights by the appropriate likelihoods and divide by their sum.
2. Predict a second posterior after changing only the observation on a copy. Retain the baseline and edited model and use a clean checkout or separate output paths.
3. Compare both normalized vectors with the matching traces. Explain the changes in terms of the selected likelihood row.

## Scope the result

The parser checks model structure and types. The Step-by-Step trace records results from its own runner for the given scenario. The lesson demonstrates one categorical update. The [numerical parity evidence](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/docs/reproducibility/numerical-parity.md) describes separately verified Octave/SPM witnesses and their tolerances.

If a learner wants to use the model in another simulator, continue with `aii-validate-gnn` and `aii-compare-inference`. The course's [GNN syntax lab](https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/course_development/gnn/01_gnn_syntax/lab.md) provides a larger set of packaged exemplars.

## Check an observation-only change

In the retained shaded-disc fixture, changing the observation changes the marginal likelihood from `0.46` to `0.54` and the concave-state probability from about `0.880435` to `0.083333`. Compare the two vectors in the declared hidden-state order. A larger marginal likelihood for the new observation can coexist with a lower probability of a particular cause.

Return one row per observation with the likelihood row, weighted products, their sum and the normalized posterior. Match the prior and likelihood across the two cases. A change to either of them calls for a new comparison. A zero sum leaves the posterior undefined for that observation.

## First check

For the shaded-disc observation swap, return both weighted rows, both normalizers, and their posteriors in shared state order. A proposed result that simply copies the likelihood can still sum to one. Inspect the prior-weighted products before accepting it. If the likelihood is zero in every supported state, stop at a zero normalizer and leave the posterior undefined.

## Choose a reference

- [Shaded-disc model and observation swap](references/shaded-disc.md). Open for the lock, baseline and edited-run commands, expected values, and original model.

## Inputs

- Basic conditional probability
- Step-by-Step source checkout
- Python 3.14 and uv for the native exercise

## Expected outputs

- Hand-calculated prior-times-likelihood update
- Strict validation result and baseline versus edited-model trace

## Sources

- <https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/README.md>
- <https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/catalog/lessons.json>
- <https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/models/perception.md>
- <https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/course_development/gnn/01_gnn_syntax/lab.md>
