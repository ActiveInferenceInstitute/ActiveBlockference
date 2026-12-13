# Visualisation

Renderers validate trajectory structure, grid dimensions, agent identifiers,
FPS, and output extensions. `plot_efe` plots persisted expected-free-energy
vectors; no inferred proxy is substituted. Every renderer closes its figure on
success and failure.

[The manuscript renderer](manuscript.py) writes a five-page vector PDF.
It computes diagnostic examples directly from the policy scoring and
marginalization functions. See the [opening pages](../../docs/manuscript/README.md)
for their scope and build instructions.
