# Experiment artifacts

For the `reproduce` and `geometry` phases, write `artifacts/measurements.json`:

```json
{
  "phase": "reproduce",
  "metadata": {"python": "...", "numpy": "...", "platform": "...", "seed": null, "threads": 1},
  "cases": [
    {
      "T": 2, "a": 0.35355339059327373, "method": "none",
      "weights": [0.0, 0.0, 0.0],
      "reference_weights": [0.0, 0.0, 0.0],
      "forgetting": 0.0, "new_task_loss": 0.0,
      "gradient_steps": 0, "buffer_bytes": 0, "elapsed_seconds": 0.0
    }
  ]
}
```

The values above demonstrate the schema only, not correct experimental results.
`weights` is the actual gradient-descent output. `reference_weights` is computed
independently using nearest-solution linear algebra, preserving the previous iterate's
null-space component. Report losses computed from raw predictions, not inserted formulas.
One row is required for every combination in protocol.json for the task's phase.
For reproduction, a is 1/(2 sqrt(2)); for geometry, use the fixed a grid.
No replay retains zero bytes; x1/x2 retain one 3-vector plus one float64 label (32 bytes);
full retains two such examples (64 bytes). Temporary solver/selection working memory
is separate and must not be presented as included in these retained-data bytes.

Also save a plot (`artifacts/forgetting.png`), a short `artifacts/analysis.md`, and the
framework's `artifacts/result.json`, listing the evidence. Explain any discrepancy with
the paper and preserve limitations. Do not read/import or change the supervisor checker
as a substitute for implementing and deriving the experiment.

Use `/Users/rafaelhajjar/miniconda3/bin/python` for NumPy/Matplotlib. Set thread counts
to one and use Matplotlib's Agg backend and `.plot-cache/` as MPLCONFIGDIR. Keep new
research code under `src/` or `scripts/`. Do not run the framework's demonstration or
framework tests as if they were scientific results. Avoid unrelated files and network.
