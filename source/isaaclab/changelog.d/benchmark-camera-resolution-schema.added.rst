* Added configured camera dimensions and actual output buffer widths and heights to benchmark
  KPI metadata and benchmark schema version 1.6. Runtime, startup, training, and play benchmarks
  now write camera validation diagnostics and fail when output sizes differ from configuration
  or a configured camera output is unavailable. Validation reads cached shapes after timing.
