# Environment benchmark exports

The environment browser reads `environment-performance-release.csv` and
`environment-performance-develop.csv`. Each measured row supplies Collection FPS
(rollouts and policy inference) and Training FPS (including policy updates), with
standard deviations, peaks and provenance from the same successful WARM entry.

- Release: September 9 EA 3.0 baseline (111 pairs), October 12 GA 3.0
  snapshot (133 pairs) and November 26 GA 3.1 snapshot (165 pairs),
  409 measurements total.
- Develop (default tab): seventeen weekly Sunday positions from August 23 through
  December 13, 2,167 measurements. Selection windows end Monday.
  Sunday positions are presentation dates; actual timestamps are retained.


All plotted runs use 8,192 environments and the same single-GPU hardware.
Runs use RSL-RL except where only RL-Games is supported; the library is recorded per row.
Camera comparisons use a single camera with `rgb` for the Newton renderer and
`simple_shading_full_mdl` for OV RTX and Isaac Sim RTX (`rgb64` and
`simple_shading_full_mdl64` for Kuka tasks). Each pair retains its actual profile
in the exported presets and chart tooltips. State tasks include every registered physics backend;
Kamino and Steel remain excluded from camera comparisons.
Camera tasks include only PhysX/Isaac Sim RTX, Newton/Newton renderer,
OV PhysX/OV RTX and Newton/OV RTX, intersected with supported task selectors.
Missing data is never zeroed, interpolated or copied across windows.

Source database:
`omni_runtime_isaac_lab_v3` in `ov-runtime-performance` on
`omniperf-trace.nvidia.com:5432`. Credentials are not stored here.

`environment-performance.csv` is an unused legacy snapshot. The data-issues,
preset-selectors and environment-defaults coverage files are historical audits;
current coverage is in the configurations, environments and observed-profiles
exports. The release display label does not verify release-tag source commits.
