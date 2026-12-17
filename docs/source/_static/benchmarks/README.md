# Environment benchmark exports

The environment browser reads `environment-performance-release.csv` and
`environment-performance-develop.csv`. Each measured row supplies Collection FPS
(rollouts and policy inference) and Training FPS (including policy updates), with
standard deviations, peaks and provenance from the same successful WARM entry.

- Release: September 9 EA 3.0 baseline (111 pairs), October 12 GA 3.0
  snapshot (133 pairs) and November 26 GA 3.1 snapshot (165 pairs),
  409 measurements total.
- Develop (default tab): seventeen weekly Sunday positions from August 23 through
  December 13, 2,167 measurements. Selection windows end Monday, including October 12.
  Sunday positions are presentation dates; actual timestamps are retained.


All plotted runs use 8,192 environments and the same single-GPU hardware.
Runs use RSL-RL except for the October 12 Pendulum MARL measurements, which use
its supported RL-Games workflow. The library is retained in each row and tooltip.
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

## October 12 refresh

The read-only query selected `2026-10-12 <= created_at < 2026-10-13` on
`XEON_GOLD_5512U_1XRTXPRO6000_BW_SV`: 958 records through ID 278131. Selection
requires successful WARM task metadata matching task, workflow and variant;
one GPU and world size 1; matching configured/runtime counts of 8,192; and finite
positive Collection and Total FPS from the same entry. Latest ingestion timestamp
wins per task/physics/renderer, with record ID as the tiebreaker. Explicit database
backend identity takes precedence over entry presets and matching task presets.

The 133 selected pairs cover 40 of 44 tasks, including 14 Kamino state-task pairs,
Cable and Cloth with Newton MJWarp VBD proxy, and all four Pendulum MARL physics
backends. The same measurements populate the October 11 develop position and
October 12 GA 3.0 release position. Earlier snapshots remain unchanged.

Thirteen supported pairs remain missing. These include the Soft-Franka tasks,
Cable/Cloth camera tasks, PhysX Cloth state task, and Kamino Flat/Rough G1.
Available Cable/Cloth camera runs use 128×128 with unspecified shading presets;
they do not qualify for the fixed 64×64 comparison. Missing data is not backfilled.
Resolved camera dimensions remain empty when metadata does not record them.
Dirty-source and FPS variability above 25% are flagged in `quality_notes`.

## December 17 refresh

The same selection rules were applied to the read-only `XEON_GOLD_5512U_1XRTXPRO6000_BW_SV`
records from `2026-10-13 <= created_at < 2026-12-15`. Each new position selects from the
Tuesday through Monday window ending the day after it. Re-running the rules on the October 12
window reproduces all 133 published rows and all 146 coverage rows exactly. Rows outside
the environment browser's task and physics lists, such as `IsaacContrib-*` tasks, are
skipped. New rows record the Newton renderer as `newton_warp`. Older rows keep
`newton_renderer`, which the browser maps to `newton_warp`.

Nine develop positions, October 18 through December 13, were added. The October 18
through November 22 positions have 134 pairs each. Each position comes from a single
Monday nightly commit and adds the Soft-Franka VBD proxy state task. From November 29
the positions add 29 Newton Steel state-task pairs, from the nightly Steel group that
started November 25, and Kamino Flat/Rough G1. That brings November 29 and December 6
to 165 pairs. The Isaac Sim PhysX state and RTX camera groups stopped after December 3.
The December 6 position therefore takes its PhysX rows from the December 1 and 3 runs.
Its Kamino Ant and Ant-Direct rows come from December 3, because the December 7 runs
had no eligible entry. The December 13 position (128 pairs) has no PhysX rows.
One December 13 row, Shadow-Handover-Direct on OV PhysX, comes from a later re-run of
an earlier commit (`8a8e9d6c`), not the nightly commit. Latest ingestion wins, as
documented above.

Two Kamino preset changes show up as steps in the develop history. Kamino velocity tasks
switched to sparse SCC on November 25 (#9208), a 4.5–17× gain visible from November 29.
Kamino Ant, Cartpole and Pendulum MARL moved to SCC presets on December 10 (#9581),
followed by a Newton update on December 11 (#9637). The combined 2.7–11.6× gain is
visible on December 13.

The newest measured commit contained in `release/3.1.0` is `6e2c6d42` from the November 25
nightly, and it predates #9208. The GA 3.1 position therefore uses the November 26 nightly
of `main` at `ebf162ae`, which reports `isaaclab_release_version` 3.1.0. `release/3.1.0` was branched from `main` at `28b6f1fec`
on November 25. The commits between that branch point and `ebf162ae` are either backported
to the release branch or limited to documentation versions, CI smoke tests and the PR
template. All 165 pairs come from that one commit, covering 44 tasks across every backend.

Still missing are the Cable/Cloth/Soft-Franka camera tasks and the PhysX Cloth and
Soft-Franka tasks. Missing data is not backfilled. Tasks measured only on Steel
(Flat/Rough H2 and Rough G1-29DoF) count only their Steel pair in the coverage exports.
