# SPRI Examples

Three merged PR descriptions, quoted as they were merged up to their template sections. Each opens with what was true and what changes, keeps the number or name that is the point, and gives evidence a reviewer can check.

## Small Fix: [#9283](https://github.com/isaac-sim/IsaacLab/pull/9283)

> **Title:** Recognize both quaternion signs for identity poses
>
> is_identity_pose rejects [0, 0, 0, -1], although it represents the same rotation as [0, 0, 0, 1]. Canonicalize quaternion signs before comparing with the identity. Keep the existing tolerance and reject nonunit or nonidentity rotations.
>
> Validation: reproduced on main. The original and new identity-pose assertions passed on CPU in an isolated harness. Full pytest collection is blocked by missing SciPy in the local environment.

Two sentences of situation and problem, one of resolution, then what was and was not validated.

## Performance Change: [#9297](https://github.com/isaac-sim/IsaacLab/pull/9297)

> **Title:** Roll the Newton contact sensor's force-matrix history one thread per filter object
>
> #### Description
>
> `update_contact_sensor_kernel` ran one thread per (env, sensor) and looped over the filter objects, so the force-matrix history copies strided through memory. It now launches one thread per (env, sensor, filter object); the `f == 0` thread of each sensor rolls the per-sensor buffers and air/contact times as before.
>
> ```python
> # before
> wp.launch(update_contact_sensor_kernel, dim=(num_envs, num_sensors), ...)
> # after
> wp.launch(update_contact_sensor_kernel, dim=(num_envs, num_sensors, max(num_filter_objects, 1)), ...)
> ```
>
> Sensors without filter objects launch one thread per sensor, as before.
>
> #### Performance
>
> G1 self-contact sensor (30 bodies × 30 filter bodies, `history_length=4`), 4096 envs, RTX PRO 6000:
>
> | | Before | After |
> |---|---|---|
> | Kernel alone (all envs updated) | 3.28 ms | 0.51 ms (6.4×) |
> | In the G1 motion-tracking task, per physics substep | 2.2 ms | 0.5 ms |
>
> The sensor updates every substep (4 per env step), so the task's env step drops by about 7 ms.
>
> #### Tests
>
> - `test_contact_sensor_history.py`: launch dim updated to `(2, 1, 1)`; newest-first ordering and env mask still checked.
> - `test_contact_sensor.py`: 28 passed, 3 skipped. `test_resting_object_contact_force[kamino*]` fails locally on `main` without this change too.

The numbers lead the performance section, with the setup and a before-and-after on the same machine. Tests name a failure that also happens on `main`.

## Feature: [#9167](https://github.com/isaac-sim/IsaacLab/pull/9167)

> **Title:** Add a scoped opt-out for the OvPhysX compiled-stage cache
>
> #### Summary
>
> - Add `OvPhysxCfg.disable_compiled_stage_cache`. The default inherits the runtime mode. Set it to `True` to bypass the compiled-stage cache during attachment. Isaac Lab restores the previous mode immediately after native submission and retains cooked-collider caching.
> - Restore the explicit `physics=ovphysx` presets for Franka cloth and soft-beam lift, including their camera variants. These presets set `disable_compiled_stage_cache=True` and use full-stage import. The automatic `physics=physx` selector still uses Isaac Sim PhysX for these tasks.
> - The presets were removed in #7447 because OvPhysX ignored the deformable-root material binding. The published [PhysX #504 reproduction](https://github.com/NVIDIA-Omniverse/PhysX/issues/504) on the pinned OvPhysX 0.8 build gave the same final fold angle (0.034°) for root and mesh bindings.
>
> #### Validation
>
> - With the registered `Isaac-Lift-Cloth-Franka physics=ovphysx` preset, 2,048 environments initialized and reset in **53.02 s** on an RTX 5090 (OvPhysX `0.8.0.43443703471`, OVStage `0.4.0.1794520352`). The earlier cache-enabled run timed out at 600 s. The preset run verified all 2,048 Frankas and cloth instances, finite reset observations, and restoration of the `AUTOMATIC` cache mode after attachment.
> - All four restored presets reset and ran 12 random-action steps at four environments with finite observations and rewards. Both camera variants returned nonconstant RGB with Newton Warp and OVRTX. The first OVRTX cloth run reached the 160 s smoke-test timeout during renderer startup and passed on retry.
> - 21 lift configuration tests, 38 manager lifecycle tests, and 22 GPU deformable tests passed in separate processes.
> - Repository formatting and changelog checks and the environment-browser generator check passed. The clean Sphinx build passed.

The summary says what is added, why it was missing, and the evidence that the old blocker is gone; validation gives the setup and the one retry.
