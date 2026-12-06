# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CI/automation entry point for replaying captured Isaac Capture sessions.

This is the non-interactive counterpart to ``teleop_se3_agent.py``. It builds
a teleop environment, attaches an :class:`~isaaclab_teleop.IsaacTeleopDevice`
configured in :class:`isaacteleop.teleop_session_manager.SessionMode.REPLAY`,
and pumps the simulation loop until the recorded operator presses STOP (or
``--max_replay_duration_s`` elapses, or the simulator is closed). The user-journey
teleop script remains ``teleop_se3_agent.py``.

OVXR viewer:
    ``--ovxr`` presents replay through an independently owned OVXR session while
    tracker and control input remain sourced from MCAP. See
    ``docs/source/how-to/ovxr_teleoperation.rst`` for installation and launch
    instructions.

    Optional camera quads use ``--ovxr_camera_feed NAME`` with the same rate option
    as live teleoperation. The desktop mirror is disabled by default;
    ``--ovxr_desktop_mirror`` enables it.

Inputs:
    ``--replay_file`` is an MCAP capture produced by Isaac Capture's
    ``McapRecordingConfig`` path (typically written by ``record_demos.py
    --mcap_record_path``). The recorder lays down per-tracker flatbuffer
    messages (head / hands / controllers) plus the ``_teleop_control``
    ``MessageChannelTracker`` that captured the operator's START / STOP /
    RESET gestures. TeleopCore's
    :class:`~isaacteleop.deviceio_session.ReplaySession` re-emits all of
    them on the same monotonic-time cadence they were recorded on, so
    :func:`~isaaclab_teleop.poll_control_events` returns the same edges
    here that ``record_demos.py``'s loop saw at recording time.

Gating:
    The env-step loop mirrors ``teleop_se3_agent.py``: each iteration
    calls :meth:`IsaacTeleopDevice.advance` and
    :func:`~isaaclab_teleop.poll_control_events`, gates ``env.step()`` on
    ``ctrl.is_active`` (so pre-START operator setup frames are rendered
    without stepping), and handles mid-demo ``ctrl.should_reset`` events
    by running the full sim/env/teleop reset cycle.
    Recorded controls govern playback by default. For legacy captures started
    locally without recorded START messages, pass ``--start_on_replay`` to start
    at replay startup and resume after each recorded RESET.

End-of-replay termination:
    Five distinct signals end the current run by breaking out of the
    inner loop. ``_run_single_replay`` returns its populated
    :class:`_RunStats`, and the outer batch driver in :func:`main`
    moves on to the next replay (or returns from ``main`` when the
    batch is done; the simulation runtime is closed when ``main`` leaves ``launch_simulation``).
    The signals are:

    1. **The recorded operator STOP**, replayed via the
       ``_teleop_control`` ``MessageChannelTracker`` at the same
       recording-frame index it was captured at -- ``ctrl.is_active``
       transitions True->False on that frame.
    2. **The env's success condition firing for
       ``--num_success_steps`` consecutive steps**, the natural end of
       a ``record_demos.py``-style capture. Post-success MCAP frames
       are operator wind-down (releases, idle drift) that we have no
       use for in replay, so we skip the ``_handle_reset`` cycle the
       live agent would do.
    3. **A task-specific failure term** (``terminated`` or ``truncated``
       from ``env.step``) -- the recorded trajectory did not reproduce;
       the operator has no agency to recover during replay.
    4. **Wall-clock ``--max_replay_duration_s`` safety cap**, for
       recordings that produce neither a STOP, a success, nor a failure
       within the configured window.
    5. **The end of the recorded hand data**, with
       ``--require_hand_replay_data``. The agent counts the capture's
       hand frames before the run and retargets synchronously, so each
       input read consumes one recorded frame. The retargeting graph
       holds its last action once the recording ends; the run ends
       after the counted frames instead of stepping that held action.
       It is a success when an applied action differed from the one
       applied before it, and a failure otherwise. A tracking dropout
       inside the recording does not end the run.

    With ``--num_replays N > 1`` each run is independently terminated by
    one of the signals above; the agent then rebuilds the
    :class:`IsaacTeleopDevice` (reopening the MCAP at frame 0) and runs
    again. The USD stage is loaded only once.

Stats output:
    For Kit, the wall-clock deltas between successive ``env.sim.render()`` calls
    produced during the active window are recorded as a per-rendered-frame
    interval series (N gated renders produce N-1 samples). Pre-START
    render-only frames, warmup ticks, and post-quit render-only
    spin-down are excluded so the numbers reflect the steady-state
    replay workload rather than agent bookkeeping overhead. Per-run samples are summarised into mean / p50 / p90 /
    p95 / p99 / min / max / stddev (under ``cpu_frame_time_ms``) plus
    derived FPS metrics (under ``fps``). Both blocks are reported on
    a **per-render** basis -- ``cpu_frame_time_ms`` is the wall time
    between rendered frames and ``fps`` is the render rate, matching
    what the simulator's HUD shows and what the headset wearer /
    spectator actually perceives during real-time teleop. The two
    blocks stay self-consistent: ``fps.mean`` equals ``1000 /
    cpu_frame_time_ms.mean`` (harmonic mean of FPS = total frames /
    total step time). Each interval is the wall-clock delta between
    successive ``env.sim.render`` calls, so a run needs at least two
    rendered frames during the active window to contribute. The agent
    asserts this per-run inside :func:`_run_single_replay`: if a run
    stepped the env but produced no usable intervals (0 or 1 renders
    -- typically the sim is not rendering, or the active window closed
    too quickly), it raises ``RuntimeError`` immediately, so the
    remaining replays never start and no stdout summary or JSON file
    is written. Partial reports are never emitted: CI relies on
    "no JSON output" as an unambiguous failure signal.
    Every replay reports ``control_frame_time_ms``, measured between
    successive completed control steps. OVXR replay also reports
    ``render_frame_time_ms``, measured between successful frame submissions
    on the render worker during the active replay window. Kitless replay
    leaves Kit's ``cpu_frame_time_ms`` and ``fps`` series empty. Without
    ``--ovxr``, the OVXR render series is also empty.

    Each active iteration also emits one ``GpuStatsProvider.sample()``
    call. The default :class:`NvmlGpuStatsProvider` snapshots GPU
    utilization (%) and used memory (MB) via ``pynvml``, summarised
    under ``gpu_stats`` with the same percentile shape as
    ``cpu_frame_time_ms``. It soft-fails when ``nvidia-ml-py`` is
    missing or the driver is unreachable (``gpu_stats.available =
    false`` + reason). Renderer-specific providers (viewport
    telemetry, Newton, ...) can be slotted in by implementing the
    :class:`GpuStatsProvider` Protocol.

    A multi-run batch aggregates by taking the mean-of-means,
    mean-of-p90s, etc. across runs.

    A one-line-per-run stdout summary is always printed at the end of
    the batch. Pass ``--stats_output_file <path>`` to additionally
    persist the report as JSON. The report also embeds the
    performance- / frame-timing-relevant fields from the env config
    under ``env_cfg`` (sim.dt, sim.render_interval, decimation, ...)
    plus precomputed ``policy_dt_s`` / ``render_dt_s`` /
    ``renders_per_step`` / ``target_policy_hz`` / ``target_render_hz``
    rates so the measured ``cpu_frame_time_ms`` / ``fps`` numbers are
    self-interpreting across machines and configs without
    cross-referencing the env definition. Schema (schema_version 1)::

        {
          "schema_version": 1,
          "task": "IsaacContrib-PickPlace-GR1T2-Abs",
          "replay_file": "/tmp/pickplace_gr1t2.mcap",
          "num_replays": 5,
          "requested_num_replays": 5,
          "batch_complete": true,
          "outcomes": {"success": 4, "failure": 1, "incomplete": 0, "timeout": 0},
          "success_rate": 0.8,
          "env_cfg": {
            "num_envs": 1,
            "decimation": 2,
            "episode_length_s": 20.0,
            "sim": {
              "dt": 0.016666...,
              "render_interval": 2,
              "device": "cuda:0",
              "use_fabric": true,
              "antialiasing_mode": "DLSS"
            },
            "derived": {
              "policy_dt_s": 0.0333..., "render_dt_s": 0.0333...,
              "renders_per_step": 1.0,
              "target_policy_hz": 30.0, "target_render_hz": 30.0
            }
          },
          "runs": [
            {
              "run_index": 0,
              "outcome": "success",
              "active_iterations": 322,
              "rejected_action_frames": 0,
              "last_action_rejection": null,
              "active_duration_s": 21.503,
              "success_step_count": 1,
              "input_exhausted": false,  # true at the end of the recorded hand data
              "replay_complete": false,  # ... when the applied actions changed
              "recorded_hand_frames": null,  # counted with --require_hand_replay_data
              "cpu_frame_time_ms": {  # per-render ms (wall time between sim.render calls)
                "mean": ..., "p50": ..., "p90": ..., "p95": ..., "p99": ...,
                "min": ..., "max": ..., "stddev": ..., "n": ...
              },
              "fps": {  # per-render rate (matches simulator HUD)
                "mean": ..., "min_instantaneous": ..., "max_instantaneous": ...
              },
              "control_frame_time_ms": {<cpu_frame_time_ms shape>},
              "render_frame_time_ms": {<cpu_frame_time_ms shape>},
              "gpu_stats": {
                "backend": "nvml", "available": True,
                "device_index": 0, "device_name": ..., "memory_total_mb": ...,
                "utilization_percent": {<cpu_frame_time_ms shape>},
                "memory_used_mb": {<cpu_frame_time_ms shape>}
              }
            }
          ],
          "aggregate": {
            "cpu_frame_time_ms": {"mean_of_means": ..., "mean_of_p90s": ...,
                                  "mean_of_p99s": ..., "min_overall": ...,
                                  "max_overall": ...},
            "fps": {"mean_of_means": ...}
          }
        }

Exit codes:
    The process exits with a status code that CI can branch on. With
    ``--num_replays N`` the worst-of-N outcome wins (precedence
    ``timeout > failure > incomplete > success``):

    * ``0`` -- every run reproduced the recording (``success_term``
      fired on each run, or with ``--require_hand_replay_data`` each
      run replayed changing actions to the end of the recorded hand data).
    * ``1`` -- one or more runs terminated/truncated mid-trajectory,
      or finished without any explicit terminator firing.
    * ``2`` -- one or more runs hit ``--max_replay_duration_s``.

Warmup:
    Before stepping the env, the agent waits deterministically for the
    simulator to finish loading the USD stage by polling
    ``omni.usd.UsdContext.get_stage_loading_status()`` until no assets
    are pending (bounded by ``--max_stage_load_wait_s`` as a safety net).
    It then pumps a fixed number of additional renderer-settle frames so
    shaders / articulation views finish warming up before any action
    lands. ``--replay_start_delay_s`` is available as an optional
    wall-clock buffer on top of the deterministic wait for hardware
    that needs more grace. During warmup the agent does not call
    :meth:`IsaacTeleopDevice.advance`, so ``ReplaySession.update()``
    does not advance through the MCAP.

XR-active replay:
    Pass ``--cloudxr_env <shorthand-or-path>`` (and optionally
    ``--no-auto_launch_cloudxr``) to auto-spawn the CloudXR runtime and
    engage the simulator's XR pipeline during replay. ``--cloudxr_env`` mirrors
    the flag on ``record_demos.py`` and accepts the same ``cloudxrjs``
    / ``avp`` shorthands. This is required (not optional) for two
    distinct reasons:

    A. **Performance parity with live teleop.** A pure-replay run (no
       XR, no CloudXR) skips the entire simulator XR rendering pipeline,
       so frame timings, render load, GPU/CPU contention, and any
       XR-side bottlenecks do not appear -- a captured trajectory
       that replayed at 90Hz under those conditions could easily run
       at 30Hz once XR is actually active. For perf regression or
       benchmarking the replay loop must reproduce the same simulator
       configuration the original recording ran under.

    B. **Correct ``world_T_anchor`` for playback.** The recorded
       tracker stream (head / hands / controllers) lives in
       OpenXR-local space; the world-frame poses the env consumes
       come from ``world_T_anchor @ oxr_pose``. With XR active,
       :class:`~isaaclab_teleop.xr_anchor_manager.XrAnchorManager` resolves
       ``world_T_anchor`` through ``XrAnchorSynchronizer`` (the same
       path used at record time), so the live anchor semantics --
       including any dynamic-anchor following of a prim and runtime
       recentering -- are reproduced. Without XR active, the manager
       falls back to the static :class:`~isaaclab_teleop.XrCfg`
       values, which only happen to match record-time semantics when
       the anchor never moved.

    The full incantation also needs the launcher's ``--xr`` flag
    plus a few simulator-side carb settings to flip the AR profile and
    load the teleop XR bridge (the replay path skips both for the
    headless-CI default; we have not yet promoted them to a single
    ``--xr_active`` knob)::

        uv run python teleop_replay_agent.py \\
            --task <task> --replay_file <X.mcap> \\
            --xr --device cuda:0 \\
            --cloudxr_env cloudxrjs \\
            --kit_args="--/xr/profile/ar/enabled=true \\
                        --enable isaacsim.kit.xr.teleop.bridge \\
                        --/persistent/xr/openxr/disableInputBindings=true"

    The headset is purely a viewer / anchor source -- the recorded MCAP
    remains the sole source of action; live controller input from the
    spectator's headset does not displace the replayed trajectory.

    Multi-run note: ``--num_replays > 1`` IS supported in XR-active
    mode. The CloudXR runtime is launched once at the agent (batch)
    scope and shared across runs (``_maybe_launch_cloudxr``); each
    per-run :class:`~isaaclab_teleop.IsaacTeleopDevice` is constructed
    with ``auto_launch_cloudxr=False`` so the per-run lifecycle does
    not stop the runtime on teardown. Only the per-run
    ``TeleopSession`` is torn down between replays; the OpenXR
    instance/session stay alive.
"""

import argparse
import json
import logging
import os
import signal
import statistics
import sys
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import gymnasium as gym
import torch
from isaaclab_isaacsim.renderers import IsaacRtxRendererGlobalSettingsCfg

from isaaclab.app import add_launcher_args, launch_simulation, validate_launch
from isaaclab.cli import load_external_tasks
from isaaclab.devices.openxr import remove_camera_configs
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.utils._manual_success import _prepare_success_term
from isaaclab.utils import replace
from isaaclab.utils.version import has_kit

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg, setup_preset_cli

from .. import (
    CLOUDXR_AVP_ENV,
    CLOUDXR_JS_ENV,
    CLOUDXR_STANDALONE_ENV,
    OvLibrariesXrCameraFeedCfg,
)
from ..action_policy import initial_hand_tracking_issue, prepare_teleop_action
from ._ovxr_launch import (
    add_ovxr_presentation_args,
    prepare_ovxr_launch,
    reject_ovxr_runtime_conflicts,
    resolve_ovxr_camera_feeds,
    validate_ovxr_presentation_args,
)
from ._ovxr_presentation import OvxrPresentation, admit_reset_publication, update_idle_presentation
from ._ovxr_runtime import RENDERER_ATTACH_TIMEOUT_S, requires_hard_sim_reset

logger = logging.getLogger(__name__)

args_cli: argparse.Namespace
"""Parsed command line, set by :func:`_parse_args`."""
hydra_overrides: list[str]


if TYPE_CHECKING:
    from .. import IsaacTeleopDevice


def create_isaac_teleop_device(*args, **kwargs) -> "IsaacTeleopDevice":
    """Create the replay's Isaac Capture device.

    The device modules are imported on first use, as in the live agent, so that importing this
    entrypoint does not load ``omni`` packages before the launcher bootstraps Kit.
    """
    from .. import create_isaac_teleop_device as create

    return create(*args, **kwargs)


def poll_control_events(device: "IsaacTeleopDevice"):
    """Poll the device's control events; imported on first use like :func:`create_isaac_teleop_device`."""
    from .. import poll_control_events as poll

    return poll(device)


def _build_parser() -> argparse.ArgumentParser:
    """Build workflow and simulation launcher arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Replay a captured Isaac Capture MCAP session against an Isaac Lab environment. "
            "CI/automation entry point; for interactive teleoperation see teleop_se3_agent.py."
        )
    )
    parser.add_argument("--task", type=str, required=True, help="Name of the task.")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
    parser.add_argument(
        "--ovxr", action="store_true", help="Present recorded motion through kitless OVXR; input stays MCAP."
    )
    add_ovxr_presentation_args(parser)
    parser.add_argument(
        "--ovxr_session_mode",
        choices=("ar", "vr"),
        default="ar",
        help="OVXR session mode. Defaults to 'ar'; pass 'vr' for an opaque background.",
    )
    parser.add_argument(
        "--replay_file",
        type=str,
        required=True,
        help="Absolute path to the Isaac Capture MCAP capture to replay.",
    )
    parser.add_argument(
        "--start_on_replay",
        action="store_true",
        help="Start automatically at startup and after RESET for legacy captures without recorded START messages.",
    )
    parser.add_argument(
        "--require_hand_replay_data",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "End the run at the end of the capture's recorded hand data instead of stepping the held last"
            " action, and report it as a success when the applied actions changed, otherwise as a failure. The"
            " run retargets synchronously unless the task selects a mode, so that each step consumes exactly one"
            " recorded frame, and a capture without a two-hand frame is rejected. For replay acceptance checks"
            " that do not depend on the task's success condition."
        ),
    )
    parser.add_argument(
        "--num_success_steps",
        type=int,
        default=1,
        help=(
            "Number of consecutive steps the task success term must hold before declaring success and"
            " ending the run. Mirrors the equivalent flag in record_demos.py."
        ),
    )
    parser.add_argument(
        "--max_replay_duration_s",
        type=float,
        default=600.0,
        help=(
            "Maximum wall-clock seconds to keep a single replay running before ending it with the"
            " ``timeout`` outcome, measured from the end of the warmup window. Safety net for"
            " malformed MCAPs that omit the operator's STOP gesture -- with a clean recording the"
            " agent ends the run on the replayed STOP edge well before this cap. Applies per run when"
            " ``--num_replays > 1``. Default is 600s (10 min)."
        ),
    )
    parser.add_argument(
        "--num_replays",
        type=int,
        default=1,
        help=(
            "Number of times to replay the MCAP back-to-back. Each replay rebuilds the IsaacTeleopDevice"
            " (re-opens the MCAP at frame 0) and resets the env in place without reloading the simulator;"
            " the CloudXR runtime and the OpenXR session stay alive across runs so subsequent replays"
            " start ~instantly. Per-run and aggregated success/failure rates are reported in the stats"
            " summary; the exit code reflects the worst outcome across runs. Default 1."
        ),
    )
    parser.add_argument(
        "--stats_output_file",
        type=str,
        default=None,
        help=(
            "Optional path to write a JSON stats report (CPU frame time, FPS, outcome) to after the"
            " run(s) complete. When omitted only a stdout summary is printed. Schema is documented"
            " in the 'Stats output' section of the script's module docstring."
        ),
    )
    parser.add_argument(
        "--replay_start_delay_s",
        type=float,
        default=0.0,
        help=(
            "Optional wall-clock buffer added on top of the deterministic stage-load wait."
            " The agent always blocks until omni.usd reports no assets pending and then renders a"
            " fixed number of settle frames before consuming MCAP frames; this flag inserts an"
            " additional render-only window after that if the deterministic check is not enough"
            " for a given hardware/asset combination. Default is 0s -- bump it if you still see"
            " a race after the deterministic wait."
        ),
    )
    parser.add_argument(
        "--max_stage_load_wait_s",
        type=float,
        default=300.0,
        help=(
            "Safety cap on how long to wait for omni.usd to finish loading the stage before"
            " proceeding anyway. Hit only when something is misconfigured (missing asset, slow"
            " Nucleus, etc.); a warning is logged and replay continues. Default is 300s."
        ),
    )
    parser.add_argument(
        "--cloudxr_env",
        type=str,
        default=None,
        help=(
            "Path to a CloudXR ``.env`` file, or a shorthand: 'cloudxrjs' (Quest/Pico) or 'avp'"
            " (Apple Vision Pro). Default is None -- CloudXR is not launched. Pair with"
            " the launcher's ``--xr`` and simulator-side AR-profile settings for spectate-on-headset"
            " replay; see the script docstring for the full command."
        ),
    )
    parser.add_argument(
        "--auto_launch_cloudxr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Auto-launch the CloudXR runtime when ``--cloudxr_env`` is set. Use"
            " ``--no-auto_launch_cloudxr`` to skip the launch (e.g. when running the"
            " runtime externally). Ignored when ``--cloudxr_env`` is omitted."
        ),
    )
    parser.add_argument(
        "--enable_debug_visualization",
        action="store_true",
        default=False,
        help="Enable hand joint and controller aim debug visualization at session start (Isaac Capture only).",
    )
    parser.add_argument(
        "--disable_external_cameras",
        action="store_true",
        default=False,
        help=(
            "Disable external camera rendering. External cameras render by default so the replay mimics"
            " the production teleop env; pass this flag to strip camera sensors for a lighter headless"
            " replay."
        ),
    )
    add_launcher_args(parser)
    return parser


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` (default ``sys.argv[1:]``) into :data:`args_cli` and :data:`hydra_overrides`."""
    global args_cli, hydra_overrides
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    parser = _build_parser()
    # forward unrecognized args as Hydra-style task config overrides
    args_cli, hydra_overrides = setup_preset_cli(parser)
    validate_ovxr_presentation_args(parser, args_cli, using_ovxr=args_cli.ovxr)
    sys.argv = [sys.argv[0]] + hydra_overrides

    # Enable external camera rendering by default so the replay mimics the production teleop env (perf
    # parity with live camera rendering); ``--disable_external_cameras`` turns it off. The
    # ``--enable_cameras`` CLI flag was removed in Isaac Lab 3.0 (see #6656), so pass the intent to
    # the launcher; this selects a camera-rendering experience that provides RTX/DLSS.
    # Everywhere else we read ``args_cli.disable_external_cameras`` directly.
    args_cli.enable_cameras = not args_cli.disable_external_cameras
    # The task's physics, cameras and visualizers decide whether Kit runs; the stage-load wait and the RTX
    # settings below run only when it does, so headless replay also works on kitless backends.

    # Resolve CLI profile names once; runtime construction receives a path or None.
    if args_cli.ovxr and args_cli.cloudxr_env is None:
        args_cli.cloudxr_env = "cloudxrjs"
    if args_cli.cloudxr_env is not None:
        if not args_cli.cloudxr_env.strip() or args_cli.cloudxr_env.lower() == "none":
            args_cli.cloudxr_env = None
        else:
            args_cli.cloudxr_env = {
                "cloudxrjs": CLOUDXR_JS_ENV,
                "avp": CLOUDXR_AVP_ENV,
                "standalone": CLOUDXR_STANDALONE_ENV,
            }.get(args_cli.cloudxr_env.lower(), args_cli.cloudxr_env)
    return args_cli


# ----------------------------------------------------------------------
# Perf stats: per-run collection + multi-run reporting
# ----------------------------------------------------------------------

_STATS_SCHEMA_VERSION = 1
"""Bump when the JSON shape produced by :func:`_build_report` changes in a
non-additive way (renamed / removed keys). Additive changes (new optional
keys) do not require a bump."""


class _SubmittedFrameTimings:
    """Collect render-worker submission intervals during one replay."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timestamps: list[float] | None = None

    def start(self) -> None:
        with self._lock:
            self._timestamps = []

    def record_submission(self) -> None:
        with self._lock:
            if self._timestamps is not None:
                self._timestamps.append(time.perf_counter())

    def finish(self, end_s: float | None) -> list[float]:
        # Detach the buffer before calculating intervals so the render worker can continue.
        with self._lock:
            timestamps, self._timestamps = self._timestamps or [], None
        if end_s is None:
            return []
        active = (timestamp for timestamp in timestamps if timestamp <= end_s)
        return [(end - start) * 1000.0 for start, end in pairwise(active)]


@dataclass
class _RunStats:
    """Per-replay performance + outcome record.

    ``active_frame_times_ms`` is the per-rendered-frame series: wall-clock
    deltas between successive :meth:`SimulationContext.render` calls
    produced from inside ``env.step`` during the active window
    (post-START, pre-terminator). Pre-START render-only frames, warmup
    ticks, and post-quit render-only spin-down are excluded so the
    stats reflect the steady-state replay workload, not agent
    bookkeeping. This is the source of ``cpu_frame_time_ms`` and ``fps``
    in the JSON report.

    ``active_iterations`` counts ``env.step`` calls during the active
    window and backs the same-named field in the JSON report.

    ``active_render_calls`` counts gated ``env.sim.render`` invocations.
    :func:`_assert_run_measured` uses it in its diagnostic message to
    distinguish "shim never fired" (0 calls) from "rendered only once"
    (1 call); both are measurement failures because at least two
    renders are required to produce a usable interval (N renders yield
    N-1 intervals).
    """

    outcome: str = "incomplete"  # "success" | "failure" | "incomplete" | "timeout"
    active_frame_times_ms: list[float] = field(default_factory=list)
    control_frame_times_ms: list[float] = field(default_factory=list)
    render_frame_times_ms: list[float] = field(default_factory=list)
    active_iterations: int = 0
    rejected_action_frames: int = 0
    last_action_rejection: str | None = None
    active_render_calls: int = 0
    active_duration_s: float = 0.0
    success_step_count: int = 0  # final consecutive-success counter at terminator
    # Filled in at run end from ``GpuStatsProvider.summary()``.
    # Defaults to ``{}`` so a run that never reached the active loop
    # produces a missing-but-not-None ``"gpu_stats"`` slot.
    gpu_stats: dict = field(default_factory=dict)
    input_exhausted: bool = False  # the recorded hand data ended (``--require_hand_replay_data``)
    replay_complete: bool = False  # ... after the applied actions changed
    recorded_hand_frames: int | None = None  # the capture's hand frames, counted for that option

    def to_dict(self, run_index: int) -> dict:
        return {
            "run_index": run_index,
            "outcome": self.outcome,
            "active_iterations": self.active_iterations,
            "rejected_action_frames": self.rejected_action_frames,
            "last_action_rejection": self.last_action_rejection,
            "active_duration_s": round(self.active_duration_s, 6),
            "success_step_count": self.success_step_count,
            "cpu_frame_time_ms": _compute_frame_stats(self.active_frame_times_ms),
            "fps": _compute_fps_stats(self.active_frame_times_ms),
            "control_frame_time_ms": _compute_frame_stats(self.control_frame_times_ms),
            "render_frame_time_ms": _compute_frame_stats(self.render_frame_times_ms),
            "gpu_stats": self.gpu_stats,
            "input_exhausted": self.input_exhausted,
            "replay_complete": self.replay_complete,
            "recorded_hand_frames": self.recorded_hand_frames,
        }


def _compute_frame_stats(samples_ms: list[float]) -> dict:
    """Compute summary stats for a list of frame intervals (in ms).

    Uses :func:`statistics.quantiles` with ``n=100, method="inclusive"`` so
    the result is a stable in-process measurement with no numpy dependency.
    The 99 quantile cut-points returned by ``quantiles`` are interpreted as
    p1..p99; we sample p50 / p90 / p95 / p99 plus mean / min / max /
    stddev / n. Handles empty (``n=0``, all numeric fields ``None``) and
    single-sample (``n=1``, all numeric fields equal to the single sample,
    ``stddev=0.0``) inputs without raising.
    """
    n = len(samples_ms)
    if n == 0:
        return {
            "mean": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "min": None,
            "max": None,
            "stddev": None,
            "n": 0,
        }
    sample_min = min(samples_ms)
    sample_max = max(samples_ms)
    sample_mean = statistics.fmean(samples_ms)
    if n == 1:
        return {
            "mean": sample_mean,
            "p50": samples_ms[0],
            "p90": samples_ms[0],
            "p95": samples_ms[0],
            "p99": samples_ms[0],
            "min": sample_min,
            "max": sample_max,
            "stddev": 0.0,
            "n": 1,
        }
    # quantiles(n=100) returns 99 cut points; cuts[i] is the (i+1)-th percentile.
    cuts = statistics.quantiles(samples_ms, n=100, method="inclusive")
    return {
        "mean": sample_mean,
        "p50": cuts[49],
        "p90": cuts[89],
        "p95": cuts[94],
        "p99": cuts[98],
        "min": sample_min,
        "max": sample_max,
        "stddev": statistics.stdev(samples_ms),
        "n": n,
    }


def _compute_fps_stats(samples_ms: list[float]) -> dict:
    """Compute FPS stats from per-rendered-frame intervals (in ms).

    All three fields are derived from the same ``samples_ms`` series
    that feeds ``cpu_frame_time_ms`` and stay self-consistent with it:
    ``mean == 1000 / cpu_frame_time_ms.mean`` (harmonic mean of FPS =
    total frames / total step time). The harmonic mean avoids the
    upward bias of arithmetic-mean-of-instantaneous-FPS (dominated by
    the fastest frames) and the downward bias of
    ``n / active_duration_s`` (dragged down by inter-step bookkeeping).

    ``min_instantaneous`` and ``max_instantaneous`` are derived from
    the slowest / fastest individual rendered frame respectively.
    """
    n = len(samples_ms)
    if n == 0:
        return {"mean": None, "min_instantaneous": None, "max_instantaneous": None}
    sample_mean_ms = statistics.fmean(samples_ms)
    sample_max_ms = max(samples_ms)
    sample_min_ms = min(samples_ms)
    return {
        "mean": 1000.0 / sample_mean_ms if sample_mean_ms > 0 else None,
        "min_instantaneous": 1000.0 / sample_max_ms if sample_max_ms > 0 else None,
        "max_instantaneous": 1000.0 / sample_min_ms if sample_min_ms > 0 else None,
    }


# =============================================================================
# GPU statistics
# =============================================================================
#
# ``GpuStatsProvider`` is the modularity seam. The agent constructs a
# provider at the start of each run, calls :meth:`sample` once per
# active iteration, and consumes :meth:`summary` at run end to embed
# the resulting dict under ``"gpu_stats"`` in the per-run report.
#
# ``NvmlGpuStatsProvider`` (default) is renderer-agnostic: it queries
# NVML directly via ``pynvml`` and works wherever an NVIDIA driver is
# installed -- no simulator dependency, no CUDA context needed. If you
# swap the renderer out (e.g. move to a non-simulator visualization),
# this provider still works.
#
# To add a renderer-specific provider in the future (viewport
# telemetry, Newton, etc.), define a class with the same
# ``sample`` / ``summary`` signature and instantiate it inside
# ``_run_single_replay`` in place of ``NvmlGpuStatsProvider``.


@runtime_checkable
class GpuStatsProvider(Protocol):
    """Per-run GPU telemetry source.

    Renderer-agnostic interface for sampling GPU state during a
    replay. Implementations are expected to be cheap on
    :meth:`sample` (<<1 ms; the agent calls it once per active
    iteration in the hot path) and to return a JSON-serializable
    dict from :meth:`summary` matching the shape documented on the
    concrete impl.
    """

    def sample(self) -> None:
        """Snapshot current GPU state. Called once per active iteration."""
        ...

    def summary(self) -> dict:
        """Return the aggregated stats fragment for the run, embedded
        as the ``"gpu_stats"`` value in the run's report dict."""
        ...


class NvmlGpuStatsProvider:
    """NVML-backed :class:`GpuStatsProvider`.

    Snapshots GPU utilization (%) and used memory (MB) for one
    device per :meth:`sample` call via ``pynvml``. Per-call cost is
    <100 us so per-frame sampling is fine at any realistic frame
    rate. Soft-fails when ``pynvml`` is missing or initialization
    fails (no NVIDIA driver, etc.); :meth:`sample` is then a no-op
    and :meth:`summary` reports the failure reason.

    Args:
        device_index: NVML device index (typically 0 for the
            workstation's primary GPU). Defaults to 0.

    Summary shape on success::

        {
          "backend": "nvml",
          "available": True,
          "device_index": 0,
          "device_name": "NVIDIA GeForce RTX 4090",
          "memory_total_mb": 24564.0,
          "utilization_percent": {<frame_stats shape>},
          "memory_used_mb": {<frame_stats shape>}
        }

    On failure the ``"backend"`` / ``"available"`` fields are still
    present plus a ``"reason"`` string.
    """

    def __init__(self, device_index: int = 0):
        self._device_index = device_index
        self._available = False
        self._reason: str | None = None
        self._device_name: str | None = None
        self._memory_total_mb: float | None = None
        self._util_samples: list[float] = []
        self._mem_used_samples_mb: list[float] = []
        try:
            import pynvml

            self._pynvml = pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._memory_total_mb = pynvml.nvmlDeviceGetMemoryInfo(self._handle).total / (1024 * 1024)
            # nvmlDeviceGetName returns bytes on older bindings and str on newer ones; coerce both.
            name = pynvml.nvmlDeviceGetName(self._handle)
            self._device_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
            self._available = True
        except ImportError:
            self._reason = "pynvml not installed (`pip install nvidia-ml-py` to enable)"
        except Exception as exc:
            self._reason = f"NVML init failed: {exc}"

    def sample(self) -> None:
        if not self._available:
            return
        try:
            util = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._util_samples.append(float(util.gpu))
            self._mem_used_samples_mb.append(mem.used / (1024 * 1024))
        except Exception:
            # Transient NVML query failures shouldn't kill the replay loop;
            # missing samples are reflected in the final ``n`` count.
            pass

    def summary(self) -> dict:
        if not self._available:
            return {"backend": "nvml", "available": False, "reason": self._reason}
        return {
            "backend": "nvml",
            "available": True,
            "device_index": self._device_index,
            "device_name": self._device_name,
            "memory_total_mb": round(self._memory_total_mb, 1) if self._memory_total_mb is not None else None,
            "utilization_percent": _compute_frame_stats(self._util_samples),
            "memory_used_mb": _compute_frame_stats(self._mem_used_samples_mb),
        }


def _extract_env_perf_cfg(env_cfg) -> dict:
    """Extract the env-config fields that govern replay performance and frame timing.

    Captures the inputs that determine ``env.step`` cadence and the
    simulator's render cadence so the JSON report is self-contained for cross-machine /
    cross-config perf comparisons -- without these the
    ``cpu_frame_time_ms`` / ``fps`` numbers cannot be interpreted, because
    the same recording at ``sim.dt=1/60`` vs ``sim.dt=1/120`` reports the
    same FPS for very different real-time workloads.

    The ``derived`` block precomputes the rates the module docstring
    otherwise asks the reader to derive manually (e.g.
    ``renders_per_step = decimation / render_interval`` is the HUD
    multiplier called out in :func:`_compute_fps_stats`).

    All field accesses are defensive (``_safe`` returns ``None`` when the
    parent object or attribute is missing) so non-standard env_cfg
    subclasses degrade to ``None`` for missing fields instead of crashing
    the whole report.
    """

    def _safe(obj, attr, cast=None):
        """Return ``cast(obj.attr)`` or ``None`` when ``obj`` / the attr is missing."""
        if obj is None:
            return None
        value = getattr(obj, attr, None)
        if value is None:
            return None
        return cast(value) if cast is not None else value

    sim = getattr(env_cfg, "sim", None)
    scene = getattr(env_cfg, "scene", None)
    render = getattr(sim, "render", None) if sim is not None else None

    sim_dt = _safe(sim, "dt", float)
    render_interval = _safe(sim, "render_interval", int)
    decimation = _safe(env_cfg, "decimation", int)
    episode_length_s = _safe(env_cfg, "episode_length_s", float)
    num_envs = _safe(scene, "num_envs", int)

    policy_dt_s = sim_dt * decimation if sim_dt is not None and decimation is not None else None
    render_dt_s = sim_dt * render_interval if sim_dt is not None and render_interval is not None else None
    renders_per_step = (
        decimation / render_interval if decimation is not None and render_interval not in (None, 0) else None
    )
    target_policy_hz = 1.0 / policy_dt_s if policy_dt_s not in (None, 0) else None
    target_render_hz = 1.0 / render_dt_s if render_dt_s not in (None, 0) else None

    return {
        "num_envs": num_envs,
        "decimation": decimation,
        "episode_length_s": episode_length_s,
        "sim": {
            "dt": sim_dt,
            "render_interval": render_interval,
            "device": _safe(sim, "device", str),
            "use_fabric": _safe(sim, "use_fabric", bool),
            "antialiasing_mode": _safe(render, "antialiasing_mode"),
        },
        "derived": {
            "policy_dt_s": policy_dt_s,
            "render_dt_s": render_dt_s,
            "renders_per_step": renders_per_step,
            "target_policy_hz": target_policy_hz,
            "target_render_hz": target_render_hz,
        },
    }


def _assert_run_measured(stats: _RunStats, run_index: int) -> None:
    """Raise ``RuntimeError`` if ``stats`` produced no usable per-render
    interval samples. See the module docstring for the no-partial-reports
    rationale; called at the end of :func:`_run_single_replay`.
    """
    if stats.active_iterations and not stats.active_frame_times_ms:
        raise RuntimeError(
            f"Run {run_index} produced no usable frame intervals: "
            f"{stats.active_iterations} env.step iterations and "
            f"{stats.active_render_calls} env.sim.render call(s) -- at least 2 "
            "renders are required per run. Check that the sim is rendering "
            "(headless mode with rendering disabled is unsupported). Aborting "
            "the batch without writing a report."
        )


def _build_report(args, env_cfg, all_runs: list[_RunStats]) -> dict:
    """Build the structured JSON report dict from a list of completed runs."""
    outcomes_count = {"success": 0, "failure": 0, "incomplete": 0, "timeout": 0}
    for r in all_runs:
        outcomes_count[r.outcome] = outcomes_count.get(r.outcome, 0) + 1

    total = max(len(all_runs), 1)
    success_rate = outcomes_count.get("success", 0) / total

    env_perf_cfg = _extract_env_perf_cfg(env_cfg) if env_cfg is not None else None

    run_dicts = [r.to_dict(i) for i, r in enumerate(all_runs)]

    return {
        "schema_version": _STATS_SCHEMA_VERSION,
        "task": args.task,
        "replay_file": args.replay_file,
        "num_replays": len(all_runs),
        "requested_num_replays": args.num_replays,
        "batch_complete": len(all_runs) == args.num_replays,
        "outcomes": outcomes_count,
        "success_rate": success_rate,
        "env_cfg": env_perf_cfg,
        "runs": run_dicts,
        "aggregate": _aggregate_runs(run_dicts),
    }


def _aggregate_runs(run_dicts: list[dict]) -> dict:
    """Aggregate per-run CPU / FPS stats across a multi-run batch.

    Returns ``mean_of_means``, ``mean_of_p90s``, etc. so reviewers can scan
    a one-line summary without recomputing from individual runs. Runs that
    produced no active frames (e.g. the recording never reached START)
    contribute no samples and are skipped for that field; if no run had
    samples the aggregate value is ``None``.
    """

    def _gather(key_path: list[str]) -> list[float]:
        out: list[float] = []
        for run in run_dicts:
            value = run
            for key in key_path:
                if value is None:
                    break
                value = value.get(key) if isinstance(value, dict) else None
            if isinstance(value, (int, float)):
                out.append(float(value))
        return out

    def _mean_or_none(values: list[float]) -> float | None:
        return statistics.fmean(values) if values else None

    def _min_or_none(values: list[float]) -> float | None:
        return min(values) if values else None

    def _max_or_none(values: list[float]) -> float | None:
        return max(values) if values else None

    return {
        "cpu_frame_time_ms": {
            "mean_of_means": _mean_or_none(_gather(["cpu_frame_time_ms", "mean"])),
            "mean_of_p90s": _mean_or_none(_gather(["cpu_frame_time_ms", "p90"])),
            "mean_of_p99s": _mean_or_none(_gather(["cpu_frame_time_ms", "p99"])),
            "min_overall": _min_or_none(_gather(["cpu_frame_time_ms", "min"])),
            "max_overall": _max_or_none(_gather(["cpu_frame_time_ms", "max"])),
        },
        "fps": {
            "mean_of_means": _mean_or_none(_gather(["fps", "mean"])),
        },
        "gpu_stats": {
            "utilization_percent": {
                "mean_of_means": _mean_or_none(_gather(["gpu_stats", "utilization_percent", "mean"])),
                "mean_of_p90s": _mean_or_none(_gather(["gpu_stats", "utilization_percent", "p90"])),
                "max_overall": _max_or_none(_gather(["gpu_stats", "utilization_percent", "max"])),
            },
            "memory_used_mb": {
                "mean_of_means": _mean_or_none(_gather(["gpu_stats", "memory_used_mb", "mean"])),
                "mean_of_p90s": _mean_or_none(_gather(["gpu_stats", "memory_used_mb", "p90"])),
                "max_overall": _max_or_none(_gather(["gpu_stats", "memory_used_mb", "max"])),
            },
        },
    }


def _print_stdout_summary(report: dict) -> None:
    """Print a one-line-per-run summary plus an aggregate line to stdout."""
    runs = report.get("runs", [])
    total = report.get("num_replays", len(runs))

    def _fmt(value: float | None, suffix: str = "") -> str:
        return f"{value:.2f}{suffix}" if isinstance(value, (int, float)) else "n/a"

    def _gpu_segment(gpu_stats: dict) -> str:
        """Render a compact GPU summary suffix, or empty when unavailable."""
        if not isinstance(gpu_stats, dict) or not gpu_stats.get("available"):
            return ""
        util = gpu_stats.get("utilization_percent") or {}
        mem = gpu_stats.get("memory_used_mb") or {}
        return f" | gpu={_fmt(util.get('mean'), '%')} mem={_fmt(mem.get('max'), 'MB')}"

    print("--- Replay stats ---")
    # Echo the perf-relevant env-config inputs (sim.dt, render_interval,
    # decimation, target rates) before the per-run lines so CI log readers
    # can interpret the measured FPS / frame times without opening the
    # JSON report. Mirrors the ``env_cfg`` block emitted in the report.
    env_cfg_info = report.get("env_cfg")
    if isinstance(env_cfg_info, dict):
        sim_info = env_cfg_info.get("sim") or {}
        derived_info = env_cfg_info.get("derived") or {}

        # Render ``None`` as ``"n/a"`` for fields we don't run through ``_fmt``
        # (which already does this for floats) so the Env timing line is
        # consistent end-to-end. Integers like ``decimation`` /
        # ``render_interval`` need their own helper because ``_fmt`` would
        # format them as floats (``2.00``), which is ugly.
        def _or_na(value: object) -> str:
            return "n/a" if value is None else str(value)

        sim_dt_str = f"{sim_info['dt']:.4f}s" if isinstance(sim_info.get("dt"), (int, float)) else "n/a"
        print(
            f"Env timing: num_envs={_or_na(env_cfg_info.get('num_envs'))}"
            f" decimation={_or_na(env_cfg_info.get('decimation'))}"
            f" sim.dt={sim_dt_str}"
            f" render_interval={_or_na(sim_info.get('render_interval'))}"
            f" | target_policy_hz={_fmt(derived_info.get('target_policy_hz'))}"
            f" target_render_hz={_fmt(derived_info.get('target_render_hz'))}"
            f" renders/step={_fmt(derived_info.get('renders_per_step'))}"
        )
    for run in runs:
        idx = run["run_index"] + 1
        cpu = run["cpu_frame_time_ms"]
        fps = run["fps"]
        print(
            f"Replay {idx}/{total}: outcome={run['outcome']}"
            f" | frames={run['active_iterations']}"
            f" | active={run['active_duration_s']:.2f}s"
            f" | mean={_fmt(cpu['mean'], 'ms')}"
            f" p90={_fmt(cpu['p90'], 'ms')}"
            f" p99={_fmt(cpu['p99'], 'ms')}"
            f" | mean_fps={_fmt(fps['mean'])}"
            f"{_gpu_segment(run.get('gpu_stats', {}))}"
        )

    succ = report["outcomes"].get("success", 0)
    agg = report["aggregate"]
    agg_gpu = agg.get("gpu_stats", {})
    agg_util = agg_gpu.get("utilization_percent", {}) if isinstance(agg_gpu, dict) else {}
    agg_mem = agg_gpu.get("memory_used_mb", {}) if isinstance(agg_gpu, dict) else {}
    print(
        f"Aggregate: success_rate={succ}/{total} ({report['success_rate']:.2f})"
        f" | mean_fps={_fmt(agg['fps']['mean_of_means'])}"
        f" | mean_p90={_fmt(agg['cpu_frame_time_ms']['mean_of_p90s'], 'ms')}"
        f" | mean_gpu={_fmt(agg_util.get('mean_of_means'), '%')}"
        f" | max_mem={_fmt(agg_mem.get('max_overall'), 'MB')}"
    )


def _write_json_report(path: str, report: dict) -> None:
    """Persist the report to ``path`` as a UTF-8 JSON file (pretty-printed)."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=False)
        fh.write("\n")
    print(f"Stats report written to {path}")


def _exit_code_for_outcomes(all_runs: list[_RunStats]) -> int:
    """Map the worst-of-N replay outcome to a CI-friendly exit code.

    Precedence: ``timeout`` > ``failure`` > ``incomplete`` > ``success``.
    Any single bad run fails the whole batch; timeouts get their own code
    so CI can distinguish a perf cliff from a broken trajectory.
    """
    if not all_runs:
        return 1
    outcomes = {r.outcome for r in all_runs}
    if outcomes <= {"success"}:
        return 0
    if "timeout" in outcomes:
        return 2
    return 1  # any "failure" or "incomplete"


def _maybe_launch_cloudxr(cloudxr_env_path: str | None, auto_launch: bool):
    """Launch a CloudXR runtime owned at the agent (batch) scope.

    The CloudXR runtime is process-scoped, not session-scoped: tearing it
    down between teleop sessions in the same simulator process severs the
    OpenXR runtime IPC, so the next session's ``xrCreateInstance`` fails
    with ``XR_ERROR_RUNTIME_UNAVAILABLE`` and the XR pipeline hangs. To
    support multi-run XR replay we hoist CloudXR ownership out of the
    per-run :class:`~isaaclab_teleop.session_lifecycle.TeleopSessionLifecycle`
    (which would otherwise stop it on every device teardown) into the
    agent. Each replay's ``IsaacTeleopDevice`` is constructed with
    ``auto_launch_cloudxr=False`` so the lifecycle leaves the runtime
    alone; the agent terminates the launcher in its ``finally`` block.

    Mirrors the gating in :meth:`TeleopSessionLifecycle._ensure_cloudxr_runtime`
    (``--cloudxr_env`` set, ``--auto_launch_cloudxr`` enabled,
    ``ISAACLAB_CXR_SKIP_AUTOLAUNCH=1`` env var not set) so behavior parity
    is preserved.

    Args:
        cloudxr_env_path: Resolved CloudXR ``.env`` file path, or ``None``
            to skip launching.
        auto_launch: Whether to honor the request (mirrors
            ``--auto_launch_cloudxr``).

    Returns:
        The launched ``CloudXRLauncher`` instance, or ``None`` when
        nothing should be launched. Caller is responsible for calling
        ``.stop()`` at the end of the batch.
    """
    if cloudxr_env_path is None or not auto_launch:
        return None

    if os.environ.get("ISAACLAB_CXR_SKIP_AUTOLAUNCH", "").strip() == "1":
        logger.info("CloudXR auto-launch skipped (ISAACLAB_CXR_SKIP_AUTOLAUNCH=1)")
        return None

    from isaacteleop.cloudxr import CloudXRLauncher

    from .. import cloudxr_eula_accepted

    launcher = CloudXRLauncher(
        install_dir=str(Path.home() / ".cloudxr"),
        env_config=cloudxr_env_path,
        accept_eula=cloudxr_eula_accepted(),
    )
    logger.info("CloudXR runtime launched (process-scoped, shared across replays)")
    return launcher


def _prepare_env_cfg(
    task: str,
    num_envs: int,
    device: str,
    overrides: Sequence[str] = (),
) -> tuple[ManagerBasedRLEnvCfg, object | None, tuple[OvLibrariesXrCameraFeedCfg, ...]]:
    """Build and tweak an env config suitable for non-interactive replay.

    Mirrors the env-config mutations performed by ``record_demos.py``'s
    :func:`create_environment_config`:

    * The ``success`` term is extracted and replaced by an inert term so the
      script can drive success detection (and the matching reset cycle)
      explicitly via :func:`_process_success_condition`, gated by
      ``--num_success_steps``. This matches record_demos.py's pattern of
      manually counting consecutive success steps before resetting.
    * The ``time_out`` term is cleared for the same reason it is cleared in
      :mod:`isaaclab_teleop.entrypoints.record_demos` and
      :file:`scripts/imitation_learning/robomimic/play.py`: a recorded
      trajectory often exceeds ``episode_length_s`` (pick-place is 20s by
      default; a successful operator demo can easily run 25-30s). With the
      term active, the env auto-truncates partway through the MCAP, resets
      to the default pose, and the remainder of the recorded actions get
      retargeted against the freshly-reset robot -- which manifests as
      "robot moves correctly for a bit, then snaps back / acts wrong."
      The recorder itself did not run with ``time_out`` enabled, so
      reproducing record-time semantics requires clearing it here too.
    * Other failure terms (e.g. ``object_dropping``, ``object_too_far``)
      are left active. ``env.step`` then auto-invokes ``_reset_idx`` for any
      env whose termination fires; the main loop detects this via the
      returned ``terminated``/``truncated`` tensors and ends the run with a
      ``failure`` outcome, since the recorded trajectory did not reproduce.

    It also checks the launch before any runtime starts and runs the task's
    :attr:`~isaaclab_teleop.IsaacTeleopCfg.prepare_environment` hook, which may
    modify the returned configuration. With ``--ovxr`` it also removes camera
    sensors other than the selected PiP cameras and rejects a launch that needs
    more than one environment, a stage path other than OVStage, Kit or a local
    visualizer.
    Without ``--ovxr`` it rejects a launch without Kit for a task that sets
    :attr:`~isaaclab_teleop.IsaacTeleopCfg.target_frame_prim_path`, because only
    Kit or the OVXR session reads that frame.

    Args:
        task: Registered task name to load the env config for.
        num_envs: Number of parallel environments.
        device: Simulation device (e.g. ``"cuda:0"``).
        overrides: Hydra-style ``key=value`` overrides forwarded to :func:`parse_env_cfg`.

    Returns:
        Tuple ``(env_cfg, success_term, selected_cameras)``. ``success_term`` is ``None`` when
        the env doesn't define a ``success`` termination term.
        ``selected_cameras`` holds the resolved OVXR PiP panels, empty without ``--ovxr_camera_feed``.
    """
    env_cfg = parse_env_cfg(task, device=device, num_envs=num_envs, overrides=overrides)
    env_cfg.env_name = task.split(":")[-1]
    if not isinstance(env_cfg, ManagerBasedRLEnvCfg):
        raise ValueError(
            "teleop_replay_agent only supports ManagerBasedRLEnv environments. "
            f"Received environment config type: {type(env_cfg).__name__}"
        )
    success_term = _prepare_success_term(env_cfg)
    if success_term is None:
        logger.warning(
            "No success termination term was found in the environment;"
            " success-driven resets will not fire during replay."
        )
    if hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    # Keep camera configs when external cameras are enabled (defaulted on) so the replay
    # renders them for production parity; otherwise strip them for a lighter headless replay.
    if args_cli.disable_external_cameras:
        env_cfg = remove_camera_configs(env_cfg)
    selected_cameras = ()
    if args_cli.ovxr:
        if args_cli.xr:
            raise ValueError("--xr and --ovxr are mutually exclusive OpenXR frame-loop owners")
        if args_cli.ovxr_camera_feed is not None:
            from ..ovxr_renderer import OvxrRendererCfg

            # Resolve the panels before launch preparation removes the other cameras, so that an
            # invalid selection or task layout fails before launch.
            selected_cameras = resolve_ovxr_camera_feeds(env_cfg, args_cli, OvxrRendererCfg())
        env_cfg = prepare_ovxr_launch(env_cfg, task, num_envs, keep=tuple(args_cli.ovxr_camera_feed or ()))
    # A task without a physics selection keeps None: SimulationContext defaults it to PhysxCfg.
    configs, kit_sources = validate_launch(env_cfg, vars(args_cli).copy())
    if args_cli.ovxr:
        reject_ovxr_runtime_conflicts(configs, kit_sources)
    elif not kit_sources and env_cfg.isaac_teleop is not None and env_cfg.isaac_teleop.target_frame_prim_path:
        raise ValueError(
            f"Task '{task}' sets isaac_teleop.target_frame_prim_path"
            f" ({env_cfg.isaac_teleop.target_frame_prim_path!r}), which a replay without Kit can read only"
            " through the OVXR session. Add --ovxr, or replay this task with Kit (for example with Isaac Sim"
            " PhysX)."
        )
    if env_cfg.isaac_teleop is not None and env_cfg.isaac_teleop.prepare_environment is not None:
        env_cfg.isaac_teleop.prepare_environment(env_cfg)
    return env_cfg, success_term, selected_cameras


def _reset_replay_environment(env: gym.Env, *, hard_sim_reset: bool, reset_recorder: bool) -> None:
    """Reset replay-owned environment state in backend-safe order."""
    if hard_sim_reset:
        env.sim.reset()
    if reset_recorder:
        env.recorder_manager.reset()
    env.reset()


def _handle_reset(env: gym.Env, teleop_interface: "IsaacTeleopDevice", *, hard_sim_reset: bool) -> None:
    """Run the full env+teleop reset cycle used by ``record_demos.py``.

    Mirrors :func:`isaaclab_teleop.entrypoints.record_demos.handle_reset` (sans the
    instruction-display update, which the headless replay agent doesn't
    own). ``env.sim.reset()`` does the hard physics reinit that keeps Pink
    IK seeded against fresh articulation views; see the initial-reset note
    in :func:`main`. ``env.recorder_manager.reset()`` is a no-op when no
    recorders are configured (the default for this script), but kept for
    parity with record_demos.py so future recorder additions don't have to
    re-derive the call sequence.
    With ``hard_sim_reset=False`` (Newton or OvPhysX), the hard reinit is skipped
    so the solver and any stage leased to the XR worker stay alive.
    A recorded RESET has already been processed by the control channel, so
    :meth:`~isaaclab_teleop.IsaacTeleopDevice.reset` cannot reset retargeters here.
    :meth:`~isaaclab_teleop.IsaacTeleopDevice.notify_reset` does, and withholds
    actions computed before the environment reset, as in the live agent.
    """
    print("Resetting environment...")
    _reset_replay_environment(env, hard_sim_reset=hard_sim_reset, reset_recorder=True)
    teleop_interface.reset()
    teleop_interface.notify_reset()


_HAND_DATA_END_WINDOW_FRAMES = 10000
"""Consecutive frames without hand data after which a capture's hand recording has ended.

Isaac Capture's replay reader has no end-of-stream signal, and a recorded hand has no tracked flag: an
untracked hand and a frame past the end both read as no data. The recording therefore ends at the last
frame with data for either hand that is followed by this many frames without any, so a shorter tracking
dropout stays inside the recording. Reading the window takes a few milliseconds.
"""


def _count_recorded_hand_frames(replay_file: str) -> int:
    """Count the frames of a capture's ``hands`` channel, up to the last frame with data for either hand.

    Reads the capture with its own read-only Isaac Capture reader, independent of the replay session.

    Args:
        replay_file: Path of the MCAP capture.

    Returns:
        The number of recorded frames, including frames inside it that have no hand data.

    Raises:
        ValueError: If no frame has data for both hands, as in a controller-only or one-hand capture.
    """
    from isaacteleop.deviceio_session import McapReplayConfig, ReplaySession
    from isaacteleop.deviceio_trackers import HandTracker

    tracker = HandTracker()
    session = ReplaySession.run(McapReplayConfig(replay_file, [(tracker, "hands")]))
    try:
        frames_read = recorded_frames = 0
        two_hand_frame = False
        while frames_read - recorded_frames < _HAND_DATA_END_WINDOW_FRAMES:
            session.update()
            frames_read += 1
            left = tracker.get_left_hand(session) is not None
            right = tracker.get_right_hand(session) is not None
            if left or right:
                recorded_frames = frames_read
                two_hand_frame = two_hand_frame or (left and right)
    finally:
        session.close()
    if not two_hand_frame:
        raise ValueError(
            f"--require_hand_replay_data needs recorded two-hand data, but '{replay_file}' has no frame with both"
            " hands (a controller-only or one-hand capture). Replay it without this option."
        )
    return recorded_frames


def _finish_at_end_of_hand_data(stats: _RunStats, changing_actions: int) -> None:
    """Classify a run that reached the end of its recorded hand data."""
    stats.input_exhausted = True
    if changing_actions:
        stats.replay_complete = True
        stats.outcome = "success"
        print(
            f"Replay complete at the end of the recorded hand data after {stats.active_iterations} active steps;"
            " the held action is not applied."
        )
    else:
        stats.outcome = "failure"
        print("The recorded hand data ended without a change in the applied actions.")


def _process_success_condition(
    env: gym.Env,
    success_term: object | None,
    success_step_count: int,
    num_success_steps: int,
) -> tuple[int, bool]:
    """Track consecutive success steps and decide whether to reset.

    Mirrors :func:`isaaclab_teleop.entrypoints.record_demos.process_success_condition`
    minus the recorder-export side effects, which this script does not own.

    Returns:
        Tuple ``(updated_success_step_count, reset_due_to_success)``.
    """
    if success_term is None:
        return success_step_count, False

    if bool(success_term.func(env, **success_term.params)[0]):
        success_step_count += 1
        if success_step_count >= num_success_steps:
            print(f"Success condition met after {success_step_count} consecutive steps; resetting env.")
            return success_step_count, True
    else:
        success_step_count = 0

    return success_step_count, False


_RENDERER_SETTLE_FRAMES: int = 30
"""Number of additional render frames pumped after the USD stage finishes loading.

The stage-load status flips to ``count_loading == 0`` as soon as every referenced asset
has been resolved, but the renderer pipeline (shader compilation, articulation-view
binding, material warm-up) typically needs a few more event-loop ticks to converge. Thirty
frames at the default render cadence is ~0.5 s on most machines and is deterministic
per-machine -- unlike a wall-clock delay it does not have to be tuned for hardware.
Used only when Kit is active.
"""


def _warmup_replay(env: gym.Env, run_index: int, presentation: OvxrPresentation | None) -> None:
    """Wait for Kit assets or pump the independently owned viewer before input."""
    # Deterministic warmup is only required on the first run -- once the
    # stage has been streamed in and the renderer settled, subsequent
    # runs share the same stage and only need the per-run reset in
    # ``_run_single_replay``. Skipping it on later runs saves the
    # renderer-settle frames at the cost of doing nothing measurable (the
    # wait returns immediately on a fully-loaded stage anyway).
    if run_index == 0:
        # Only an active Kit application owns the asynchronous USD loader.
        # Kitless environments finish their stage construction before this call.
        if has_kit():
            from isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils import wait_for_stage_load

            print("Waiting for USD stage to finish loading...")
            wait_for_stage_load(args_cli.max_stage_load_wait_s, settle_frames=_RENDERER_SETTLE_FRAMES)

        # Optional extra wall-clock buffer on top of the deterministic
        # wait. Useful as an escape hatch when the deterministic check
        # is not enough (e.g. very slow shader compilation paths).
        if args_cli.replay_start_delay_s > 0:
            print(
                f"Additional warmup buffer: rendering for {args_cli.replay_start_delay_s:.1f}s"
                " before consuming MCAP frames."
            )
            buffer_start_s = time.monotonic()
            while env.sim.is_running() and time.monotonic() - buffer_start_s < args_cli.replay_start_delay_s:
                if presentation is not None and presentation.session.shutdown_requested:
                    raise RuntimeError("OVXR viewer closed before replay started")
                update_idle_presentation(env, presentation)
                if presentation is not None:
                    presentation.session.wait_for_shutdown(0.01)


def _start_replay_presentation(env: gym.Env, presentation: OvxrPresentation) -> None:
    """Start the viewer for the first run, or adopt the current device's anchor, then publish the reset."""
    if not presentation.start(env, timeout_s=RENDERER_ATTACH_TIMEOUT_S):
        raise RuntimeError("OVXR viewer shut down before replay startup")
    presentation.publish(env, reset=True)


def _advance_replay_input(device: "IsaacTeleopDevice", presentation: OvxrPresentation | None) -> torch.Tensor | None:
    """Read recorded input using the viewer owner's target transform when needed."""
    target_path = device.target_frame_prim_path if presentation is not None else None
    if target_path is None:
        return device.advance()
    return device.advance(target_T_world=presentation.session.get_target_frame_T_world(target_path))


def _render_replay_idle(env: gym.Env, presentation: OvxrPresentation | None) -> None:
    """Keep the selected presentation responsive without advancing physics."""
    update_idle_presentation(env, presentation)
    if presentation is not None:
        presentation.session.wait_for_shutdown(env.step_dt)


def _run_single_replay(  # noqa: C901
    env: gym.Env,
    isaac_teleop_cfg,
    success_term: object | None,
    run_index: int,
    total_runs: int,
    teleop_interface: "IsaacTeleopDevice",
    presentation: OvxrPresentation | None = None,
    recorded_hand_frames: int | None = None,
    submitted_frame_timings: _SubmittedFrameTimings | None = None,
) -> _RunStats:
    """Run a single replay pass against ``env`` and return the per-run stats.

    Uses a fresh :class:`IsaacTeleopDevice` so each call re-opens the MCAP
    reader at frame 0 -- exiting and re-entering the device's context manager
    tears down the previous ``TeleopSession`` and constructs a new one. The
    USD stage is left untouched; the caller (``main``) is responsible for
    building / closing ``env`` once across the full multi-run batch.

    Per-frame sampling is restricted to iterations where ``env.step()``
    actually ran (post-START, pre-terminator). Pre-START render-only
    frames, warmup ticks, and reset cycles do not contribute to the
    returned stats so the numbers reflect the steady-state replay
    workload rather than agent bookkeeping overhead.

    Args:
        env: The (already built) Isaac Lab environment, shared across runs.
        isaac_teleop_cfg: The :class:`IsaacTeleopCfg` extracted from
            ``env_cfg.isaac_teleop``.
        success_term: The original ``success`` termination term (or ``None``);
            forwarded to :func:`_process_success_condition` each frame.
        run_index: Zero-indexed run number within the multi-run batch.
            Used to gate one-time work (the deterministic stage-load wait
            only runs on ``run_index == 0``).
        total_runs: Total number of runs in the batch; used only for log
            framing ("Replay 1/5: ...").
        teleop_interface: Fresh input device retained by the batch cleanup owner.
        recorded_hand_frames: With ``--require_hand_replay_data``, the capture's hand frame count from
            :func:`_count_recorded_hand_frames`: the run ends once that many frames were read, which
            requires synchronous retargeting. ``None`` disables that end.
        submitted_frame_timings: OVXR render worker callback's timestamp collector, if configured.
    """
    stats = _RunStats(recorded_hand_frames=recorded_hand_frames)

    # Default NVML-backed provider samples GPU utilization + used
    # memory once per active iteration. ``NvmlGpuStatsProvider``
    # soft-fails (the summary dict carries ``available: False`` and a
    # reason) when ``nvidia-ml-py`` is missing or the driver is
    # unreachable, so a missing GPU never blocks the replay. To swap
    # in a renderer-specific provider (viewport telemetry, Newton,
    # ...) implement the :class:`GpuStatsProvider` Protocol and
    # construct it here in place of :class:`NvmlGpuStatsProvider`.
    gpu_stats_provider: GpuStatsProvider = NvmlGpuStatsProvider()
    if run_index == 0 and not getattr(gpu_stats_provider, "_available", False):
        print(f"[GPU stats] disabled: {getattr(gpu_stats_provider, '_reason', 'unknown reason')}")

    if presentation is not None:
        presentation.input_device = teleop_interface
    if run_index == 0:
        print(f"Using teleop device: {teleop_interface}")

    # The first gated render seeds ``last_gated_render_ts`` and emits
    # no sample, so N gated renders during the active window yield N-1
    # intervals. Mutable single-element cells are used for the closure
    # writes; ``_patched_sim_render`` restores the original method even
    # on exceptions, since ``env`` is shared across the multi-run batch.
    sampling_active: list[bool] = [False]
    last_gated_render_ts: list[float | None] = [None]
    _orig_sim_render = env.sim.render

    def _timed_sim_render(*args, **kwargs):
        result = _orig_sim_render(*args, **kwargs)
        if sampling_active[0]:
            stats.active_render_calls += 1
            now = time.perf_counter()
            if last_gated_render_ts[0] is not None:
                stats.active_frame_times_ms.append((now - last_gated_render_ts[0]) * 1000.0)
            last_gated_render_ts[0] = now
        return result

    @contextmanager
    def _patched_sim_render():
        env.sim.render = _timed_sim_render
        try:
            yield
        finally:
            env.sim.render = _orig_sim_render

    with _patched_sim_render(), teleop_interface:
        # Mirror the reset sequence used by ``record_demos.py``: ``sim.reset()``
        # does a hard physics reinit (re-binds articulation views, plays the
        # timeline) that ``env.reset()`` alone does not perform. Pink IK reads
        # ``data.joint_pos.torch`` every step to seed Pinocchio's configuration
        # and to compute ``target = curr + delta``; if the articulation view is
        # stale, every IK call produces zero-delta arm targets while the
        # hand-finger path (which bypasses IK) keeps tracking. See PR #5507.
        # Kitless backends retain the constructed solver and leased stage.
        _reset_replay_environment(
            env,
            hard_sim_reset=requires_hard_sim_reset(env.scene.physics_backend),
            reset_recorder=False,
        )
        teleop_interface.reset()
        # Locally started legacy captures have no recorded START message.
        if args_cli.start_on_replay:
            teleop_interface.request_start()
        if presentation is not None:
            _start_replay_presentation(env, presentation)
        _warmup_replay(env, run_index, presentation)

        print(
            f"Replay {run_index + 1}/{total_runs} started; replaying MCAP from {args_cli.replay_file}"
            f" (max_replay_duration_s={args_cli.max_replay_duration_s:.1f})."
        )
        action_state: dict = {}
        initialized_hand_tracking: set[str] = set()
        teleop_active = False
        teleop_was_active = False  # only terminate on STOP after a real START
        success_step_count = 0
        # End-of-recording acceptance (``--require_hand_replay_data``): every input read consumes one
        # recorded frame, so the recording ends after ``recorded_hand_frames`` reads.
        consumed_frames = 0
        previous_action: torch.Tensor | None = None
        changing_actions = 0
        replay_start_s = time.monotonic()
        # First time we run env.step on this replay; used to bound the
        # active duration that drives mean-FPS. Stays None until a sample
        # is recorded so render-only / pre-START frames don't widen the
        # window.
        active_start_s: float | None = None
        # End-of-active-window timestamp. Updated each sampled iteration
        # so the active duration is always "first active iter -> last
        # active iter" even when a terminator fires mid-loop and the
        # subsequent renders are excluded.
        last_active_end_s: float | None = None

        while env.sim.is_running():
            try:
                with torch.inference_mode():
                    # Wall-clock safety cap. Only hit when the recording
                    # never reaches a natural terminator -- e.g. it omits
                    # an operator STOP AND the env's success/failure
                    # terms never fire within the configured window. A
                    # clean ``record_demos.py``-style capture exits on
                    # the success edge well before this triggers.
                    elapsed_s = time.monotonic() - replay_start_s
                    if elapsed_s >= args_cli.max_replay_duration_s:
                        print(f"Replay reached max_replay_duration_s={args_cli.max_replay_duration_s:.1f}; ending run.")
                        stats.outcome = "timeout"
                        break

                    if presentation is not None and presentation.session.shutdown_requested:
                        print("OVXR viewer requested shutdown before replay completed.")
                        stats.outcome = "incomplete"
                        break
                    if not admit_reset_publication(env, presentation):
                        continue
                    if recorded_hand_frames is not None and consumed_frames >= recorded_hand_frames:
                        # The next read would return the action held past the end of the recording.
                        _finish_at_end_of_hand_data(stats, changing_actions)
                        break
                    action = _advance_replay_input(teleop_interface, presentation)
                    consumed_frames += 1
                    ctrl = poll_control_events(teleop_interface)

                    # Track active state from the replayed _teleop_control
                    # channel. ``ctrl.is_active`` follows the same shape
                    # that ``record_demos.py`` and ``teleop_se3_agent.py``
                    # consume; None means "no transition this frame."
                    prev_active = teleop_active
                    if ctrl.is_active is not None:
                        teleop_active = ctrl.is_active
                    if teleop_active:
                        teleop_was_active = True

                    # End-of-run on the first STOP edge after a real
                    # START -- the operator pressed Stop during
                    # recording, and ``ReplayMessageChannelTrackerImpl``
                    # surfaces that payload at the same recording-frame
                    # index it was captured at. Per-frame tracker EOF on
                    # its own does NOT trigger this branch:
                    # :class:`TeleopMessageProcessor` keeps emitting
                    # valid False booleans for KILL / RUN_TOGGLE / RESET
                    # after the message-channel MCAP exhausts, so the
                    # state manager stays in its last state and
                    # ``ctrl.is_active`` does not flip. Recordings
                    # without an operator STOP are terminated instead by
                    # the success / failure / wall-clock terminators
                    # below.
                    # RESET also pauses the control graph, but must reach
                    # the reset handler instead of ending the replay.
                    if prev_active and not teleop_active and teleop_was_active and not ctrl.should_reset:
                        print("Replay end observed (STOP edge); ending run.")
                        break

                    if ctrl.should_reset:
                        action_state.clear()
                        initialized_hand_tracking.clear()
                        _handle_reset(
                            env,
                            teleop_interface,
                            hard_sim_reset=requires_hard_sim_reset(env.scene.physics_backend),
                        )
                        if args_cli.start_on_replay:
                            teleop_interface.request_start()
                        success_step_count = 0
                        if presentation is not None:
                            presentation.publish(env, changed=True, reset=True)
                        continue

                    # Gate stepping on the active state (mirrors
                    # teleop_se3_agent.py:309-328). Pre-START operator
                    # setup frames render only; the recorded START flips
                    # us into the stepping branch.
                    if not teleop_active:
                        action_state.clear()
                    if action is None or not teleop_active:
                        _render_replay_idle(env, presentation)
                        continue

                    issue = initial_hand_tracking_issue(
                        teleop_interface,
                        initialized_hand_tracking,
                        required=isaac_teleop_cfg.require_initial_bimanual_hand_tracking,
                    )
                    if issue is None:
                        action, issue = prepare_teleop_action(
                            env,
                            action,
                            isaac_teleop_cfg.action_conditioner,
                            isaac_teleop_cfg.action_validator,
                            action_state,
                        )
                    if issue is not None:
                        stats.rejected_action_frames += 1
                        stats.last_action_rejection = issue
                        _render_replay_idle(env, presentation)
                        continue

                    # Gate the render shim to this env.step call so
                    # only renders fired from within it contribute
                    # interval samples.
                    iter_start_s = time.perf_counter()
                    if active_start_s is None:
                        active_start_s = iter_start_s
                        if submitted_frame_timings is not None:
                            submitted_frame_timings.start()
                    if recorded_hand_frames is not None:
                        # The first applied action has no predecessor and is not a change.
                        if previous_action is not None and not torch.equal(previous_action, action):
                            changing_actions += 1
                        previous_action = action.clone()
                    actions = action.repeat(env.num_envs, 1)
                    sampling_active[0] = True
                    try:
                        _, _, terminated, truncated, _ = env.step(actions)
                    finally:
                        sampling_active[0] = False
                    step_end_s = time.perf_counter()
                    if last_active_end_s is not None:
                        stats.control_frame_times_ms.append((step_end_s - last_active_end_s) * 1000.0)
                    last_active_end_s = step_end_s
                    stats.active_iterations += 1
                    if presentation is not None:
                        presentation.publish(env, changed=True)

                    # Snapshot GPU state right after env.step so the
                    # sample reflects the active workload (post-render
                    # for that frame). Provider is cheap (~50 us for
                    # NVML, no-op when disabled).
                    gpu_stats_provider.sample()

                    # Failure path: ``env.step`` already invoked
                    # ``_reset_idx`` for any env whose task-specific
                    # failure term fired (``time_out`` was cleared by
                    # ``_prepare_env_cfg``; ``success`` is handled
                    # below).
                    #
                    # Replay-specific behavior: a failure mid-trajectory
                    # means the recorded demo did not reproduce -- the
                    # operator has no agency to recover here, so the
                    # rest of the MCAP would just feed retargeted
                    # actions to a freshly-reset env, which is not
                    # meaningful replay. End the run with a failure
                    # outcome so the batch's exit code reflects it.
                    if bool(terminated.any().item()) or bool(truncated.any().item()):
                        print("Replay failure: env terminated/truncated mid-trajectory; ending run.")
                        stats.outcome = "failure"
                        break

                    # Success path: ``success_term`` was cleared from the
                    # env cfg so ``env.step`` does not auto-reset on it.
                    # ``_process_success_condition`` consults the original
                    # success term and reports when it has held for
                    # ``--num_success_steps`` consecutive steps.
                    #
                    # Replay-specific behavior: success is the natural
                    # end-of-replay for ``record_demos.py``-style single
                    # episode captures, so end the run here instead of
                    # invoking ``_handle_reset`` like the live agent
                    # does. The alternative -- resetting and continuing
                    # into the post-success MCAP tail -- would just
                    # replay operator wind-down frames (controller
                    # releases, idle motion before they hit Stop on
                    # recording), which is not meaningful demo data and
                    # quickly exhausts the per-frame tracker streams
                    # anyway.
                    success_step_count, reset_on_success = _process_success_condition(
                        env, success_term, success_step_count, args_cli.num_success_steps
                    )
                    if reset_on_success:
                        print("Recorded demo succeeded; ending run.")
                        stats.outcome = "success"
                        break
            except Exception:
                # ``logger.exception`` preserves the full traceback; bare
                # ``logger.error`` would only log the message. Classify as
                # ``failure`` so the per-run outcome and the batch exit
                # code reflect that the recorded trajectory did not
                # complete -- staying at the default ``incomplete`` would
                # silently mask a crash mid-replay in CI reports.
                logger.exception("Error during simulation step")
                stats.outcome = "failure"
                break

    # Stamp the active window duration. Falls back to 0.0 when no env
    # step ever ran (recording never reached START, or terminated before
    # the first active frame).
    if active_start_s is not None and last_active_end_s is not None:
        stats.active_duration_s = last_active_end_s - active_start_s
    if submitted_frame_timings is not None:
        stats.render_frame_times_ms = submitted_frame_timings.finish(last_active_end_s)
    stats.success_step_count = success_step_count
    stats.gpu_stats = gpu_stats_provider.summary()

    # Fail loud before returning so the next replay never starts and
    # the batch produces no partial report. See _assert_run_measured.
    # Only Kit runs an application render loop to time.
    if presentation is None and has_kit():
        _assert_run_measured(stats, run_index)
    return stats


def main() -> int:
    """Replay a captured Isaac Capture session against an Isaac Lab environment.

    Builds the env once, then loops :func:`_run_single_replay` for
    ``--num_replays`` iterations. Each iteration builds a fresh
    :class:`IsaacTeleopDevice` (so the MCAP reader reopens at frame 0) and
    resets the env in place; the USD stage stays loaded between runs so
    multi-run batches start essentially instantly.

    Per-replay control flow (see :func:`_run_single_replay` for details):
        * Pre-loop warmup: ``wait_for_stage_load`` polls
          ``omni.usd.UsdContext.get_stage_loading_status`` until the
          simulator reports zero pending assets, then renders a fixed number of
          settle frames (only on ``run_index == 0`` and only when Kit is
          active; kitless runs do not import Kit's asset loader). An optional
          ``--replay_start_delay_s`` buffer can be appended for hardware
          that needs more grace. ``advance()`` is not called during
          warmup so ``ReplaySession.update`` does not consume MCAP
          frames yet.
        * Main loop: :meth:`IsaacTeleopDevice.advance` returns an action
          tensor derived from the MCAP-replayed tracker stream and
          :func:`poll_control_events` returns the START / STOP / RESET
          edges replayed from the ``_teleop_control`` channel. The env
          steps only when ``ctrl.is_active`` is True, mirroring
          ``teleop_se3_agent.py`` and ``record_demos.py`` exactly --
          pre-START operator-setup frames render only.
        * End-of-replay terminators (any of these breaks the inner
          loop and sets ``_RunStats.outcome`` accordingly; the function
          returns and the outer batch driver moves to the next replay):
            1. Replayed STOP edge from ``_teleop_control`` -- the
               operator pressed Stop during recording. Does not
               overwrite ``outcome``: if success fired earlier in this
               run, the outcome stays ``"success"``; otherwise it stays
               ``"incomplete"``, since stopping without reaching
               success is not a successful reproduction.
            2. Success condition met for ``--num_success_steps``
               consecutive steps -- the natural end of a
               ``record_demos.py`` single-episode capture. Sets
               outcome ``"success"``. ``_handle_reset`` is intentionally
               skipped here because the post-success MCAP tail is
               operator wind-down, not demo data.
            3. ``env.step`` ``terminated`` / ``truncated`` -- a task-
               specific failure term fired during the recorded
               trajectory. Sets outcome ``"failure"``.
            4. Wall-clock ``--max_replay_duration_s`` safety cap. Sets
               outcome ``"timeout"``.

        The simulator is left running between replays so a fresh
        :class:`IsaacTeleopDevice` can be constructed without reloading
        the USD stage; ``launch_simulation`` closes it after the whole
        batch finishes.

    Stats output:
        Each ``env.sim.render()`` call made from within an active
        ``env.step()``, after the first, contributes one CPU frame-time
        sample (the ``perf_counter`` delta in ms since the previous such
        render). At the end of
        the run the samples are summarised into mean / p50 / p90 / p95 /
        p99 / min / max / stddev + a mean / instantaneous-min / max FPS
        triple, then serialised into the ``runs[]`` array of the report
        dict. ``--stats_output_file`` controls whether the dict is
        persisted to disk; a one-line-per-run stdout summary is always
        printed. See the module docstring for the full JSON schema.

    Cleanup first drains replay input and, with ``--ovxr``, the viewer, then
    closes the environment on this thread. An undrained viewer keeps its
    renderer and Stage alive through that close, and a failed input drain
    also keeps the CloudXR runtime. Other failures still service independent
    cleanup owners. Repeated shutdown signals request owner shutdown without
    interrupting its drain.

    Returns:
        The host process exit code, mapped from the worst-of-N outcome
        across the multi-run batch: ``0`` if every run's
        ``success_term`` fired, ``2`` if any run hit
        ``--max_replay_duration_s``, otherwise ``1`` (any failure or
        incomplete run).
        A batch that stops before ``--num_replays`` runs complete returns ``1``.
    """
    if args_cli.num_replays < 1:
        raise ValueError(f"--num_replays must be >= 1; got {args_cli.num_replays}")

    env_cfg, success_term, selected_cameras = _prepare_env_cfg(
        args_cli.task,
        args_cli.num_envs,
        args_cli.device,
        overrides=hydra_overrides,
    )

    if not hasattr(env_cfg, "isaac_teleop") or env_cfg.isaac_teleop is None:
        raise ValueError(
            f"Task '{args_cli.task}' does not configure an Isaac Capture pipeline. "
            "MCAP replay requires env_cfg.isaac_teleop to be set."
        )

    with launch_simulation(env_cfg, args_cli):
        exit_code = _run_replay_batch(env_cfg, success_term, selected_cameras)
    return exit_code


def _run_replay_batch(
    env_cfg: ManagerBasedRLEnvCfg,
    success_term: object | None,
    selected_cameras: tuple[OvLibrariesXrCameraFeedCfg, ...],
) -> int:
    """Build the env, run the ``--num_replays`` replays, and report the stats; see :func:`main`.

    Args:
        env_cfg: Environment configuration prepared by :func:`_prepare_env_cfg`.
        success_term: Extracted ``success`` termination term, or ``None``.
        selected_cameras: OVXR PiP panels resolved by :func:`_prepare_env_cfg`.

    Returns:
        The host process exit code, see :func:`main`.
    """
    from isaaclab.sim import SimulationContext

    previous_context = SimulationContext.instance()
    env: gym.Env | None = None
    cloudxr_launcher = None
    teleop_interface = None
    presentation = None
    submitted_frame_timings = None
    previous_handlers = {}
    shutting_down = False
    all_runs: list[_RunStats] = []
    # Refuse a capture without two-hand data before the environment or a viewer is built.
    recorded_hand_frames = (
        _count_recorded_hand_frames(args_cli.replay_file) if args_cli.require_hand_replay_data else None
    )

    try:
        # CloudXR launch is hoisted to the agent (batch scope) so it
        # survives across per-run device teardown; per-run lifecycles
        # are explicitly told not to launch / stop it (see the
        # ``cloudxr_env_file=None, auto_launch_cloudxr=False`` call in
        # ``_run_single_replay``). This is what lets ``--num_replays > 1``
        # work in XR-active mode without losing the OpenXR runtime
        # IPC between runs.
        if args_cli.ovxr:
            presentation = OvxrPresentation.prepare(
                env_cfg,
                args_cli,
                application_name=f"isaaclab-ovxr-replay-{args_cli.task}",
                camera_feeds=selected_cameras,
            )
            submitted_frame_timings = _SubmittedFrameTimings()
            presentation.session.set_frame_submitted_callback(submitted_frame_timings.record_submission)

            def request_shutdown(_signum, _frame):
                nonlocal shutting_down
                if not presentation.started and not shutting_down:
                    # Begin normal unwinding during construction or peer-gated
                    # startup; subsequent signals must not interrupt owner drain.
                    shutting_down = True
                    raise KeyboardInterrupt
                shutting_down = True
                presentation.session.request_shutdown()

            def install_shutdown_handlers() -> None:
                # Restore the dispositions that preceded the batch, not ones installed during startup.
                for sig in (signal.SIGINT, signal.SIGTERM):
                    previous_handlers.setdefault(sig, signal.signal(sig, request_shutdown))

            # Install before construction so a signal there also unwinds through cleanup.
            install_shutdown_handlers()
        else:
            cloudxr_launcher = _maybe_launch_cloudxr(args_cli.cloudxr_env, args_cli.auto_launch_cloudxr)

        if has_kit() and (not args_cli.disable_external_cameras or args_cli.kit_visualizer or args_cli.xr):
            from isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils import apply_isaac_rtx_global_settings

            apply_isaac_rtx_global_settings(IsaacRtxRendererGlobalSettingsCfg(antialiasing_mode="DLSS"))

        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

        teleop_cfg = env_cfg.isaac_teleop
        if recorded_hand_frames is not None and teleop_cfg.retargeting_execution is None:
            # The frame count ends a run only if every input read consumes exactly one recorded frame,
            # also with Kit, where a replay otherwise retargets in a pipeline.
            from isaacteleop.teleop_session_manager import RetargetingExecutionConfig

            teleop_cfg = replace(teleop_cfg, retargeting_execution=RetargetingExecutionConfig(mode="sync"))

        for run_idx in range(args_cli.num_replays):
            # Keep the input owner visible to batch cleanup even when its drain fails.
            # CloudXR stays batch-owned so its IPC survives between replay devices.
            teleop_interface = create_isaac_teleop_device(
                teleop_cfg,
                env_prim_path=env.scene.env_prim_paths[0],
                sim_device=args_cli.device,
                callbacks={},
                cloudxr_env_file=None,
                auto_launch_cloudxr=False,
                mcap_replay_path=args_cli.replay_file,
                enable_debug_visualization=args_cli.enable_debug_visualization,
                ovxr_session=presentation is not None,
            )
            if presentation is not None:
                # As in the live agent: embedded native libraries may replace inherited
                # signal dispositions while the environment and each device initialize.
                install_shutdown_handlers()
            run_stats = _run_single_replay(
                env=env,
                isaac_teleop_cfg=env_cfg.isaac_teleop,
                success_term=success_term,
                run_index=run_idx,
                total_runs=args_cli.num_replays,
                teleop_interface=teleop_interface,
                presentation=presentation,
                recorded_hand_frames=recorded_hand_frames,
                submitted_frame_timings=submitted_frame_timings,
            )
            all_runs.append(run_stats)
            print(f"Replay {run_idx + 1}/{args_cli.num_replays} outcome: {run_stats.outcome}")
            if not env.sim.is_running() or (presentation is not None and presentation.session.shutdown_requested):
                # The simulator was closed externally mid-batch; stop the
                # outer loop rather than spawning a fresh device against
                # a dead app.
                break
    finally:
        shutting_down = True
        primary_error = sys.exception()
        cleanup_failure = None
        input_drain_failed = getattr(teleop_interface, "session_cleanup_failed", False) is True

        def record_cleanup_error(error: BaseException) -> None:
            nonlocal cleanup_failure
            if primary_error is not None:
                primary_error.add_note(f"Replay cleanup also failed: {error!r}")
            elif cleanup_failure is None:
                cleanup_failure = error
            else:
                cleanup_failure.add_note(f"Replay cleanup also failed: {error!r}")

        try:
            if presentation is not None:
                presentation.close()
            if input_drain_failed:
                raise RuntimeError("Isaac Capture input drain failed; retaining the XR session and runtime")
        except BaseException as cleanup_error:
            record_cleanup_error(cleanup_error)
        try:
            # The simulation's STOP retires the viewer, or keeps its renderer and Stage alive if it did not drain.
            if env is not None:
                env.close()
                print("Environment closed")
            else:
                # Construction may have created a context before returning env; preserve older contexts.
                context = SimulationContext.instance()
                if context is not None and context is not previous_context:
                    SimulationContext.clear_instance()
        except BaseException as cleanup_error:
            record_cleanup_error(cleanup_error)
        finally:
            for sig, handler in previous_handlers.items():
                try:
                    signal.signal(sig, handler)
                except BaseException as cleanup_error:
                    record_cleanup_error(cleanup_error)
        if cloudxr_launcher is not None and not input_drain_failed:
            try:
                cloudxr_launcher.stop()
                logger.info("CloudXR runtime stopped (end of batch)")
            except BaseException as cleanup_error:
                record_cleanup_error(cleanup_error)
        if cleanup_failure is not None:
            raise cleanup_failure

    report = _build_report(args_cli, env_cfg, all_runs)
    _print_stdout_summary(report)
    if args_cli.stats_output_file is not None:
        _write_json_report(args_cli.stats_output_file, report)
    if len(all_runs) != args_cli.num_replays:
        return 1
    return _exit_code_for_outcomes(all_runs)


def run_teleop_replay_agent_cli(argv: list[str] | None = None) -> int:
    """Replay a captured Isaac Capture session from the command line.

    Args:
        argv: Command-line arguments, excluding the program name. Defaults to ``sys.argv[1:]``.
            ``sys.argv`` is restored on return.

    Returns:
        The process exit code documented in the module docstring.
    """
    # tasks from installed downstream projects, including for the script and ``isaaclab teleop``
    load_external_tasks()
    original_argv = sys.argv
    try:
        _parse_args(argv)
        return main()
    finally:
        sys.argv = original_argv
