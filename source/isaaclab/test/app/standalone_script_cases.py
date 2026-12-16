# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Discovery and subprocess helpers for standalone script smoke tests."""

from __future__ import annotations

import ast
import fcntl
import importlib.util
import os
import re
import selectors
import signal
import struct
import subprocess
import tempfile
import termios
import time
from dataclasses import dataclass, field
from pathlib import Path

from isaaclab.programs import DEMOS, EXAMPLES
from isaaclab.utils.version import standalone_importers_available

ROOT = Path(__file__).resolve().parents[4]
EXAMPLE_ROOT = ROOT / "examples"
DEMO_ROOT = EXAMPLE_ROOT / "demos"
SCRIPT_ROOTS = (EXAMPLE_ROOT, ROOT / "scripts" / "tutorials")
# ``scripts/tools`` is not a root because most of its scripts are not simulator launches. The asset
# converters are: they build a SimulationContext to preview the converted asset.
EXTRA_SCRIPTS = (
    ROOT / "scripts" / "tools" / "convert_urdf.py",
    ROOT / "scripts" / "tools" / "convert_mjcf.py",
    ROOT / "scripts" / "tools" / "convert_mesh.py",
)
VISUALIZERS = (None, "newton", "rerun", "viser")
"""Visualizer selections of the launch matrix; None launches without ``--viz``."""
DEFAULT_READINESS_PATTERN = r"Setup complete"
MAX_OUTPUT_BYTES = 4 * 1024 * 1024
DEFAULT_BATCHED_NUM_ENVS = 2
DEFAULT_MAX_STEPS = 10
"""Steps a script with a ``--max_steps`` option runs before it must exit cleanly."""


PROGRAMS_BY_PATH = {
    **{ROOT / program.relative_path: ("demo", program.name) for program in DEMOS},
    **{ROOT / program.relative_path: ("example", program.name) for program in EXAMPLES},
}
_FATAL_PATTERNS = (
    "Traceback (most recent call last):",
    "Segmentation fault",
    "Fatal Python error:",
    "CUDA error:",
    "exceeded MJWarp limit",
    "nefc overflow",
)


@dataclass(frozen=True)
class ScriptOverride:
    """Describe behavior that cannot be inferred from a standalone script."""

    args: tuple[str, ...] = ()
    readiness_pattern: str | None = None
    run_to_completion: bool = False
    startup_timeout: float | None = None
    skip_reason: str | None = None
    fixed_physics_backend: str | None = None
    visualizers: tuple[str | None, ...] | None = None
    case_skip_reasons: dict[tuple[str, str, str | None], str] = field(default_factory=dict)
    required_modules: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScriptSpec:
    """Static launch contract for one standalone script."""

    path: Path
    options: dict[str, tuple[str, ...]]
    args: tuple[str, ...]
    readiness_pattern: str | None
    run_to_completion: bool
    startup_timeout: float | None
    skip_reason: str | None
    fixed_physics_backend: str | None
    visualizers: tuple[str | None, ...]
    case_skip_reasons: dict[tuple[str, str, str | None], str]
    visualizer_option: str
    required_modules: tuple[str, ...]

    @property
    def program(self) -> tuple[str, str] | None:
        """Return the CLI command and public name for a packaged program."""
        return PROGRAMS_BY_PATH.get(self.path)

    @property
    def has_step_limit(self) -> bool:
        """Return whether the launch supports a step limit."""
        return "--max_steps" in self.options or "--max_steps" in self.args

    @property
    def finite(self) -> bool:
        """Return whether the launched script must run to completion."""
        return self.run_to_completion or self.has_step_limit

    @property
    def relative_path(self) -> str:
        """Return the repository-relative POSIX path."""
        return self.path.relative_to(ROOT).as_posix()

    @property
    def physics_backends(self) -> tuple[tuple[str | None, str], ...]:
        """Return the script's declared physics backend selections."""
        for option in ("--physics", "--backend"):
            if choices := self.options.get(option):
                return tuple((option, choice) for choice in choices)
        return ((None, self.fixed_physics_backend or "isaacsim_physx"),)

    @property
    def rendering_backends(self) -> tuple[tuple[str | None, str], ...]:
        """Return the script's declared rendering backend selections."""
        if choices := self.options.get("--renderer"):
            return tuple(("--renderer", choice) for choice in choices)
        return ((None, "default"),)


@dataclass(frozen=True)
class LaunchCase:
    """One script, physics backend, renderer, and visualizer combination."""

    spec: ScriptSpec
    physics_option: str | None
    physics_backend: str
    renderer_option: str | None
    renderer_backend: str
    visualizer: str | None

    @property
    def id(self) -> str:
        """Return a stable pytest identifier."""
        stem = self.spec.relative_path.removeprefix("scripts/").removesuffix(".py").replace("/", "-")
        return f"{stem}-{self.physics_backend}-{self.renderer_backend}-{self.visualizer or 'default'}"

    @property
    def skip_reason(self) -> str | None:
        """Return the static reason this launch combination cannot run."""
        key = (self.physics_backend, self.renderer_backend, self.visualizer)
        return self.spec.skip_reason or self.spec.case_skip_reasons.get(key)

    def command(self) -> list[str]:
        """Build the repository launcher command for this case."""
        args = [arg.replace("{case_id}", self.id) for arg in self.spec.args]
        if self.spec.program is None:
            command = ["uv", "run", "--no-sync", "isaaclab", "-p", self.spec.relative_path, *args]
        else:
            program_command, program_name = self.spec.program
            command = [
                "uv",
                "run",
                "--no-sync",
                "isaaclab",
                "-p",
                "-m",
                "isaaclab",
                program_command,
                program_name,
                *args,
            ]
        if "--num_envs" in self.spec.options and "--num_envs" not in self.spec.args:
            command.extend(("--num_envs", str(DEFAULT_BATCHED_NUM_ENVS)))
        if self.spec.has_step_limit and "--max_steps" not in self.spec.args:
            command.extend(("--max_steps", str(DEFAULT_MAX_STEPS)))
        if self.physics_option is not None:
            command.extend((self.physics_option, self.physics_backend))
        if self.renderer_option is not None:
            command.extend((self.renderer_option, self.renderer_backend))
        if self.visualizer is not None:
            command.extend((self.spec.visualizer_option, self.visualizer))
        return command


@dataclass(frozen=True)
class SmokeResult:
    """Result of supervising a standalone script."""

    ready: bool
    returncode: int | None
    output: str
    elapsed: float
    stopped_after_soak: bool
    fatal_patterns: tuple[str, ...] = ()


# newton ships the same NVIDIA Ant model the Kit importer bundles, as in test_mjcf_converter.py.
_NEWTON_MJCF = str(Path(importlib.util.find_spec("newton").origin).parent / "examples" / "assets" / "nv_ant.xml")
_CONVERTER_SKIP_REASON = None if standalone_importers_available() else "requires the standalone URDF/MJCF importers"

OVERRIDES = {
    "scripts/tutorials/05_controllers/run_osc.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/05_controllers/run_diff_ik.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/04_sensors/run_frame_transformer.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/02_scene/create_scene.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/01_assets/run_rigid_object.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/01_assets/run_deformable_object.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/01_assets/run_articulation.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/01_assets/add_new_robot.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    # Cold Newton/MJWarp compilation can consume most of the default five-minute budget.
    "examples/demos/h1_locomotion.py": ScriptOverride(startup_timeout=600.0),
    "examples/demos/nist.py": ScriptOverride(
        startup_timeout=600.0,
        visualizers=(None, "newton"),
    ),
    "examples/sharpa_rj45.py": ScriptOverride(
        startup_timeout=600.0,
        fixed_physics_backend="newton_coupler",
        visualizers=(None, "newton"),
    ),
    "examples/haply_teleoperation.py": ScriptOverride(
        skip_reason="requires a physical Haply device and its WebSocket service"
    ),
    # Cold Warp kernel and OVRTX shader caches take this demo past the default five-minute budget.
    "examples/bin_packing.py": ScriptOverride(startup_timeout=600.0),
    # One environment per default task, so every composed asset reaches the OVPhysX export.
    "examples/heterogeneous_scene.py": ScriptOverride(args=("--num_envs", "21")),
    "examples/mpm/newton_mpm_granular.py": ScriptOverride(fixed_physics_backend="newton_mpm"),
    "examples/mpm/newton_mpm_sleeping.py": ScriptOverride(
        skip_reason="Requires the companion Newton sleeping runtime and Warp conditional-allocation support.",
        args=("--settle_time", "1.0"),
        fixed_physics_backend="newton_mpm",
        visualizers=(None, "newton_gl"),
    ),
    "examples/mpm/newton_mpm_streaming.py": ScriptOverride(
        skip_reason="Requires the companion Newton runtime with particle streaming.",
        fixed_physics_backend="newton_mpm",
        visualizers=(None, "newton_gl"),
    ),
    "examples/mpm/newton_mpm_streaming_multiobject.py": ScriptOverride(
        skip_reason="Requires the companion Newton runtime with particle streaming.",
        fixed_physics_backend="newton_mpm",
        visualizers=(None, "newton_gl"),
    ),
    "examples/mpm/newton_mpm_isosurface_rendering.py": ScriptOverride(
        fixed_physics_backend="newton_mpm", visualizers=(None, "newton")
    ),
    "examples/mpm/newton_mpm_twoway_coupling.py": ScriptOverride(
        args=("--max_steps", "2", "--voxel_size", "0.2"),
        fixed_physics_backend="newton_coupler",
        visualizers=(None, "newton"),
    ),
    # Smoke launches retain every robot family and MPM solver path with smaller scenes.
    "examples/demos/zoo.py": ScriptOverride(args=("--num_envs", "1"), startup_timeout=600.0),
    "examples/demos/sonic.py": ScriptOverride(
        skip_reason="downloads released ONNX policy models and builds the full granular scene",
        visualizers=(None, "newton", "rerun", "viser"),
    ),
    "examples/g1_terrain.py": ScriptOverride(
        args=("--task", "platforms"),
        skip_reason="downloads a published depth policy",
        fixed_physics_backend="newton_mjwarp",
        visualizers=(None, "newton", "rerun", "viser"),
    ),
    "examples/demos/snowball_smash.py": ScriptOverride(
        args=("--voxel_size", "0.1"), fixed_physics_backend="newton_mpm"
    ),
    "examples/demos/teapot_fill.py": ScriptOverride(
        args=("--voxel_size", "0.006"), fixed_physics_backend="newton_mpm", visualizers=(None, "newton")
    ),
    "examples/rizon_sharpa_teapot.py": ScriptOverride(
        args=("--max_steps", "10"),
        fixed_physics_backend="newton_coupler",
        visualizers=(None, "newton"),
        required_modules=("isaaclab_contrib",),
    ),
    "examples/demos/rizon_sharpa_coffee.py": ScriptOverride(
        fixed_physics_backend="newton_coupler",
        visualizers=(None, "newton"),
    ),
    "scripts/tutorials/01_assets/run_conveyor_suction.py": ScriptOverride(
        args=("--viz", "none"),
        run_to_completion=True,
        fixed_physics_backend="newton_mjwarp",
        visualizers=(None,),
    ),
    "scripts/tutorials/08_mpm/material_parameters.py": ScriptOverride(
        args=("--max_steps", "2", "--variant_index", "0", "--voxel_size", "0.1"),
        fixed_physics_backend="newton_mpm",
        visualizers=("none", "newton"),
    ),
    "scripts/tutorials/08_mpm/rigid_body_equivalence.py": ScriptOverride(
        args=("--max_steps", "2", "--voxel_size", "0.1"),
        fixed_physics_backend="newton_coupler",
        visualizers=("none", "newton"),
        required_modules=("isaaclab_contrib",),
    ),
    "examples/mpm/g1_coupling.py": ScriptOverride(
        args=("--max_steps", "2"),
        skip_reason="downloads a published policy",
        fixed_physics_backend="newton_coupler",
        visualizers=("none", "newton"),
        required_modules=("isaaclab_contrib", "rsl_rl"),
    ),
    "scripts/tutorials/08_mpm/surface_reconstruction.py": ScriptOverride(
        args=("--max_steps", "2"),
        fixed_physics_backend="newton_mpm",
        visualizers=("newton",),
    ),
    "examples/multi_asset.py": ScriptOverride(args=("--num_envs", "4")),
    "examples/demos/newton_viewer_block_and_tackle.py": ScriptOverride(
        fixed_physics_backend="newton_vbd", visualizers=(None, "newton")
    ),
    "examples/newton_viewer_dominoes.py": ScriptOverride(
        fixed_physics_backend="newton_xpbd",
        visualizers=(None, "newton"),
    ),
    "examples/tablecloth.py": ScriptOverride(
        args=("--speeds", "4.0", "0.5", "--max_steps", "2"),
        fixed_physics_backend="newton_vbd",
        visualizers=(None, "newton"),
    ),
    "examples/sensors/tacsl_sensor.py": ScriptOverride(
        # Run past step 20, where the example starts twisting the nut, with both tactile outputs.
        args=("--max_steps", "40", "--use_tactile_rgb", "--use_tactile_ff"),
        fixed_physics_backend="ovphysx",
        visualizers=(None, "newton"),
        required_modules=("isaaclab_contrib",),
    ),
    "examples/sensors/cameras.py": ScriptOverride(args=("--num_envs", "1"), startup_timeout=900.0),
    "examples/sensors/multi_mesh_raycaster.py": ScriptOverride(
        args=("--flat_ground",),
        startup_timeout=600.0,
    ),
    "examples/sensors/multi_mesh_raycaster_camera.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "examples/sensors/newton_raycast.py": ScriptOverride(
        fixed_physics_backend="newton_mjwarp",
        visualizers=(None, "newton", "rerun", "viser"),
    ),
    "examples/demos/microduck_warehouse.py": ScriptOverride(fixed_physics_backend="newton_xpbd"),
    "examples/sensors/foveated_camera.py": ScriptOverride(
        fixed_physics_backend="newton_xpbd", visualizers=(None, "newton")
    ),
    "examples/demos/pick_and_place.py": ScriptOverride(
        fixed_physics_backend="newton_mjwarp", visualizers=(None, "newton")
    ),
    "examples/sensors/ppisp_camera.py": ScriptOverride(
        args=("--max_steps", "3", "--warmup_steps", "1", "--image_width", "64", "--image_height", "64"),
        startup_timeout=600.0,
        fixed_physics_backend="newton_mjwarp",
        visualizers=(None,),
    ),
    # Readiness fires once conversion succeeds, so the preview runs inside the soak.
    "scripts/tools/convert_urdf.py": ScriptOverride(
        args=(
            str(ROOT / "source" / "isaaclab" / "test" / "sim" / "urdfs" / "test_merge_joints.urdf"),
            str(Path(tempfile.gettempdir()) / "isaaclab_converter_smoke" / "urdf"),
            "--merge_joints",
        ),
        readiness_pattern=r"Generated USD file:",
        skip_reason=_CONVERTER_SKIP_REASON,
        fixed_physics_backend="newton_mjwarp",
    ),
    "scripts/tools/convert_mjcf.py": ScriptOverride(
        args=(_NEWTON_MJCF, str(Path(tempfile.gettempdir()) / "isaaclab_converter_smoke" / "mjcf")),
        readiness_pattern=r"Generated USD file:",
        skip_reason=_CONVERTER_SKIP_REASON,
        fixed_physics_backend="newton_mjwarp",
    ),
    "scripts/tools/convert_mesh.py": ScriptOverride(
        args=(
            str(ROOT / "source" / "isaaclab" / "test" / "sim" / "meshes" / "tetrahedron.obj"),
            str(Path(tempfile.gettempdir()) / "isaaclab_converter_smoke" / "mesh" / "{case_id}" / "tetrahedron.usd"),
            "--mass",
            "1.0",
        ),
        readiness_pattern=r"Generated USD file:",
        fixed_physics_backend="ovphysx",
    ),
    "scripts/tutorials/00_sim/create_empty.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/00_sim/log_time.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/00_sim/spawn_prims.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/01_assets/run_surface_gripper.py": ScriptOverride(
        fixed_physics_backend="newton_mjwarp", visualizers=(None, "newton")
    ),
    "scripts/tutorials/03_envs/create_cartpole_base_env.py": ScriptOverride(
        readiness_pattern=r"Resetting environment", fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/03_envs/create_cube_base_env.py": ScriptOverride(
        readiness_pattern=r"Mean position error", fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/03_envs/create_quadruped_base_env.py": ScriptOverride(
        readiness_pattern=r"Resetting environment", fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/03_envs/policy_inference_in_usd.py": ScriptOverride(
        skip_reason="requires a user-supplied TorchScript checkpoint"
    ),
    "scripts/tutorials/03_envs/run_cartpole_rl_env.py": ScriptOverride(readiness_pattern=r"Resetting environment"),
    "scripts/tutorials/04_sensors/add_sensors_on_robot.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/04_sensors/run_ray_caster.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/04_sensors/run_ray_caster_camera.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/04_sensors/run_usd_camera.py": ScriptOverride(
        fixed_physics_backend="ovphysx", visualizers=(None, "newton")
    ),
    "scripts/tutorials/07_visualizers/run_tiled_camera_visualizer.py": ScriptOverride(
        readiness_pattern=r"Gym action space",
        visualizers=("newton",),
    ),
}


def discover_specs() -> list[ScriptSpec]:
    """Discover executable packaged programs, tutorials, and tools and their literal CLI choices."""
    specs = []
    for group in (*(sorted(root.rglob("*.py")) for root in SCRIPT_ROOTS), EXTRA_SCRIPTS):
        for path in group:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            if not _has_main_guard(tree):
                continue
            relative_path = path.relative_to(ROOT).as_posix()
            override = OVERRIDES.get(relative_path, ScriptOverride())
            readiness_pattern = override.readiness_pattern
            if readiness_pattern is None and re.search(DEFAULT_READINESS_PATTERN, source):
                readiness_pattern = DEFAULT_READINESS_PATTERN
            options = _literal_cli_options(tree)
            visualizer_option = "--viz" if "--viz" in options and "--visualizer" not in options else "--visualizer"
            declared_visualizers = options.get(visualizer_option, ())
            if override.visualizers is not None:
                visualizers = override.visualizers
            elif declared_visualizers:
                visualizers = declared_visualizers
            else:
                visualizers = VISUALIZERS
            specs.append(
                ScriptSpec(
                    path=path,
                    options=options,
                    args=override.args,
                    readiness_pattern=readiness_pattern,
                    run_to_completion=override.run_to_completion,
                    startup_timeout=override.startup_timeout,
                    skip_reason=override.skip_reason,
                    fixed_physics_backend=override.fixed_physics_backend,
                    visualizers=visualizers,
                    case_skip_reasons=override.case_skip_reasons,
                    visualizer_option=visualizer_option,
                    required_modules=override.required_modules,
                )
            )
    return specs


def build_cases(specs: list[ScriptSpec]) -> list[LaunchCase]:
    """Expand specs across declared standalone physics, renderer, and visualizer choices."""
    return [
        LaunchCase(
            spec=spec,
            physics_option=physics_option,
            physics_backend=physics_backend,
            renderer_option=renderer_option,
            renderer_backend=renderer_backend,
            visualizer=visualizer,
        )
        for spec in specs
        for physics_option, physics_backend in spec.physics_backends
        if physics_backend != "isaacsim_physx"
        for renderer_option, renderer_backend in spec.rendering_backends
        for visualizer in spec.visualizers
    ]


def select_script_scope(specs: list[ScriptSpec], scope: str) -> list[ScriptSpec]:
    """Select packaged programs or scripts within a tutorial directory.

    Args:
        specs: Discovered standalone script specifications.
        scope: Program category, directory below ``examples`` or ``scripts``, or ``"all"`` for every script.
            The ``"demos"`` scope selects both packaged catalogs for compatibility with the existing CI job.

    Returns:
        Specifications selected by the requested scope.

    Raises:
        ValueError: If a non-default scope does not select any scripts.
    """
    if scope == "all":
        return specs
    if scope == "demos":
        selected_specs = [spec for spec in specs if spec.path in PROGRAMS_BY_PATH]
    elif scope.startswith("examples/"):
        relative_root = ROOT / scope
        selected_specs = [
            spec for spec in specs if spec.path in PROGRAMS_BY_PATH and spec.path.is_relative_to(relative_root)
        ]
    else:
        relative_root = f"scripts/{scope}"
        selected_specs = [spec for spec in specs if spec.relative_path.startswith(f"{relative_root}/")]
    if not selected_specs:
        raise ValueError(f"standalone script scope selected no scripts: {scope!r}")
    return selected_specs


def backend_is_available(backend: str) -> bool:
    """Return whether the package implementing a selected backend is importable."""
    if backend == "default":
        return True
    if backend == "ovphysx":
        # The Isaac Lab wrapper is installed without its OVPhysX runtime unless the ov extra is requested.
        return importlib.util.find_spec("isaaclab_ov") is not None and importlib.util.find_spec("ovphysx") is not None
    package = "isaaclab_newton" if backend.startswith("newton") else f"isaaclab_{backend}"
    return importlib.util.find_spec(package) is not None


def module_is_available(module: str) -> bool:
    """Return whether an optional runtime module is importable."""
    return importlib.util.find_spec(module) is not None


def visualizer_is_available(visualizer: str | None) -> bool:
    """Return whether the package implementing a visualizer is importable."""
    if visualizer in {None, "none"}:
        return True
    if importlib.util.find_spec("isaaclab_visualizers") is None:
        return False
    if visualizer == "newton":
        return importlib.util.find_spec("isaaclab_newton") is not None
    return importlib.util.find_spec(visualizer) is not None


def gui_is_available() -> bool:
    """Return whether the process has access to a desktop display server."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def run_until_ready(
    command: list[str],
    readiness_pattern: str | None,
    *,
    startup_timeout: float = 180.0,
    soak_time: float = 5.0,
    screenshot_path: Path | None = None,
    screenshot_delay: float = 1.0,
) -> SmokeResult:
    """Run a script until it exits or remains healthy after becoming ready.

    Infinite programs are terminated as a process group after the readiness marker
    has been observed and the soak interval has elapsed. Without a readiness pattern
    the script must exit on its own before ``startup_timeout``, and fatal output is
    monitored through its shutdown.
    """
    start_time = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert process.stdout is not None
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    output = bytearray()
    ready_at = None
    stopped_after_soak = False
    screenshot_captured = False
    fatal_patterns = set()
    monitor_fatal_patterns = True

    def record_output(chunk: bytes) -> None:
        """Record bounded output while retaining fatal-pattern state."""
        output.extend(chunk)
        decoded_output = output.decode(errors="replace")
        if monitor_fatal_patterns:
            fatal_patterns.update(pattern for pattern in _FATAL_PATTERNS if pattern in decoded_output)
        if len(output) > MAX_OUTPUT_BYTES:
            del output[:-MAX_OUTPUT_BYTES]

    def read_available_output(timeout: float) -> bool:
        """Read one available chunk per ready stream and report whether any bytes were read."""
        read_output = False
        for key, _ in selector.select(timeout=timeout):
            chunk = os.read(key.fileobj.fileno(), 65536)
            if chunk:
                record_output(chunk)
                read_output = True
        return read_output

    try:
        while True:
            read_available_output(timeout=0.1)
            decoded = output.decode(errors="replace")
            if ready_at is None and readiness_pattern and re.search(readiness_pattern, decoded):
                ready_at = time.monotonic()

            returncode = process.poll()
            if returncode is not None:
                break
            now = time.monotonic()
            if (
                screenshot_path is not None
                and ready_at is not None
                and not screenshot_captured
                and now - ready_at >= min(screenshot_delay, soak_time / 2.0)
            ):
                _capture_screenshot(screenshot_path)
                screenshot_captured = True
            if ready_at is not None and now - ready_at >= soak_time:
                stopped_after_soak = True
                # Snapshot queued bytes so a continuous producer cannot extend the drain indefinitely.
                pending_bytes = struct.unpack("i", fcntl.ioctl(process.stdout, termios.FIONREAD, b"\0" * 4))[0]
                while pending_bytes:
                    chunk = os.read(process.stdout.fileno(), min(pending_bytes, 65536))
                    if not chunk:
                        break
                    record_output(chunk)
                    pending_bytes -= len(chunk)
                # Preserve shutdown logs without treating errors caused by intentional teardown as runtime failures.
                monitor_fatal_patterns = False
                _terminate_process_group(process)
                returncode = process.poll()
                break
            if ready_at is None and now - start_time >= startup_timeout:
                _terminate_process_group(process)
                returncode = process.poll()
                break
    finally:
        selector.close()
        if process.poll() is None:
            _terminate_process_group(process)
        try:
            remainder, _ = process.communicate(timeout=5)
            record_output(remainder or b"")
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            remainder, _ = process.communicate(timeout=5)
            record_output(remainder or b"")

    decoded = output.decode(errors="replace")
    if ready_at is None and readiness_pattern and re.search(readiness_pattern, decoded):
        ready_at = time.monotonic()

    return SmokeResult(
        ready=ready_at is not None,
        returncode=process.returncode,
        output=decoded,
        elapsed=time.monotonic() - start_time,
        stopped_after_soak=stopped_after_soak,
        fatal_patterns=tuple(sorted(fatal_patterns)),
    )


def assert_smoke_passed(result: SmokeResult, case: LaunchCase) -> None:
    """Assert that a supervised script ran without a fatal error.

    Finite scripts must exit cleanly after their bounded steps; others must reach readiness and survive the soak.
    """
    tail = result.output[-30000:]
    assert not result.fatal_patterns, f"{case.id} emitted fatal output {result.fatal_patterns}:\n{tail}"
    if case.spec.finite:
        assert result.returncode == 0, (
            f"{case.id} did not exit cleanly after its steps "
            f"(exit {result.returncode} in {result.elapsed:.1f}s):\n{tail}"
        )
        return
    assert result.ready, f"{case.id} did not reach {case.spec.readiness_pattern!r} in {result.elapsed:.1f}s:\n{tail}"
    assert result.stopped_after_soak or result.returncode == 0, (
        f"{case.id} exited with {result.returncode} before completing the soak:\n{tail}"
    )


def _has_main_guard(tree: ast.AST) -> bool:
    """Return whether an AST contains an executable ``__main__`` guard."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            continue
        names = [child.id for child in ast.walk(node.test) if isinstance(child, ast.Name)]
        values = [child.value for child in ast.walk(node.test) if isinstance(child, ast.Constant)]
        if "__name__" in names and "__main__" in values:
            return True
    return False


def _literal_cli_options(tree: ast.AST) -> dict[str, tuple[str, ...]]:
    """Collect literal ``argparse.add_argument`` options and choices from an AST."""
    options = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        option = node.args[0]
        if (
            not isinstance(option, ast.Constant)
            or not isinstance(option.value, str)
            or not option.value.startswith("--")
        ):
            continue
        choices: tuple[str, ...] = ()
        for keyword in node.keywords:
            if keyword.arg != "choices" or not isinstance(keyword.value, (ast.List, ast.Tuple)):
                continue
            literal_choices = [element.value for element in keyword.value.elts if isinstance(element, ast.Constant)]
            choices = tuple(str(choice) for choice in literal_choices)
        options[option.value] = choices
    return options


def _terminate_process_group(process: subprocess.Popen) -> None:
    """Terminate a script and any simulator children it spawned."""
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def _capture_screenshot(path: Path) -> None:
    """Capture the active display to ``path`` using ImageMagick."""
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["import", "-window", "root", str(path)], capture_output=True, text=True, timeout=20)
    if result.returncode != 0:
        raise RuntimeError(f"failed to capture {path}: {result.stderr.strip()}")
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"screenshot command did not create a non-empty image at {path}")
