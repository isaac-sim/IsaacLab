# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Internal helpers for generating environment documentation from the Gym registry."""

from __future__ import annotations

import collections
import contextlib
import itertools
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import gymnasium as gym
from isaaclab_newton.renderers import NewtonOptixRendererCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab.app import validate_launch
from isaaclab.utils import validate

from isaaclab_rl.rsl_rl import RslRlDistillationRunnerCfg

from isaaclab_tasks.utils.hydra import (
    _LEGACY_PRESET_ALIASES,
    PresetTarget,
    enumerate_task_presets,
    resolve_task_config,
    task_run_overrides,
)
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

if TYPE_CHECKING:
    pass

_BACKEND_MIRROR_NAMES = frozenset(
    {
        "isaacsim_physx",
        "isaacsim_rtx",
        "newton_kamino",
        "newton_mjwarp",
        "newton_mjwarp_nerd",
        "newton_mjwarp_vbd_proxy",
        "newton_nerd",
        "newton_steel",
        "ovphysx",
        "ovrtx",
        "physx",
        "rtx",
        *_LEGACY_PRESET_ALIASES,
        *_LEGACY_PRESET_ALIASES.values(),
    }
)
_RL_LIBRARY_ORDER = ("rl_games", "rsl_rl", "skrl", "sb3", "rlinf", "torchrl")
_ALGORITHM_LABELS = {
    "": "PPO",
    "ppo": "PPO",
    "amp": "AMP",
    "ippo": "IPPO",
    "mappo": "MAPPO",
    "supermimic": "SuperMimic",
}
_EVAL_TASK_SUFFIXES = ("-Eval",)
RL_LIBRARY_OVERRIDES = {"IsaacContrib-Assemble-Trocar-G129-Dex3": {"rlinf": ["PPO"]}}
TASK_REQUIRED_EXTRAS = {
    "Isaac-Lift-Soft-Franka": ("tetrahedralization",),
    "Isaac-Lift-Soft-Franka-Camera": ("tetrahedralization",),
    "IsaacContrib-AutoMate-Assembly-Direct": ("ovphysx",),
    "IsaacContrib-AutoMate-Disassembly-Direct": ("ovphysx",),
}
COMPREHENSIVE_LIST_START_MARKER = ".. START-AUTO-GENERATED: comprehensive-environment-list"
COMPREHENSIVE_LIST_END_MARKER = ".. END-AUTO-GENERATED: comprehensive-environment-list"
ENVIRONMENT_BROWSER_TASKS_START_MARKER = "// START-AUTO-GENERATED: environment-browser-task-rows"
ENVIRONMENT_BROWSER_TASKS_END_MARKER = "// END-AUTO-GENERATED: environment-browser-task-rows"
_OMITTED_SELECTOR_NAMES = {
    PresetTarget.PHYSICS: frozenset({"physx"}),
    PresetTarget.RENDERER: frozenset({"rtx"}),
    PresetTarget.DOMAIN: frozenset({"physx", "rtx"}),
}
_SELECTOR_LABELS = {
    PresetTarget.PHYSICS: "physics",
    PresetTarget.RENDERER: "renderer",
    PresetTarget.DOMAIN: "presets",
}


@dataclass(frozen=True)
class EnvironmentDocRow:
    task_name: str
    rl_libraries: dict[str, list[str]]
    presets: dict[PresetTarget, list[str]] | None
    pretrained_checkpoint_preset_compatibility: dict[str, tuple[str, ...]] = field(default_factory=dict)
    run_extras: dict[tuple[str | None, str | None, str | None], tuple[str, ...]] = field(default_factory=dict)
    training_checkpoint_libraries: tuple[str, ...] = ()


def is_training_task(task_id: str) -> bool:
    return (
        "Isaac" in task_id
        and not any(task_id.endswith(suffix) for suffix in _EVAL_TASK_SUFFIXES)
        and "Benchmark" not in task_id
    )


def _algo_sort_key(algo: str) -> tuple[int, str]:
    return (0 if algo == "PPO" else 1, algo)


def parse_rl_libraries_from_kwargs(kwargs: dict) -> dict[str, list[str]]:
    entries = []
    for key, value in kwargs.items():
        if not key.endswith("_cfg_entry_point") or key == "env_cfg_entry_point":
            continue
        stem = key[: -len("_cfg_entry_point")]
        for library in _RL_LIBRARY_ORDER:
            if stem == library:
                entries.append((value, library, ""))
                break
            if stem.startswith(f"{library}_"):
                entries.append((value, library, stem[len(library) + 1 :]))
                break
    agents = collections.defaultdict(set)
    for value, library, suffix in entries:
        algorithm = _ALGORITHM_LABELS.get(suffix.lower())
        if algorithm is None:
            continue
        if not suffix and any(
            other_library == library
            and other_value == value
            and other_suffix
            and other_suffix.lower() in _ALGORITHM_LABELS
            for other_value, other_library, other_suffix in entries
        ):
            continue
        agents[library].add(algorithm)
    return {library: sorted(algorithms, key=_algo_sort_key) for library, algorithms in agents.items()}


def apply_rl_library_overrides(task_id: str, agents: dict[str, list[str]]) -> dict[str, list[str]]:
    merged = dict(agents)
    for library, algorithms in RL_LIBRARY_OVERRIDES.get(task_id, {}).items():
        merged[library] = sorted(set(merged.get(library, ())) | set(algorithms), key=_algo_sort_key)
    return merged


def format_rl_libraries(agents: dict[str, list[str]]) -> str:
    return ", ".join(
        f"**{library}** ({', '.join(agents[library])})" for library in _RL_LIBRARY_ORDER if library in agents
    )


def _infer_implicit_physics_names(task_name: str) -> set[str]:
    from isaaclab_isaacsim.physics import PhysxCfg

    from isaaclab.physics import PhysicsCfg

    from isaaclab_tasks.utils.hydra import collect_presets

    fields_by_path = collect_presets(load_cfg_from_registry(task_name, "env_cfg_entry_point"))
    return {
        "physx"
        for fields in fields_by_path.values()
        if isinstance(fields.get("default"), PhysxCfg)
        and any(name != "default" and isinstance(value, PhysicsCfg) for name, value in fields.items())
    }


def _physics_names_for_docs(task_name, preset_map):
    if preset_map is None:
        return []
    names = set(preset_map.get(PresetTarget.PHYSICS, ()))
    with contextlib.suppress(Exception):
        names |= _infer_implicit_physics_names(task_name)
    return sorted(names)


def _domain_presets_for_docs(preset_map):
    typed = set(preset_map.get(PresetTarget.PHYSICS, ())) | set(preset_map.get(PresetTarget.RENDERER, ()))
    return [
        name
        for name in preset_map.get(PresetTarget.DOMAIN, ())
        if name not in typed and name not in _BACKEND_MIRROR_NAMES
    ]


def _filter_selector_names(target, names):
    return [name for name in names if name not in _OMITTED_SELECTOR_NAMES[target]]


def _selector_names_for_docs(preset_map):
    if preset_map is None:
        return {target: [] for target in _SELECTOR_LABELS}
    return {
        PresetTarget.PHYSICS: _filter_selector_names(PresetTarget.PHYSICS, preset_map.get(PresetTarget.PHYSICS, [])),
        PresetTarget.RENDERER: _filter_selector_names(PresetTarget.RENDERER, preset_map.get(PresetTarget.RENDERER, [])),
        PresetTarget.DOMAIN: _filter_selector_names(PresetTarget.DOMAIN, _domain_presets_for_docs(preset_map)),
    }


def format_presets_rst(preset_map):
    groups = []
    selectors = _selector_names_for_docs(preset_map)
    for target, label in _SELECTOR_LABELS.items():
        if selectors[target]:
            groups.append(f"**{label}=** {', '.join(f'``{name}``' for name in selectors[target])}")
    if len(groups) <= 1:
        return groups[0] if groups else ""
    return "\n        ".join(f"| {group}" if index == 0 else f"  | {group}" for index, group in enumerate(groups))


def _import_task_packages():
    import isaaclab_tasks  # noqa: F401

    with contextlib.suppress(ImportError):
        import isaaclab_tasks_experimental  # noqa: F401


def _task_run_extras(task_name, run):
    try:
        cfg, _ = resolve_task_config(task_name, None, overrides=task_run_overrides(run))
        validate(cfg)
        configs, kit_sources = validate_launch(cfg)
    except ValueError:
        return None
    extras = set(TASK_REQUIRED_EXTRAS.get(task_name, ()))
    if kit_sources:
        extras.add("isaacsim")
    for node in configs:
        for config_type, extra in (
            (OvPhysxCfg, "ovphysx"),
            (OVRTXRendererCfg, "ovrtx"),
            (NewtonOptixRendererCfg, "optix"),
        ):
            if isinstance(node, config_type):
                extras.add(extra)
    return tuple(sorted(extras))


def _default_domain_presets(task_name):
    from isaaclab_tasks.utils.hydra import collect_presets

    aliases = {}
    typed_targets = tuple(target for target in PresetTarget if target.base_classes)
    for fields in collect_presets(load_cfg_from_registry(task_name, "env_cfg_entry_point")).values():
        default = fields.get("default")
        for name, value in fields.items():
            if name == "default" or any(target.matches(value) for target in typed_targets):
                continue
            try:
                matches = bool(value == default)
            except (RuntimeError, TypeError, ValueError):
                matches = value is default
            aliases[name] = aliases.get(name, True) and matches
    return tuple(sorted(name for name, matches in aliases.items() if matches))


def collect_environment_doc_rows(specs=None):
    specs = list(gym.registry.values()) if specs is None else specs
    rows = []
    pool = ProcessPoolExecutor(
        max_workers=min(os.cpu_count() or 1, 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_import_task_packages,
    )
    for spec in specs:
        if not is_training_task(spec.id) or spec.kwargs.get("deprecated"):
            continue
        preset_map = enumerate_task_presets(spec.id)
        run_extras = {}
        if preset_map is not None:
            preset_map = dict(preset_map)
            preset_map[PresetTarget.PHYSICS] = _physics_names_for_docs(spec.id, preset_map)
            selectors = _selector_names_for_docs(preset_map)
            targets = (PresetTarget.PHYSICS, PresetTarget.RENDERER, PresetTarget.DOMAIN)
            options = [sorted(selectors[target]) for target in targets]
            combinations = list(itertools.product(*([None, *names] for names in options)))
            extras = pool.map(partial(_task_run_extras, spec.id), combinations)
            run_extras = {run: required for run, required in zip(combinations, extras) if required is not None}
            if not run_extras:
                raise ValueError(f"{spec.id}: no displayed preset combination can launch.")
            for axis, (target, names) in enumerate(zip(targets, options)):
                unreachable = {name for name in names if all(run[axis] != name for run in run_extras)}
                preset_map[target] = [name for name in preset_map[target] if name not in unreachable]
        agents = apply_rl_library_overrides(spec.id, parse_rl_libraries_from_kwargs(spec.kwargs))
        checkpoint_libraries = ()
        if "rsl_rl_cfg_entry_point" in spec.kwargs:
            agent_cfg = load_cfg_from_registry(spec.id, "rsl_rl_cfg_entry_point")
            if isinstance(agent_cfg, RslRlDistillationRunnerCfg) and not agent_cfg.resume:
                checkpoint_libraries = ("rsl_rl",)
        visible = set(_selector_names_for_docs(preset_map)[PresetTarget.DOMAIN])
        compatibility = {
            library: tuple(preset for preset in presets if preset in visible)
            for library, presets in spec.kwargs.get("pretrained_checkpoint_preset_compatibility", {}).items()
            if library in agents
        }
        if spec.id.startswith("Isaac-"):
            with contextlib.suppress(Exception):
                defaults = tuple(name for name in _default_domain_presets(spec.id) if name in visible)
                if defaults:
                    compatibility["*"] = defaults
        rows.append(EnvironmentDocRow(spec.id, agents, preset_map, compatibility, run_extras, checkpoint_libraries))
    pool.shutdown()
    rows.sort(key=lambda row: row.task_name)
    return rows


def collect_environment_browser_preview_images(content):
    start = content.find(ENVIRONMENT_BROWSER_TASKS_START_MARKER)
    end = content.find(ENVIRONMENT_BROWSER_TASKS_END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise ValueError("Could not find the generated environment-browser task markers.")
    images = {}
    for line in content[start:end].splitlines():
        row = line.strip().removesuffix(",")
        if row.startswith("["):
            values = json.loads(row)
            if len(values) >= 6 and values[5]:
                images[values[0]] = values[5]
    return images


def render_environment_browser_task_rows(rows, preview_images=None):
    preview_images = preview_images or {}
    lines = ["        const taskRows = ["]
    browser_rows = [row for row in rows if row.task_name.startswith(("Isaac-", "IsaacContrib-"))]
    browser_rows.sort(key=lambda row: row.task_name.startswith("IsaacContrib-"))
    for row in browser_rows:
        selectors = _selector_names_for_docs(row.presets)
        values = (
            row.task_name,
            ",".join(library for library in _RL_LIBRARY_ORDER if library in row.rl_libraries),
            ",".join(sorted(selectors[PresetTarget.PHYSICS])),
            ",".join(sorted(selectors[PresetTarget.RENDERER])),
            ",".join(sorted(selectors[PresetTarget.DOMAIN])),
        )
        rendered = ", ".join(json.dumps(value) for value in values)
        preview = preview_images.get(row.task_name, "")
        default_algorithms = {"skrl": "MAPPO"} if "MAPPO" in row.rl_libraries.get("skrl", ()) else {}
        optional = [
            preview,
            row.pretrained_checkpoint_preset_compatibility,
            default_algorithms,
            {"|".join(name or "" for name in run): extras for run, extras in row.run_extras.items()},
            row.training_checkpoint_libraries,
        ]
        defaults = ["", {}, {}, {}, ()]
        last = next((index for index in reversed(range(len(optional))) if optional[index] != defaults[index]), -1)
        for value in optional[: last + 1]:
            rendered += f", {json.dumps(value, sort_keys=True)}"
        lines.append(f"            [{rendered}],")
    lines.append("        ];")
    return "\n".join(lines)


def patch_environment_browser_javascript(content, generated_rows):
    start = content.find(ENVIRONMENT_BROWSER_TASKS_START_MARKER)
    marker_end = content.find(ENVIRONMENT_BROWSER_TASKS_END_MARKER)
    if start == -1 or marker_end == -1 or marker_end < start:
        raise ValueError("Could not find environment-browser task markers.")
    region = content[start + len(ENVIRONMENT_BROWSER_TASKS_START_MARKER) : marker_end]
    array_start = region.find("const taskRows = [")
    array_end = region.find("];", array_start)
    if array_start == -1 or array_end == -1 or region[array_end + 2 :].strip():
        raise ValueError("Environment-browser task markers must contain only the generated taskRows array.")
    end = marker_end + len(ENVIRONMENT_BROWSER_TASKS_END_MARKER)
    indent = content[content.rfind("\n", 0, start) + 1 : start]
    replacement = (
        f"{ENVIRONMENT_BROWSER_TASKS_START_MARKER}\n{generated_rows}\n{indent}{ENVIRONMENT_BROWSER_TASKS_END_MARKER}"
    )
    return content[:start] + replacement + content[end:]


def patch_environments_rst(content, generated_table):
    start = content.find(COMPREHENSIVE_LIST_START_MARKER)
    end = content.find(COMPREHENSIVE_LIST_END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise ValueError("Could not find comprehensive list auto-generation markers in environments.rst.")
    end += len(COMPREHENSIVE_LIST_END_MARKER)
    replacement = f"{COMPREHENSIVE_LIST_START_MARKER}\n\n{generated_table}\n\n{COMPREHENSIVE_LIST_END_MARKER}"
    return content[:start] + replacement + content[end:]


def patch_curated_environment_tables(content, rows):
    return content
