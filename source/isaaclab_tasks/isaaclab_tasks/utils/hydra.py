# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hydra utilities with REPLACE-only preset system.

This module bypasses Hydra's default MERGE behavior for config groups.
Instead, when a preset is selected, the entire config section is REPLACED
with the preset -- no field merging.

Presets are declared by subclassing :class:`PresetCfg` (or using the
:func:`preset` factory for scalars). The system recursively discovers all
presets and their paths automatically, including inside dict-valued fields.

Override categories (applied in order):
    1. Global presets: ``presets=inference,newton_mjwarp`` -- apply everywhere matching
    2. Typed selectors: ``physics=newton_mjwarp`` / ``renderer=NAME`` -- like a
       global preset, but must resolve against a config of that type or it errors
    3. Path presets: ``env.backend=newton_mjwarp`` -- REPLACE specific section
    4. Preset-path scalars: ``env.backend.dt=0.001`` -- handled by us
    5. Global scalars: ``env.decimation=10`` -- handled by us; other keys are passed to Hydra

Example usage::

    presets=newton_mjwarp env.backend.dt=0.001 env.decimation=10
"""

import argparse
import ast
import enum
import sys
import warnings
from collections.abc import Collection, Mapping, MutableMapping, Sequence
from copy import copy
from itertools import product
from typing import TYPE_CHECKING, Any, ClassVar

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from isaaclab.app import validate_launch
from isaaclab.envs.utils.spaces import replace_env_cfg_spaces_with_strings, replace_strings_with_env_cfg_spaces
from isaaclab.physics import PhysicsCfg
from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import (
    configclass,
    replace_slices_with_strings,
    replace_strings_with_slices,
    to_dict,
    update_from_dict,
    validate,
)
from isaaclab.utils.configclass import config_items, map_config_children, walk_config
from isaaclab.utils.string import ResolvableString
from isaaclab.visualizers import VisualizerBackendCfg, VisualizerCfg
from isaaclab.visualizers.visualizer_cfg import migrate_visualizer_cfgs

_LITERAL_MAP = {"true": True, "false": False, "none": None, "null": None}


_LEGACY_PRESET_ALIASES = {
    "newton": "newton_mjwarp",
    "kamino": "newton_kamino",
    "ovrtx_renderer": "ovrtx",
    "newton_renderer": "newton_warp",
}


class PresetTarget(enum.Enum):
    """Classify preset alternatives; untyped values belong to the domain category."""

    PHYSICS = ("physics", (PhysicsCfg,))
    RENDERER = ("renderer", (RendererCfg,))
    VISUALIZER = ("visualizer", (VisualizerBackendCfg,))
    DOMAIN = ("presets", ())

    def __new__(cls, label: str, base_classes: tuple[type, ...]):
        obj = object.__new__(cls)
        obj._value_ = label
        obj.base_classes = base_classes
        return obj

    def matches(self, cfg: object) -> bool:
        """Match a config type, including physics bundled with simulation-wide settings.

        Args:
            cfg: Preset alternative to classify.

        Returns:
            Whether the alternative belongs to this category.
        """
        return isinstance(cfg, self.base_classes) or (
            self is PresetTarget.PHYSICS and isinstance(cfg, SimulationCfg) and isinstance(cfg.physics, PhysicsCfg)
        )


def user_stacklevel() -> int:
    """Compute a ``warnings.warn`` stacklevel that lands on the first frame
    outside the ``isaaclab_tasks.utils`` package, so deprecation messages
    cite user code rather than internal utility frames.

    Walks at most a small bounded number of frames; if no out-of-package
    frame is found within the bound (frozen modules, exec'd contexts, or
    oddly named ``__name__`` globals), falls back to ``stacklevel=2`` so
    the warning at least jumps out of the helper that called it.

    Package-scoped (not file-scoped) so callers in any module under
    ``isaaclab_tasks.utils.*`` (``hydra``, ``parse_cfg``, ...) get the same
    "skip our own internals" behavior without duplicating the walk.
    """
    max_walk = 16
    level = 1
    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").startswith("isaaclab_tasks.utils"):
        level += 1
        frame = frame.f_back
        if level > max_walk:
            return 2
    return level


def _normalize_preset_name(
    name: str,
    known_names: Collection[str],
    aliases: Mapping[str, str] | None = None,
    quiet: Collection[str] = (),
    messages: Mapping[str, str] | None = None,
) -> str:
    """Map a deprecated preset name to its replacement and emit a warning.

    Returns ``name`` unchanged when:
        * ``name`` is not a deprecated alias, or
        * the replacement is not declared in ``known_names`` (so the user-supplied
          value can flow into the unknown-preset error), or
        * ``name`` is itself a real field in ``known_names`` (a user-defined preset
          legitimately reusing the deprecated spelling shadows the alias).

    No warning is emitted for names in ``quiet``, which are alternative spellings rather than deprecated ones.
    ``messages`` replaces the default warning text of the names it lists.
    """
    replacement = (aliases or {}).get(name, _LEGACY_PRESET_ALIASES.get(name))
    if replacement is None or replacement not in known_names or name in known_names:
        return name
    if name not in quiet:
        warnings.warn(
            (messages or {}).get(name) or f"Preset '{name}' is deprecated. Use '{replacement}' instead.",
            FutureWarning,
            stacklevel=user_stacklevel(),
        )
    return replacement


# Type checkers take a preset for the config that it resolves to, such as ``physics=ReachPhysicsCfg()``.
if TYPE_CHECKING:
    _Resolved = Any
else:
    _Resolved = object


@configclass
class PresetCfg(_Resolved):
    """Base class for declarative preset definitions.

    Subclass this and define fields as preset options.
    The field named ``default`` holds the config instance used
    when no CLI override is given. All other fields are named
    alternative presets.

    Example::

        @configclass
        class PhysicsCfg(PresetCfg):
            default: OvPhysxCfg = OvPhysxCfg()
            newton_mjwarp: NewtonCfg = NewtonCfg()

    The preset *name* (``newton_mjwarp``) is decoupled from the config class
    (``NewtonCfg``): the class describes the Newton backend, while the field
    name labels which solver variant this entry selects.

    **Class-local helpers (underscore convention).** Names prefixed with
    ``_`` and callables (nested classes, methods) are skipped by the
    resolver and are NOT registered as variants. Use this to keep shared
    helpers adjacent to the variants that need them, without polluting the
    module namespace::

        @configclass
        class MultiBackendCameraCfg(PresetCfg):
            # Class-local helper -- not a variant.
            _ROTATED_OFFSET = CameraCfg.OffsetCfg(rot=(1, 0, 0, 0), ...)

            rgb = CameraCfg(data_types=["rgb"])
            albedo = CameraCfg(data_types=["albedo"], offset=_ROTATED_OFFSET)
            default = rgb
    """

    _aliases: ClassVar[dict[str, str]] = {"physx": "ovphysx"}
    """Names that select another field when the preset does not declare them. Subclasses extend this mapping."""

    _quiet_aliases: ClassVar[frozenset[str]] = frozenset({"physx"})
    """Names in :attr:`_aliases` that are alternative spellings, so selecting them does not warn."""

    _explicit_aliases: ClassVar[dict[str, str]] = {}
    """Names that select a field only when chosen explicitly, e.g. ``visualizer=NAME``, never by a global preset such
    as ``physics=NAME`` or ``presets=NAME``."""

    _alias_messages: ClassVar[dict[str, str]] = {}
    """Warning texts that replace the default one for deprecated names in :attr:`_aliases`."""

    _removed: ClassVar[dict[str, str]] = {}
    """Names that were removed from this preset, each with a message that says what to use instead."""

    def __getattr__(self, name: str):
        """Alias a deprecated preset name to its replacement field.

        Raises ``AttributeError`` for any other missing attribute so that
        ``hasattr`` and standard introspection keep working unchanged. The
        replacement is only returned when the deprecated name is *not* itself a
        real field on the subclass, so a user redefining the deprecated name
        shadows the alias.
        """
        replacement = self._aliases.get(name, _LEGACY_PRESET_ALIASES.get(name))
        fields = self.__dataclass_fields__
        if replacement is not None and replacement in fields and name not in fields:
            if name not in self._quiet_aliases:
                warnings.warn(
                    self._alias_messages.get(name) or f"Preset '{name}' is deprecated. Use '{replacement}' instead.",
                    FutureWarning,
                    stacklevel=user_stacklevel(),
                )
            return getattr(self, replacement)
        raise AttributeError(f"{type(self).__name__!s} object has no attribute {name!r}")


def preset(**options) -> PresetCfg:
    """Create a :class:`PresetCfg` instance from keyword arguments.

    A convenience factory that dynamically builds a ``PresetCfg`` subclass
    with one field per keyword argument, then returns an instance of it.
    The caller **must** supply a ``default`` key.

    Example::

        armature = preset(default=0.0, newton_mjwarp=0.01)
        # Equivalent to:
        # @configclass
        # class _Preset(PresetCfg):
        #     default: float = 0.0
        #     newton_mjwarp: float = 0.01
        # armature = _Preset()

    Args:
        **options: Preset alternatives keyed by name.  Must include ``default``.

    Returns:
        A ``PresetCfg`` instance whose fields are the supplied options.

    Raises:
        ValueError: If ``default`` is not provided.
    """
    if "default" not in options:
        raise ValueError("preset() requires a 'default' keyword argument.")
    annotations = {k: type(v) if v is not None else object for k, v in options.items()}
    ns = {"__annotations__": annotations, **options}
    cls = configclass(type("_Preset", (PresetCfg,), ns))
    return cls()


def _preset_fields(preset_obj) -> dict:
    """Extract all alternatives from a :class:`PresetCfg`, class attrs over instance.

    Class-level values take priority because robot-specific modules
    (e.g. ``joint_pos_env_cfg.py``) reassign fields on the class after
    instances are already created.
    """
    cls = type(preset_obj)
    d = {}
    for fn in preset_obj.__dataclass_fields__:
        if fn.startswith("_"):
            continue
        cls_val = getattr(cls, fn, None)
        d[fn] = cls_val if cls_val is not None else getattr(preset_obj, fn)
    for attr in vars(cls):
        if attr.startswith("_") or attr in d or callable(getattr(cls, attr)):
            continue
        d[attr] = getattr(cls, attr)
    return d


def _has_interpolations(cfg: object) -> bool:
    """Check whether the active configuration contains OmegaConf interpolations."""
    return any(isinstance(value, str) and "${" in value for _, value in walk_config(cfg))


class _PresetTree:
    """Index a fully constructed config once, after legacy post-init overrides have run."""

    def __init__(self, cfg, path=""):
        self.root = cfg
        self.presets = {}
        self.children = {}
        self.interpolated = False
        self.alternatives = {}
        self.shared = set()
        self.routes = {}
        self._visit(cfg, path, {}, set())
        # Children precede parents. Keep only paths to a preset or a shared mutable node.
        for key, children in self.routes.items():
            self.routes[key] = [
                (k, v)
                for k, v in children
                if isinstance(v, PresetCfg) or id(v) in self.shared or self.routes.get(id(v))
            ]

    def select(self, run):
        """Resolve active choices without constructing a candidate environment."""
        selection = _PresetSelection([name for name in run if name is not None])
        choices, seen, signature = {}, {}, []

        def visit(value, path):
            if isinstance(value, PresetCfg):
                if id(value) in selection.active:
                    raise ValueError(f"Cyclic PresetCfg chain detected at '{path}'.")
                selection.active.add(id(value))
                choice = selection.pick(value, path)
                choices[id(value)] = choice
                signature.append(self.alternatives[id(choice)])
                visit(choice, path)
                selection.active.remove(id(value))
                return
            key = id(value)
            if key in self.shared:
                if key in seen:
                    signature.append((path, seen[key]))
                    return
                seen[key] = path
            for field, child in self.routes.get(key, ()):
                visit(child, f"{path}.{field}")

        visit(self.root, "env")
        for name, target in zip(run, (PresetTarget.PHYSICS, PresetTarget.RENDERER)):
            if name and target not in selection.matches.get(name, ()):
                raise ValueError(f"Inactive preset: {target.value}={name}")
        # Interpolations may depend on state outside the selected branches.
        return (run if self.interpolated else tuple(signature)), choices

    def materialize(self, choices):
        """Isolate mutable state once per unique selection, preserving aliases."""
        copies = {}

        def build(value):
            while isinstance(value, PresetCfg):
                value = choices[id(value)]
            key = id(value)
            if key not in self.children:
                return value
            if key in copies:
                return copies[key]
            if isinstance(value, tuple):
                return tuple(build(child) for child in value)
            result = copies[key] = copy(value)
            for field, child in self.children[key]:
                if isinstance(result, (MutableMapping, list)):
                    result[field] = build(child)
                else:  # Also sets the fields of frozen and slotted dataclasses.
                    object.__setattr__(result, field, build(child))
            return result

        return build(self.root)

    def _visit(self, cfg, path, shapes, active):
        """Intern each static subtree once. Nested selectors contribute their own choices at resolution."""
        if path is None and not isinstance(cfg, (dict, list, tuple, str, int, float)):
            return type(cfg), id(cfg)
        if id(cfg) in active:
            self.shared.add(id(cfg))
            return type(cfg), id(cfg)
        if isinstance(cfg, PresetCfg):
            active.add(id(cfg))
            choices = self.presets[path] = _preset_fields(cfg)
            for alternative in choices.values():
                self.alternatives[id(alternative)] = self._visit(alternative, path, shapes, active)
            active.remove(id(cfg))
            return PresetCfg
        if isinstance(cfg, str):
            self.interpolated |= "${" in cfg
        items = config_items(cfg)
        if isinstance(cfg, Mapping):
            # Read-only mappings expose keys that need not correspond to writable config fields.
            if not isinstance(cfg, MutableMapping):
                return type(cfg), id(cfg)
        elif not items:
            # Never infer equivalence from the printed form of an opaque object.
            if type(cfg) in (str, int, bool, float, ResolvableString):
                return type(cfg), repr(cfg)
            return type(cfg), id(cfg)

        if path is None and id(cfg) in self.children:
            return type(cfg), id(cfg)
        if id(cfg) in self.children and not isinstance(cfg, tuple):
            self.shared.add(id(cfg))
        active.add(id(cfg))
        fields, children, declared = [], [], set()
        self.children[id(cfg)] = children
        for key, value in items:
            child_path = f"{path}.{key}" if path else str(key)
            shape = self._visit(value, child_path if path is not None else None, shapes, active)
            fields.append((type(key), key, shape))
            declared.add(key)
            if shape is PresetCfg or id(value) in self.children:
                children.append((key, value))
        if children:
            self.routes[id(cfg)] = children
        elif isinstance(cfg, tuple):
            del self.children[id(cfg)]
        # Undeclared private attributes can affect validation but never declare selectable paths.
        if hasattr(cfg, "__dict__"):
            fields.extend(
                (k, self._visit(v, None, shapes, active))
                for k, v in vars(cfg).items()
                if k.startswith("_") and k not in declared
            )
        active.remove(id(cfg))
        return shapes.setdefault((type(cfg), tuple(fields)), len(shapes))


def collect_presets(cfg, path: str = "") -> dict:
    """Map dotted config paths to preset alternatives, including inactive branches."""
    return _PresetTree(cfg, path).presets


# ============================================================================
# Preset resolution
# ============================================================================


class _PresetSelection:
    """Apply the same name, alias and target rules during enumeration and CLI composition."""

    def __init__(self, names, overrides=None, visualizer=None):
        self.names = names
        self.overrides = overrides or {}
        self.visualizer = visualizer
        self.matched_visualizer = False
        self.matches = {}
        self.used = set()
        self.active = set()

    def pick(self, preset_obj, path):
        fields = _preset_fields(preset_obj)
        field_names = fields.keys()

        def explicit(name):
            name = _normalize_preset_name(
                name,
                field_names,
                {**preset_obj._aliases, **preset_obj._explicit_aliases},
                preset_obj._quiet_aliases | preset_obj._explicit_aliases.keys(),
                preset_obj._alias_messages,
            )
            if name in fields:
                return fields[name]
            if name in preset_obj._removed:
                raise ValueError(f"Unknown preset '{name}' for {path}. {preset_obj._removed[name]}")
            hint = ""
            if name in _LEGACY_PRESET_ALIASES:
                replacement = _LEGACY_PRESET_ALIASES[name]
                hint = f" '{name}' was renamed to '{replacement}'; this path does not declare '{replacement}' either."
            raise ValueError(f"Unknown preset '{name}' for {path}. Available: {list(fields)}.{hint}")

        choice = self.overrides.get(path)
        if choice is not None:
            self.used.add(path)
        if self.visualizer and any(PresetTarget.VISUALIZER.matches(value) for value in fields.values()):
            self.matched_visualizer = True
            if choice is None:
                choice = self.visualizer
        if isinstance(choice, str):
            return explicit(choice)
        if choice is not None:
            choices = [explicit(name) for name in choice]
            if len(choices) > 1 and any(v is None or (isinstance(v, list) and not v) for v in choices):
                raise ValueError("An empty preset choice cannot be combined with other choices.")
            return choices[0] if len(choices) == 1 else choices

        match = None
        for raw in self.names:
            name = _normalize_preset_name(
                raw, field_names, preset_obj._aliases, preset_obj._quiet_aliases, preset_obj._alias_messages
            )
            if name not in fields or name == match:
                continue
            value = fields[name]
            targets = {target for target in PresetTarget if target.matches(value)}
            for spelling in {raw, name}:
                self.matches.setdefault(spelling, set()).update(targets)
            if match is not None and fields[match] is not value and fields[match] != value:
                raise ValueError(f"Conflicting global presets: '{match}' and '{name}' both define preset for '{path}'")
            match = name
        if match is None and "default" not in fields:
            raise ValueError(
                f"PresetCfg {type(preset_obj).__name__} at '{path}' has no 'default' field "
                f"and none of the selected presets {self.names} match its fields {set(field_names)}."
            )
        return fields[match] if match is not None else fields["default"]

    def resolve(self, value, path=""):
        """Apply choices in place to a freshly loaded configuration."""
        seen = set()
        while isinstance(value, PresetCfg):
            if id(value) in seen:
                raise ValueError(
                    f"Cyclic PresetCfg chain detected at '{path}': {type(value).__name__} was already visited."
                )
            seen.add(id(value))
            value = self.pick(value, path)
        if id(value) in self.active:
            return value
        self.active.add(id(value))
        resolved = map_config_children(value, lambda v, k: self.resolve(v, f"{path}.{k}" if path else str(k)))
        self.active.remove(id(value))
        return resolved


def resolve_presets(
    cfg,
    selected=(),
    *,
    overrides: dict[str, str | Sequence[str]] | None = None,
):
    """Replace every :class:`PresetCfg` in the tree with the best alternative.

    For each ``PresetCfg`` found in the active configuration tree:

    1. Choose a matching name from *selected*, rejecting conflicting alternatives,
       or use ``default`` if none match.
    2. Replace the preset in its parent (dict key or dataclass attr).
    3. Continue walking the replacement (which may contain more presets).

    Args:
        cfg: A configclass, dict, or PresetCfg to resolve in-place.
        selected: Set of preset names chosen by the user (e.g. from CLI
            ``presets=peg_insert_4mm,eval``).
        overrides: Path-specific choices. A list of names selects a list of configurations.

    Returns:
        The resolved ``cfg`` (possibly a different object if the root itself
        was a PresetCfg).
    """
    selection = _PresetSelection(selected, overrides)
    cfg = selection.resolve(cfg)
    missing = sorted(selection.overrides.keys() - selection.used)
    if missing:
        raise ValueError(f"Unknown or inactive preset group(s): {', '.join(missing)}")
    return cfg


# ============================================================================
# CLI / Hydra integration
# ============================================================================


def resolve_task_config(
    task_name: str,
    agent_cfg_entry_point: str | None,
    play_mode: bool = False,
    overrides: Sequence[str] | None = None,
    env_cfg_entry_point: str = "env_cfg_entry_point",
):
    """Resolve env and agent configs with Hydra overrides, presets, scalars, and interpolations applied.

    Safe to call before launching a runtime -- callable config values are stored as
    :class:`~isaaclab.utils.string.ResolvableString` and resolved lazily on
    first use, so no implementation modules are imported eagerly.

    Args:
        task_name: Task name (e.g., "IsaacContrib-Velocity-Flat-AnymalC").
        agent_cfg_entry_point: Agent config entry point key (e.g., "rsl_rl_cfg_entry_point").
        play_mode: Whether to apply the play-mode overrides defined by the environment
            configuration's ``play_mode`` method after loading. Defaults to False.
        overrides: Optional Hydra arguments to use instead of reading them from
            :data:`sys.argv`. This keeps programmatic task composition on the same
            path as command-line composition. Defaults to None.
        env_cfg_entry_point: Registered environment configuration for this workflow.

    Returns:
        Tuple of (env_cfg, agent_cfg) fully resolved.
    """
    task = task_name.split(":")[-1]
    env_cfg, agent_cfg, hydra_args = register_task(
        task, agent_cfg_entry_point, play_mode=play_mode, overrides=overrides, env_cfg_entry_point=env_cfg_entry_point
    )
    if not hydra_args:
        return replace_strings_with_env_cfg_spaces(env_cfg), agent_cfg

    resolved = {}
    original_argv, sys.argv = sys.argv, [sys.argv[0]] + hydra_args

    @hydra.main(config_path=None, config_name=task)
    def hydra_main(hydra_cfg, env_cfg=env_cfg, agent_cfg=agent_cfg):
        env_cfg, agent_cfg = _apply_resolved_config(env_cfg, agent_cfg, hydra_cfg)
        resolved.update(env_cfg=replace_strings_with_env_cfg_spaces(env_cfg), agent_cfg=agent_cfg)

    try:
        hydra_main()
    finally:
        sys.argv = original_argv
    return resolved["env_cfg"], resolved["agent_cfg"]


def register_task(
    task_name: str,
    agent_entry: str | None,
    play_mode: bool = False,
    overrides: Sequence[str] | None = None,
    env_cfg_entry_point: str = "env_cfg_entry_point",
) -> tuple:
    """Load configs, collect presets recursively, register base config to Hydra.

    Args:
        task_name: Task name (e.g., "Isaac-Reach-Franka").
        agent_entry: Agent config entry point key.
        play_mode: Whether to apply the play-mode overrides defined by the environment
            configuration's ``play_mode`` method after loading. Defaults to False.
        overrides: Optional Hydra arguments to compose instead of :data:`sys.argv`.
            Non-string literals replace resolved preset values; strings at preset paths select alternatives.
        env_cfg_entry_point: Registered environment configuration for this workflow.

    Returns:
        Tuple of ``(env_cfg, agent_cfg, hydra_args)`` where presets have been
        resolved and ``hydra_args`` contains the remaining non-preset Hydra
        overrides.
    """
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    env_cfg = load_cfg_from_registry(task_name, env_cfg_entry_point)
    agent_cfg = load_cfg_from_registry(task_name, agent_entry) if agent_entry else None

    targets = {target.value: target for target in PresetTarget}
    global_presets: list[str] = []
    requested_targets: dict[PresetTarget, set[str]] = {}
    visualizer = None
    override_items: list[tuple[str, Any, str]] = []
    hydra_args: list[str] = []
    for arg in sys.argv[1:] if overrides is None else overrides:
        if "=" not in arg:
            hydra_args.append(arg)
            continue
        key, val = arg.split("=", 1)
        target = targets.get(key.lstrip("-"))
        if target is None:
            override_items.append((key, _parse_val(val), arg))
            continue
        names = [v.strip() for v in val.split(",") if v.strip()]
        if target is PresetTarget.VISUALIZER:
            if names == ["none"]:
                warnings.warn("Omit visualizer=none to run headlessly.", FutureWarning, stacklevel=2)
                names = ["default"]
            if not names:
                raise ValueError("visualizer= requires a preset name.")
            visualizer = names
        else:
            global_presets.extend(names)
            if target.base_classes:
                requested_targets.setdefault(target, set()).update(names)

    # Literal values replace the resolved value after presets and play-mode overrides.
    explicit = {key: val for key, val, _arg in override_items if isinstance(val, str)}
    selection = _PresetSelection(global_presets, explicit, visualizer)
    cfgs = selection.resolve({"env": env_cfg, "agent": agent_cfg})
    env_cfg, agent_cfg = cfgs["env"], cfgs["agent"]

    unknown_presets = set(global_presets) - selection.matches.keys()
    if unknown_presets:
        # Include inactive alternatives from the original template.
        available = collect_presets(load_cfg_from_registry(task_name, env_cfg_entry_point), "env")
        if agent_entry:
            available.update(collect_presets(load_cfg_from_registry(task_name, agent_entry), "agent"))
        known_names = {name for fields in available.values() for name in fields}
        unknown = {
            _normalize_preset_name(name, known_names, PresetCfg._aliases, PresetCfg._quiet_aliases)
            for name in unknown_presets
        } - known_names
        # A task without this backend family reports an unmatched typed selector below.
        for target, names in requested_targets.items():
            if not any(target.matches(v) for fields in available.values() for k, v in fields.items() if k != "default"):
                unknown -= names
        if unknown:
            lines = [f"Unknown preset(s): {', '.join(sorted(unknown))}"]
            for name in sorted(unknown & _LEGACY_PRESET_ALIASES.keys()):
                lines.append(f"'{name}' was renamed to '{_LEGACY_PRESET_ALIASES[name]}'; this task declares neither.")
            lines.append("Available presets by config path:")
            lines.extend(
                f"  {path}: {', '.join(name for name in fields if name != 'default')}"
                for path, fields in available.items()
            )
            raise ValueError("\n".join(lines))

    missing = [
        f"{target.value}={name}"
        for target, names in requested_targets.items()
        for name in sorted(names)
        if target not in selection.matches.get(name, ())
    ]
    if missing:
        raise ValueError(
            f"Typed preset selector(s) {', '.join(missing)} did not match a selectable preset of that type for task "
            f"'{task_name}'. Choose a declared preset, or remove the selector(s) to use its registered default "
            "configuration."
        )
    if visualizer and not selection.matched_visualizer:
        from .presets import VISUALIZER_PRESET_FIELDS, MultiBackendVisualizerCfg

        sim = env_cfg.sim
        viewers = migrate_visualizer_cfgs(sim.visualizer_cfgs, sim.default_visualizer_cfg) or [VisualizerCfg()]
        sim.default_visualizer_cfg = None
        for viewer in viewers:
            choices = MultiBackendVisualizerCfg()
            backends = viewer.backend if isinstance(viewer.backend, list) else [viewer.backend]
            for backend in backends:
                vars(choices)[VISUALIZER_PRESET_FIELDS.get(backend.visualizer_type, backend.visualizer_type)] = backend
            viewer.backend = resolve_presets(choices, overrides={"": visualizer})
        sim.visualizer_cfgs = viewers

    # apply play-mode overrides after preset resolution so they act on the resolved
    # config, and before scalar overrides so explicit user values still win
    if play_mode and hasattr(env_cfg, "play_mode"):
        env_cfg.play_mode()

    for key, value, arg in override_items:
        if key in selection.used and isinstance(value, str):
            continue
        if key.startswith(("env.", "agent.")) and not key.endswith("+"):
            sec, path = key.split(".", 1)
            _setattr(cfgs[sec], path, value)
        else:
            hydra_args.append(arg)

    if not hydra_args and not _has_interpolations(cfgs):
        return env_cfg, agent_cfg, hydra_args

    return _compose_hydra(task_name, env_cfg, agent_cfg, hydra_args)


def _compose_hydra(task_name, env_cfg, agent_cfg, hydra_args):
    """Resolve interpolations or register the selected config for scalar overrides."""
    env_cfg = replace_env_cfg_spaces_with_strings(env_cfg)
    agent_dict = agent_cfg.to_dict() if agent_cfg is not None and hasattr(agent_cfg, "to_dict") else agent_cfg
    env_dict = to_dict(env_cfg)  # type: ignore[union-attr]
    cfg_dict = replace_slices_with_strings({"env": env_dict, "agent": agent_dict})
    hydra_cfg = OmegaConf.create(cfg_dict)

    if not hydra_args:
        env_cfg, agent_cfg = _apply_resolved_config(env_cfg, agent_cfg, hydra_cfg)
        return env_cfg, agent_cfg, hydra_args

    # Register plain config (no groups) - Hydra only handles global scalars
    ConfigStore.instance().store(name=task_name, node=hydra_cfg, replace=True)
    return env_cfg, agent_cfg, hydra_args


def _apply_resolved_config(env_cfg, agent_cfg, hydra_cfg) -> tuple:
    """Apply resolved values while preserving environment and agent configclass instances."""
    cfg_dict = replace_strings_with_slices(OmegaConf.to_container(hydra_cfg, resolve=True))
    update_from_dict(env_cfg, cfg_dict["env"])
    if isinstance(agent_cfg, dict) or agent_cfg is None:
        agent_cfg = cfg_dict["agent"]
    else:
        update_from_dict(agent_cfg, cfg_dict["agent"])
    return env_cfg, agent_cfg


def _setattr(obj, path: str, val):
    """Set nested attribute/key (e.g., "actions.arm_action.scale")."""
    *parts, leaf = path.split(".")
    for p in parts:
        obj = obj[p] if isinstance(obj, Mapping) else getattr(obj, p)
    if not isinstance(obj, dict) and not hasattr(obj, leaf):
        # A misspelled field is added beside the intended one, which keeps its value.
        warnings.warn(
            f"Override {path!r}: {type(obj).__name__} has no field {leaf!r}; it is added as a new attribute.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    if isinstance(obj, dict):
        obj[leaf] = val
    else:
        setattr(obj, leaf, val)


def _parse_val(s: str):
    """Parse string to Python value (bool, None, int, float, or str)."""
    if s.lower() in _LITERAL_MAP:
        return _LITERAL_MAP[s.lower()]
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


def setup_preset_cli(
    parser: argparse.ArgumentParser, argv: list[str] | None = None
) -> tuple[argparse.Namespace, list[str]]:
    """Register the preset-selection help description and parse argv.

    Must be called *after* launcher flags and script-specific arguments are
    registered on ``parser`` -- otherwise those unknown tokens land in
    ``parse_known_args``'s remainder.

    The remainder contains canonical preset selectors, Hydra path overrides,
    and unknown flags. Launcher arguments are parsed
    first so their values are never interpreted as task selectors.

    Does not mutate ``sys.argv``; the caller assigns
    ``sys.argv = [sys.argv[0]] + remaining`` when ready, so any argv-aware logic
    that re-reads ``sys.argv`` (e.g. an external callback) runs against the
    user's original command line first.

    Args:
        parser: Caller's argument parser. An ``argument_group`` is attached
            for help-time variant discovery. No preset selector arguments are
            added, so the Namespace gains no preset attributes.
        argv: Arguments to parse, including help-time task selection. Defaults to ``sys.argv[1:]``.
    Returns:
        Parsed launcher arguments and normalized task overrides, ready to hand
        to Hydra via ``sys.argv`` or :func:`~isaaclab_tasks.utils.hydra.resolve_task_config`.

    Raises:
        SystemExit: If help is requested or selector arguments are missing or conflicting.
    """
    args_to_parse = sys.argv[1:] if argv is None else argv
    help_requested = "-h" in args_to_parse or "--help" in args_to_parse
    variants = None
    if help_requested:
        # Read the task before the main parser's help action exits.
        task_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        task_parser.add_argument("--task")
        task_args, _ = task_parser.parse_known_args(args_to_parse)
        if task_args.task:
            _, variants = _task_presets(task_args.task)
    if parser.formatter_class is argparse.HelpFormatter:
        parser.formatter_class = argparse.RawDescriptionHelpFormatter
    description = ["Select named PresetCfg alternatives via Hydra-style overrides (key=value, no leading dashes):"]
    for target in PresetTarget:
        syntax = f"{target.value}=NAME"
        if target in (PresetTarget.VISUALIZER, PresetTarget.DOMAIN):
            syntax += "[,NAME,...]"
        meaning = (
            f"(typed) selects a {target.value} backend"
            if target.base_classes
            else "broadcast: applied to every matching PresetCfg"
        )
        description.append(f"    {syntax:23}   {meaning}" + (". Available:" if variants is not None else ""))
        if variants is not None:
            description.extend(f"                              - {name}" for name in variants[target])
            if not variants[target]:
                description.append("                              (none)")
    if variants is None:
        description.append("\nPass `--task=X` along with `--help` to see preset variants available for that task.")
    description.append(
        "\nAliases: --physics NAME, --renderer NAME, --visualizer NAME (--viz).\n"
        "Hydra also accepts path-targeted overrides like env.sim.physics=NAME."
    )
    parser.add_argument_group("preset selection", description="\n".join(description))
    if help_requested:
        parser.print_help()
        raise SystemExit(0)

    optional_value_consts = {
        option: action.const
        for action in parser._actions
        if action.nargs == argparse.OPTIONAL
        for option in action.option_strings
    }
    args_to_parse = [
        f"{token}={optional_value_consts[token]}" if token in optional_value_consts and "=" in next_token else token
        for token, next_token in zip(args_to_parse, [*args_to_parse[1:], ""])
    ]
    args, remaining = parser.parse_known_args(args_to_parse)
    overrides = []
    tokens = iter(remaining)
    for token in tokens:
        key, separator, value = token.partition("=")
        if key in ("--physics", "--renderer", "--visualizer", "--viz"):
            value = value if separator else next(tokens, "")
            if not value or value.startswith("-") or "=" in value:
                parser.error(f"{key} requires a preset name.")
            key = "visualizer" if key == "--viz" else key[2:]
            token = f"{key}={value}"
        overrides.append(token)

    for key in ("physics", "renderer", "visualizer"):
        selected = {token[len(key) + 1 :] for token in overrides if token.startswith(f"{key}=")}
        # An empty selection suppresses configured windows at launch without overriding task presets.
        if not selected and vars(args).get(key) == []:
            continue
        value = vars(args).pop(key, None)
        if selected and value is parser.get_default(key):
            value = None
        if value:
            value = ",".join(value) if isinstance(value, list) else value
            if value not in selected:
                overrides.append(f"{key}={value}")
                selected.add(value)
        if len(selected) > 1:
            parser.error(f"Conflicting {key} selections: {', '.join(sorted(selected))}.")
    return args, overrides


def enumerate_task_presets(task_name: str) -> dict[PresetTarget, list[str]] | None:
    """Return the available preset names for *task_name*, bucketed by selector type.

    Args:
        task_name: Gymnasium task ID (e.g. ``"Isaac-Cartpole"``).

    Returns:
        A mapping ``{PresetTarget: sorted list of preset names}`` on success.
        Returns ``None`` if the env config cannot be loaded (import error,
        missing registration, etc.).  The ``"default"`` fallback is excluded
        from every list because it is implicit, not a user-selectable name.
    """
    try:
        _, variants = _task_presets(task_name)
        return variants
    except Exception:
        return None


def _task_presets(task_name: str) -> tuple[_PresetTree, dict[PresetTarget, list[str]]]:
    """Index the registered template and group its alternatives, including inactive branches."""
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    tree = _PresetTree(load_cfg_from_registry(task_name, "env_cfg_entry_point"))
    typed_targets = [t for t in PresetTarget if t.base_classes]
    result: dict[PresetTarget, set[str]] = {target: set() for target in PresetTarget}
    for path_dict in tree.presets.values():
        families = {target for target in typed_targets if any(target.matches(cfg) for cfg in path_dict.values())}
        for name, cfg in path_dict.items():
            if name == "default":
                continue
            matched = next((target for target in typed_targets if target.matches(cfg)), PresetTarget.DOMAIN)
            if (cfg is None or (isinstance(cfg, list) and not cfg)) and len(families) == 1:
                matched = next(iter(families))
            result[matched].add(name)
    if not result[PresetTarget.VISUALIZER]:
        from .presets import VISUALIZER_PRESET_FIELDS, MultiBackendVisualizerCfg

        spelling = {field: name for name, field in VISUALIZER_PRESET_FIELDS.items()}
        result[PresetTarget.VISUALIZER].update(
            spelling.get(name, name) for name in _preset_fields(MultiBackendVisualizerCfg()) if name != "default"
        )
    return tree, {target: sorted(names) for target, names in result.items()}


_SELECTORS = ("physics", "renderer", "presets")


def task_run_overrides(run: tuple[str | None, str | None, str | None]) -> list[str]:
    """Return the command-line tokens of a ``(physics, renderer, presets)`` run, e.g. ``["physics=ovphysx"]``."""
    return [f"{selector}={name}" for selector, name in zip(_SELECTORS, run) if name is not None]


def is_task_run_launchable(task_name: str, run: tuple[str | None, str | None, str | None]) -> bool:
    """Return whether a ``(physics, renderer, presets)`` run of *task_name* resolves, passes the env config's
    checks, and can launch headless.

    A rejected combination is one whose resolution or validation raises :class:`ValueError`; any other
    error propagates.
    """
    try:
        env_cfg, _ = resolve_task_config(task_name, None, overrides=task_run_overrides(run))
        validate(env_cfg)
        validate_launch(env_cfg, {"visualizer": []})
    except ValueError:
        return False
    return True


def resolve_task_runs(task_name: str) -> list[tuple[str | None, str | None, str | None]] | None:
    """Return the preset combinations of *task_name* that can launch, one per distinct config.

    Each physics and renderer preset, or leaving that axis to the config, is crossed with each domain
    preset in turn. Each distinct selection is validated with the env config's own checks and
    checked with :func:`~isaaclab.app.validate_launch` for a headless launch. Combinations
    that resolve to the same config, such as ``physics=physx`` and the backend it selects, are
    reported once, by their most explicit spelling.

    Only one domain preset is applied per run, so a task with several independent domain
    presets supports more combinations than are listed. A rejected combination is one whose
    resolution or validation raises :class:`ValueError`; any other error propagates.

    Args:
        task_name: Gymnasium task ID (e.g. ``"Isaac-Cartpole-Camera-Direct"``).

    Returns:
        ``(physics, renderer, presets)`` names per run, ``None`` on an axis left to the config. The
        first run is the one the task uses when no names are passed, unless that run cannot launch.
        ``None`` if the task's env config cannot be loaded.
    """
    try:
        tree, preset_map = _task_presets(task_name)
    except Exception:
        return None
    physics, renderers = preset_map[PresetTarget.PHYSICS], preset_map[PresetTarget.RENDERER]
    domains = [name for name in preset_map[PresetTarget.DOMAIN] if name not in physics and name not in renderers]
    candidates = product([None, *physics], [None, *renderers], [None, *domains])

    runs: dict[str, tuple[str | None, str | None, str | None]] = {}
    outcomes = {}
    for run in candidates:
        try:
            selection, choices = tree.select(run)
            fresh = selection not in outcomes
            if fresh:
                outcomes[selection] = None
                env_cfg = tree.materialize(choices)
                if tree.interpolated and _has_interpolations(env_cfg):
                    env_cfg, _, _ = _compose_hydra(task_name, env_cfg, None, [])
                replace_strings_with_env_cfg_spaces(env_cfg)
                validate(env_cfg)
                validate_launch(env_cfg, {"visualizer": []})
        except ValueError:
            continue
        if fresh:
            outcomes[selection] = repr(to_dict(env_cfg))
        key = outcomes[selection]
        if key is not None and (key not in runs or run.count(None) < runs[key].count(None)):
            runs[key] = run
    return list(runs.values())
