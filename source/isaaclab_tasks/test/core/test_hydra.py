# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Self-contained tests for Hydra configuration utilities.

These tests verify the REPLACE-only preset system without depending on
external environment configurations.
"""

import warnings
from copy import deepcopy
from dataclasses import dataclass

import pytest

from isaaclab.utils import clone, configclass

from isaaclab_tasks.utils import hydra as hydra_mod
from isaaclab_tasks.utils.hydra import (
    PresetCfg,
    collect_presets,
    preset,
    resolve_presets,
    variant_presets,
)

# =============================================================================
# Leaf config classes (reused across all test sections)
# =============================================================================


@configclass
class PhysxCfg:
    backend: str = "physx"
    dt: float = 0.005
    substeps: int = 2


@configclass
class NewtonCfg:
    backend: str = "newton"
    dt: float = 0.002
    substeps: int = 4
    solver_iterations: int = 8


@configclass
class NoiselessObservationsCfg:
    enable_corruption: bool = False
    concatenate_terms: bool = True
    noise_scale: float = 0.0


@configclass
class FastObservationsCfg:
    enable_corruption: bool = False
    concatenate_terms: bool = False
    noise_scale: float = 0.0


@configclass
class SmallPolicyCfg:
    actor_hidden_dims: list = [64, 32]


@configclass
class FastPolicyCfg:
    actor_hidden_dims: list = [32, 16]


# =============================================================================
# Composite configs using PresetCfg
# =============================================================================


@configclass
class SampleEnvCfg:
    decimation: int = 4
    sim_dt: float = 0.005


@configclass
class SampleAgentCfg:
    max_iterations: int = 1000
    learning_rate: float = 3e-4


@configclass
class SimBackendCfg(PresetCfg):
    default: PhysxCfg = PhysxCfg()
    newton_mjwarp: NewtonCfg = NewtonCfg()


@configclass
class ObsModeCfg(PresetCfg):
    default: NoiselessObservationsCfg = NoiselessObservationsCfg()
    fast: FastObservationsCfg = FastObservationsCfg()


@configclass
class PolicyModeCfg(PresetCfg):
    default: SmallPolicyCfg = SmallPolicyCfg()
    fast: FastPolicyCfg = FastPolicyCfg()


@configclass
class PresetCfgEnvCfg:
    decimation: int = 4
    range: tuple[float, float] = (0.6, 1.7)
    backend: SimBackendCfg = SimBackendCfg()
    observations: ObsModeCfg = ObsModeCfg()


@configclass
class PresetCfgAgentCfg:
    learning_rate: float = 3e-4
    policy: PolicyModeCfg = PolicyModeCfg()


@configclass
class RootAgentCfg(PresetCfg):
    """Root-level PresetCfg -- the agent config itself is a PresetCfg."""

    default: SampleAgentCfg = SampleAgentCfg()
    fast: SampleAgentCfg = SampleAgentCfg(max_iterations=100, learning_rate=1e-3)


# -- Nested PresetCfg-inside-PresetCfg (mirrors scene.base_camera pattern) --


@configclass
class CameraSmallCfg:
    width: int = 64
    height: int = 64


@configclass
class CameraLargeCfg:
    width: int = 256
    height: int = 256


@configclass
class CameraWideCfg:
    width: int = 512
    height: int = 128


@configclass
class CameraPresetCfg(PresetCfg):
    small: CameraSmallCfg = CameraSmallCfg()
    large: CameraLargeCfg = CameraLargeCfg()
    default: CameraSmallCfg = CameraSmallCfg()


@configclass
class WideCameraPresetCfg(PresetCfg):
    small: CameraWideCfg = CameraWideCfg()
    default: CameraWideCfg = CameraWideCfg()


@configclass
class BaseSceneCfg:
    num_envs: int = 1024
    camera: PresetCfg | None = None


@configclass
class ScenePresetCfg(PresetCfg):
    default: BaseSceneCfg = BaseSceneCfg()
    wide_camera: BaseSceneCfg = BaseSceneCfg(camera=WideCameraPresetCfg())
    with_camera: BaseSceneCfg = BaseSceneCfg(camera=CameraPresetCfg())


@configclass
class NestedPresetEnvCfg:
    decimation: int = 4
    scene: ScenePresetCfg = ScenePresetCfg()


# -- Scalar PresetCfg and actuator configs (shared by scalar + dict sections) --


@configclass
class ScalarPresetCfg(PresetCfg):
    default: float = 0.0
    newton_mjwarp: float = 0.01


@configclass
class ActuatorWithPresetCfg:
    joint_names: list = [".*"]
    stiffness: float = 40.0
    damping: float = 5.0
    armature: ScalarPresetCfg = ScalarPresetCfg()


# -- Deep-nested dict configs (event term params pattern) --


@configclass
class OffsetCfg(PresetCfg):
    """Mimics task-specific offset presets (e.g., AssembledOffsetCfg)."""

    task_a: tuple = (0.0, 0.0, 0.01)
    task_b: tuple = (0.02, 0.0, 0.005)
    default: tuple = task_a


@configclass
class FractionCfg(PresetCfg):
    task_a: tuple = (0.05, 0.5)
    task_b: tuple = (0.3, 1.0)
    default: tuple = task_a


@configclass
class JointNamesCfg(PresetCfg):
    default: list[str] | None = None
    robot_a: list[str] = None
    robot_b: list[str] = None


@configclass
class EntityCfg:
    """Mimics SceneEntityCfg with a preset-valued field."""

    name: str = "robot"
    joint_names: list[str] | None = None


@configclass
class InnerTermCfg:
    """Mimics an EventTermCfg with params containing presets."""

    func: str = "reset_fn"
    params: dict = None

    def __post_init__(self):
        if self.params is None:
            self.params = {
                "offset": OffsetCfg(),
                "fraction": FractionCfg(),
                "robot_cfg": EntityCfg(name="robot", joint_names=JointNamesCfg()),
            }


@configclass
class OuterTermCfg:
    """Mimics a chained reset term with nested terms dict."""

    func: str = "chain_fn"
    params: dict = None

    def __post_init__(self):
        if self.params is None:
            self.params = {
                "terms": {
                    "step_one": InnerTermCfg(),
                }
            }


@configclass
class DeepDictEnvCfg:
    decimation: int = 4
    events: OuterTermCfg = OuterTermCfg()


@configclass
class DictPresetTermCfg:
    """Outer term where the terms dict is itself a preset (resolves to a dict)."""

    func: str = "term_choice"
    params: dict = None

    def __post_init__(self):
        if self.params is None:
            self.params = {
                "terms": preset(
                    default={
                        "strategy_a": InnerTermCfg(),
                        "strategy_b": InnerTermCfg(),
                    },
                    alt={
                        "strategy_a": InnerTermCfg(),
                    },
                ),
            }


@configclass
class PresetResolvesToDictEnvCfg:
    decimation: int = 4
    events: DictPresetTermCfg = DictPresetTermCfg()


# =============================================================================
# Helpers
# =============================================================================


def _register(env_cfg, agent_cfg=None, overrides=()):
    """Run :func:`register_task`, the production CLI override path, on copies of the given configs."""
    import gymnasium as gym

    agent_cfg = PresetCfgAgentCfg() if agent_cfg is None else agent_cfg
    task = "Isaac-Hydra-Overrides-Test"
    entry_points = {
        "env_cfg_entry_point": lambda: clone(env_cfg),
        "agent_cfg_entry_point": lambda: deepcopy(agent_cfg) if isinstance(agent_cfg, dict) else clone(agent_cfg),
    }
    gym.register(id=task, entry_point="dummy:Env", kwargs=entry_points)
    try:
        return hydra_mod.register_task(task, "agent_cfg_entry_point", overrides=list(overrides))
    finally:
        del gym.registry[task]


def _apply(env_cfg, agent_cfg=None, global_presets=(), preset_sel=(), preset_scalar=()):
    """Resolve presets and apply overrides given as CLI tokens through :func:`_register`."""
    overrides = [f"presets={','.join(global_presets)}"] if global_presets else []
    overrides += [f"{sec}.{path}={name}" if path else f"{sec}={name}" for sec, path, name in preset_sel]
    overrides += [f"{path}={value}" for path, value in preset_scalar]
    env_cfg, agent_cfg, _ = _register(env_cfg, agent_cfg, overrides)
    return env_cfg, agent_cfg


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def class_presets():
    """Fresh configs using PresetCfg pattern."""
    return PresetCfgEnvCfg(), PresetCfgAgentCfg()


# =============================================================================
# Tests: collect_presets
# =============================================================================


def test_collect_presets_class_style():
    """PresetCfg fields discovered at correct paths."""
    presets = collect_presets(PresetCfgEnvCfg())
    assert "backend" in presets
    assert set(presets["backend"].keys()) == {"default", "newton_mjwarp"}
    assert isinstance(presets["backend"]["default"], PhysxCfg)
    assert isinstance(presets["backend"]["newton_mjwarp"], NewtonCfg)


def test_legacy_newton_attribute_alias_warns():
    """Python access to the legacy ``newton`` preset aliases to ``newton_mjwarp`` during deprecation."""
    cfg = SimBackendCfg()
    with pytest.warns(FutureWarning, match="Preset 'newton' is deprecated"):
        assert cfg.newton is cfg.newton_mjwarp


def test_legacy_kamino_attribute_alias_warns():
    """Python access to the legacy ``kamino`` preset aliases to ``newton_kamino`` during deprecation."""

    @configclass
    class _SolverPresetsCfg(PresetCfg):
        default: PhysxCfg = PhysxCfg()
        newton_kamino: NewtonCfg = NewtonCfg()

    cfg = _SolverPresetsCfg()
    with pytest.warns(FutureWarning, match="Preset 'kamino' is deprecated"):
        assert cfg.kamino is cfg.newton_kamino


@pytest.mark.parametrize(
    "legacy_name,canonical_name",
    [
        ("ovrtx_renderer", "ovrtx"),
    ],
)
def test_legacy_renderer_suffix_attribute_alias_warns(legacy_name, canonical_name):
    """The suffixed renderer preset names alias to their ``_renderer``-less fields during deprecation."""

    @configclass
    class _RendererPresetsCfg(PresetCfg):
        default: PhysxCfg = PhysxCfg()
        ovrtx: PhysxCfg = PhysxCfg()

    cfg = _RendererPresetsCfg()
    with pytest.warns(FutureWarning, match=f"Preset '{legacy_name}' is deprecated"):
        assert getattr(cfg, legacy_name) is getattr(cfg, canonical_name)


def test_legacy_alias_suppressed_when_legacy_name_is_real_field():
    """An env that legitimately defines ``newton`` should not warn or be remapped."""

    @configclass
    class _ShadowingCfg(PresetCfg):
        default: PhysxCfg = PhysxCfg()
        newton: PhysxCfg = PhysxCfg()
        newton_mjwarp: NewtonCfg = NewtonCfg()

    cfg = _ShadowingCfg()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert cfg.newton is not cfg.newton_mjwarp
        assert isinstance(cfg.newton, PhysxCfg)


def test_presetcfg_attribute_error_for_unknown_attribute():
    """Plain missing attributes should raise ``AttributeError`` (not warn or alias)."""
    cfg = SimBackendCfg()
    assert not hasattr(cfg, "completely_unknown")
    with pytest.raises(AttributeError, match="completely_unknown"):
        _ = cfg.completely_unknown


def test_user_stacklevel_warning_origin_is_outside_hydra_module():
    """``_normalize_preset_name`` warnings should not be attributed to hydra.py itself."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        _apply(PresetCfgEnvCfg(), global_presets=["newton"])
    deprecations = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert deprecations, "expected a FutureWarning from the legacy alias"
    assert deprecations[0].filename != hydra_mod.__file__, (
        f"warning was attributed to hydra.py ({deprecations[0].filename}); user_stacklevel should "
        f"point outside the module"
    )


def test_collect_presets_root_level():
    """Root-level PresetCfg collected at path=''."""
    presets = collect_presets(RootAgentCfg())
    assert "" in presets
    assert set(presets[""].keys()) == {"default", "fast"}
    assert isinstance(presets[""]["default"], SampleAgentCfg)
    assert presets[""]["fast"].max_iterations == 100


# =============================================================================
# Tests: CLI overrides
# =============================================================================


def test_register_task_mixed_overrides():
    """Global presets, path presets, preset-path scalars, global scalars, and bare args apply together."""
    env = PresetCfgEnvCfg()
    env.decimation = preset(default=4, fast=8)
    env.range = preset(default=(0.6, 1.7), fast=(0.25, 2.5))
    agent = PresetCfgAgentCfg()
    agent.learning_rate = preset(default=3e-4, fast=1e-3)
    overrides = [
        "presets=fast",
        "env.decimation=10",
        "env.range=(0.1, 0.9)",
        "agent.learning_rate=fast",
        "agent.learning_rate=1e-5",
        "env.backend=newton_mjwarp",
        "env.backend.dt=0.001",
        "--flag",
    ]
    env_cfg, agent_cfg, hydra_args = _register(env, agent, overrides)
    assert isinstance(env_cfg.observations, FastObservationsCfg)
    assert isinstance(agent_cfg.policy, FastPolicyCfg)
    assert isinstance(env_cfg.backend, NewtonCfg)
    assert env_cfg.backend.dt == 0.001
    assert env_cfg.decimation == 10
    assert env_cfg.range == (0.1, 0.9)
    assert agent_cfg.learning_rate == 1e-5
    assert hydra_args == ["--flag"]


def test_register_task_warns_about_a_misspelled_field():
    """A misspelled env override warns that it adds a field beside the one it was meant to set."""
    with pytest.warns(UserWarning, match="has no field 'decimaton'"):
        env_cfg, _, _ = _register(PresetCfgEnvCfg(), overrides=["env.decimaton=10"])
    assert env_cfg.decimation == 4
    with pytest.warns(UserWarning, match="has no field 'dtt'"):
        _register(PresetCfgEnvCfg(), overrides=["env.backend.dtt=0.001"])


def test_resolve_task_config_replaces_task_without_migration_warnings(monkeypatch, tmp_path):
    """Repeated composition uses the latest task config without Hydra migration warnings."""
    import sys

    import gymnasium as gym

    task = "Isaac-Hydra-Repeated-Resolve-Test"
    gym.register(
        id=task,
        entry_point="dummy:Env",
        kwargs={"env_cfg_entry_point": SampleEnvCfg, "agent_cfg_entry_point": SampleAgentCfg},
    )
    monkeypatch.setattr(sys, "argv", ["test"])
    original_argv = sys.argv
    try:
        for decimation in (4, 8):
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                env_cfg, agent_cfg = hydra_mod.resolve_task_config(
                    task,
                    "agent_cfg_entry_point",
                    overrides=[
                        f"env.decimation={decimation}",
                        f"hydra.run.dir={tmp_path.as_posix()}",
                        "hydra.output_subdir=null",
                        "hydra/job_logging=none",
                        "hydra/hydra_logging=none",
                    ],
                )
            assert env_cfg.decimation == decimation
            assert agent_cfg.learning_rate == 3e-4
            assert sys.argv is original_argv
    finally:
        del gym.registry[task]


def test_register_task_resolves_interpolations_after_overrides():
    """Resolve dictionary agent interpolations after presets and scalar overrides without extra Hydra arguments."""
    env = PresetCfgEnvCfg()
    env.decimation = preset(default=4, fast=8)
    agent = {"params": "${env.backend}", "rollout_length": "${env.decimation}"}

    env_cfg, agent_cfg, hydra_args = _register(
        env, agent, overrides=["presets=fast", "env.decimation=12", "env.backend.dt=0.001"]
    )

    assert env_cfg.decimation == agent_cfg["rollout_length"] == 12
    assert agent_cfg["params"] == {"backend": "physx", "dt": 0.001, "substeps": 2}
    assert hydra_args == []


# =============================================================================
# Tests: PresetCfg resolution (nested + broadcast + root)
# =============================================================================


def test_presetcfg_auto_default(class_presets):
    """'default' field auto-applied when no CLI override."""
    env_cfg, agent_cfg = _apply(*class_presets)
    assert isinstance(env_cfg.backend, PhysxCfg)
    assert isinstance(env_cfg.observations, NoiselessObservationsCfg)
    assert isinstance(agent_cfg.policy, SmallPolicyCfg)


def test_presetcfg_global_broadcast(class_presets):
    """Global preset 'fast' broadcasts across env and agent PresetCfg fields."""
    env_cfg, agent_cfg = _apply(*class_presets, global_presets=["fast"])
    assert isinstance(env_cfg.observations, FastObservationsCfg)
    assert isinstance(agent_cfg.policy, FastPolicyCfg)


def test_presetcfg_path_selection_others_default(class_presets):
    """Path preset on one field, others get auto-default."""
    env_cfg, agent_cfg = _apply(*class_presets, preset_sel=[("env", "backend", "newton_mjwarp")])
    assert isinstance(env_cfg.backend, NewtonCfg)
    assert env_cfg.backend.dt == 0.002
    assert isinstance(env_cfg.observations, NoiselessObservationsCfg)
    assert isinstance(agent_cfg.policy, SmallPolicyCfg)


def test_root_presetcfg_auto_default():
    """Root-level PresetCfg auto-applies 'default'."""
    env_cfg, agent_cfg = _apply(SampleEnvCfg(), RootAgentCfg())
    assert isinstance(agent_cfg, SampleAgentCfg)
    assert agent_cfg.max_iterations == 1000


def test_root_presetcfg_cli_selection():
    """Root-level PresetCfg resolved via path selection."""
    env_cfg, agent_cfg = _apply(SampleEnvCfg(), RootAgentCfg(), preset_sel=[("agent", "", "fast")])
    assert isinstance(agent_cfg, SampleAgentCfg)
    assert agent_cfg.max_iterations == 100
    assert agent_cfg.learning_rate == 1e-3


def test_root_presetcfg_global_preset():
    """Root-level PresetCfg resolved via global preset."""
    env_cfg, agent_cfg = _apply(SampleEnvCfg(), RootAgentCfg(), global_presets=["fast"])
    assert isinstance(agent_cfg, SampleAgentCfg)
    assert agent_cfg.max_iterations == 100


# =============================================================================
# Tests: nested PresetCfg inside PresetCfg
# =============================================================================


def test_chained_presets_keep_all_names_at_the_same_path():
    """Both the outer and inner selector can be reached through a global override."""
    cfg = {"mode": preset(default=preset(default=1, inner=2), outer=3)}
    assert set(collect_presets(cfg)["mode"]) == {"default", "inner", "outer"}
    assert resolve_presets(cfg, selected=["inner"]) == {"mode": 2}


def test_collect_nested_presetcfg():
    """PresetCfg inside another PresetCfg's alternatives is discovered."""
    presets = collect_presets(NestedPresetEnvCfg())
    assert "scene" in presets
    assert set(presets["scene"].keys()) == {"default", "wide_camera", "with_camera"}
    assert "scene.camera" in presets
    assert set(presets["scene.camera"].keys()) == {"small", "large", "default"}
    assert isinstance(presets["scene.camera"]["small"], CameraSmallCfg)
    assert isinstance(presets["scene.camera"]["large"], CameraLargeCfg)


def test_nested_presetcfg_pruned_when_parent_has_none():
    """When scene auto-defaults to default (camera=None), nested camera preset is pruned."""
    env_cfg, _ = _apply(NestedPresetEnvCfg())
    assert isinstance(env_cfg.scene, BaseSceneCfg)
    assert env_cfg.scene.camera is None


def test_nested_presetcfg_auto_default_with_camera():
    """When with_camera scene is selected, camera auto-defaults to small (the default)."""
    env_cfg, _ = _apply(NestedPresetEnvCfg(), global_presets=["with_camera"])
    assert isinstance(env_cfg.scene, BaseSceneCfg)
    assert isinstance(env_cfg.scene.camera, CameraSmallCfg)
    assert env_cfg.scene.camera.width == 64


def test_nested_presetcfg_global_broadcast():
    """Global preset resolves both outer and nested PresetCfg."""
    env_cfg, _ = _apply(NestedPresetEnvCfg(), global_presets=["with_camera", "large"])
    assert isinstance(env_cfg.scene, BaseSceneCfg)
    assert isinstance(env_cfg.scene.camera, CameraLargeCfg)
    assert env_cfg.scene.camera.width == 256


def test_nested_presetcfg_path_selection():
    """Path selection on nested PresetCfg resolves correctly."""
    sel = [("env", "scene", "with_camera"), ("env", "scene.camera", "large")]
    env_cfg, _ = _apply(NestedPresetEnvCfg(), preset_sel=sel)
    assert isinstance(env_cfg.scene, BaseSceneCfg)
    assert isinstance(env_cfg.scene.camera, CameraLargeCfg)
    assert env_cfg.scene.camera.width == 256


def test_nested_presetcfg_global_preset_uses_selected_parent_branch():
    """Same nested preset names should resolve inside the selected parent branch."""
    env_cfg, _ = _apply(NestedPresetEnvCfg(), global_presets=["wide_camera", "small"])

    assert isinstance(env_cfg.scene, BaseSceneCfg)
    assert isinstance(env_cfg.scene.camera, CameraWideCfg)


def test_nested_presetcfg_path_preset_uses_selected_parent_branch():
    """Unqualified public paths should still resolve against the selected active branch."""
    sel = [("env", "scene", "wide_camera"), ("env", "scene.camera", "small")]
    env_cfg, _ = _apply(NestedPresetEnvCfg(), preset_sel=sel)

    assert isinstance(env_cfg.scene, BaseSceneCfg)
    assert isinstance(env_cfg.scene.camera, CameraWideCfg)


# =============================================================================
# Tests: root-level PresetCfg with nested PresetCfg inside alternatives
# (mirrors CartpoleCameraEnvCfg structure)
# =============================================================================


@configclass
class RendererACfg:
    backend: str = "rtx"


@configclass
class RendererBCfg:
    backend: str = "warp"


@configclass
class RendererPresetCfg(PresetCfg):
    default: RendererACfg = RendererACfg()
    newton_warp: RendererBCfg = RendererBCfg()


@configclass
class SensorBaseCfg:
    data_types: list[str] = []
    width: int = 100
    height: int = 100
    renderer: RendererPresetCfg = RendererPresetCfg()


@configclass
class SensorPresetCfg(PresetCfg):
    default: SensorBaseCfg = SensorBaseCfg(data_types=["rgb"])
    depth: SensorBaseCfg = SensorBaseCfg(data_types=["depth"])


@configclass
class RootEnvBaseCfg:
    decimation: int = 2
    sensor: SensorPresetCfg = SensorPresetCfg()
    obs_shape: list[int] = [100, 100, 3]


@configclass
class RootPresetEnvCfg(PresetCfg):
    default: RootEnvBaseCfg = RootEnvBaseCfg()
    depth: RootEnvBaseCfg = RootEnvBaseCfg(obs_shape=[100, 100, 1])


def test_root_presetcfg_with_nested_preset_collect():
    """collect_presets discovers nested PresetCfg inside root PresetCfg alternatives."""
    presets = collect_presets(RootPresetEnvCfg())
    assert "" in presets
    assert set(presets[""].keys()) == {"default", "depth"}
    assert "sensor" in presets
    assert set(presets["sensor"].keys()) == {"default", "depth"}
    assert "sensor.renderer" in presets
    assert set(presets["sensor.renderer"].keys()) == {"default", "newton_warp"}


def test_root_presetcfg_resolve_defaults():
    """resolve_presets resolves nested PresetCfg inside root."""
    resolved = resolve_presets(RootPresetEnvCfg())
    assert isinstance(resolved, RootEnvBaseCfg)
    assert isinstance(resolved.sensor, SensorBaseCfg)
    assert resolved.sensor.data_types == ["rgb"]
    assert isinstance(resolved.sensor.renderer, RendererACfg)
    assert resolved.sensor.renderer.backend == "rtx"


@configclass
class OptionalFeatureCfg:
    buffer_size: int = 200
    export_path: str = "."


@configclass
class OptionalFeaturePresetCfg(PresetCfg):
    default = None
    enabled: OptionalFeatureCfg = OptionalFeatureCfg()


@configclass
class EnvWithOptionalFeatureCfg:
    decimation: int = 4
    optional_feature: OptionalFeaturePresetCfg = OptionalFeaturePresetCfg()


def test_presetcfg_none_default_auto_applies():
    """PresetCfg with default=None auto-applies None without crashing."""
    env_cfg, _ = _apply(EnvWithOptionalFeatureCfg())
    assert env_cfg.optional_feature is None


def test_presetcfg_none_default_cli_selects_enabled():
    """PresetCfg with default=None can be overridden to a real config via CLI."""
    env_cfg, _ = _apply(EnvWithOptionalFeatureCfg(), preset_sel=[("env", "optional_feature", "enabled")])
    assert isinstance(env_cfg.optional_feature, OptionalFeatureCfg)
    assert env_cfg.optional_feature.buffer_size == 200


def test_root_presetcfg_global_depth_resolves_nested():
    """Global preset=depth on root PresetCfg also resolves nested sensor and renderer."""
    env_cfg, _ = _apply(RootPresetEnvCfg(), global_presets=["depth"])
    assert isinstance(env_cfg, RootEnvBaseCfg)
    assert env_cfg.obs_shape == [100, 100, 1]
    assert isinstance(env_cfg.sensor, SensorBaseCfg), (
        f"sensor should be SensorBaseCfg, got {type(env_cfg.sensor).__name__}"
    )
    assert env_cfg.sensor.data_types == ["depth"]
    assert isinstance(env_cfg.sensor.renderer, RendererACfg), (
        f"renderer should be RendererACfg (default), got {type(env_cfg.sensor.renderer).__name__}"
    )


# =============================================================================
# Tests: scalar PresetCfg (e.g., armature=PresetCfg(default=0.0, newton_mjwarp=0.01))
# =============================================================================


@configclass
class ScalarPresetEnvCfg:
    decimation: int = 4
    actuator: ActuatorWithPresetCfg = ActuatorWithPresetCfg()


def test_scalar_presetcfg_resolve_default():
    """resolve_presets replaces scalar PresetCfg with its default value."""
    cfg = ScalarPresetEnvCfg()
    resolved = resolve_presets(cfg)
    assert resolved.actuator.armature == 0.0
    assert not isinstance(resolved.actuator.armature, PresetCfg)


# =============================================================================
# Tests: PresetCfg inside dict values (e.g., actuators["legs"].armature)
# =============================================================================


@configclass
class RobotCfg:
    prim_path: str = "/World/Robot"
    actuators: dict = None

    def __post_init__(self):
        if self.actuators is None:
            self.actuators = {"legs": ActuatorWithPresetCfg()}


@configclass
class DictPresetEnvCfg:
    decimation: int = 4
    robot: RobotCfg = RobotCfg()


def test_collect_presets_traverses_dict_values():
    """collect_presets finds PresetCfg inside dict-held configclass values."""
    cfg = DictPresetEnvCfg()
    presets = collect_presets(cfg)
    assert "robot.actuators.legs.armature" in presets
    assert presets["robot.actuators.legs.armature"]["default"] == 0.0
    assert presets["robot.actuators.legs.armature"]["newton_mjwarp"] == 0.01


def test_resolve_presets_traverses_dict_values():
    """resolve_presets resolves PresetCfg inside dict-held configclass values."""
    cfg = DictPresetEnvCfg()
    resolved = resolve_presets(cfg)
    assert resolved.robot.actuators["legs"].armature == 0.0
    assert not isinstance(resolved.robot.actuators["legs"].armature, PresetCfg)


def test_resolve_presets_keeps_unchanged_tuples_of_frozen_dataclasses():
    """resolve_presets does not reassign a frozen dataclass field whose tuple holds no preset."""

    @dataclass(frozen=True)
    class FrozenTermCfg:
        joint_ids: tuple = (0, 1)

    term = FrozenTermCfg()
    resolved = resolve_presets({"term": term})
    assert resolved["term"] is term


def test_dict_preset_global_newton_mjwarp():
    """Global preset=newton_mjwarp replaces dict-held scalar PresetCfg."""
    env_cfg, _ = _apply(DictPresetEnvCfg(), global_presets=["newton_mjwarp"])
    assert env_cfg.robot.actuators["legs"].armature == 0.01


def test_dict_preset_path_selection():
    """Path selection replaces dict-held scalar PresetCfg."""
    env_cfg, _ = _apply(DictPresetEnvCfg(), preset_sel=[("env", "robot.actuators.legs.armature", "newton_mjwarp")])
    assert env_cfg.robot.actuators["legs"].armature == 0.01
    assert env_cfg.robot.actuators["legs"].stiffness == 40.0


# =============================================================================
# Tests: rough terrain config regressions
# =============================================================================


def test_go2_rough_legacy_newton_alias_resolves_to_newton_mjwarp():
    """Real-config alias path: ``presets=newton`` against an actual env cfg resolves to newton_mjwarp."""
    from isaaclab_newton.physics import MJWarpSolverCfg

    from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg

    with pytest.warns(FutureWarning, match="Preset 'newton' is deprecated"):
        env_cfg, _ = _apply(UnitreeGo2RoughEnvCfg(), global_presets=["newton"])
    assert isinstance(env_cfg.sim.physics.solver_cfg, MJWarpSolverCfg)


def test_velocity_events_newton_mjwarp_keeps_base_com_randomization():
    """MJWarp velocity configs should retain base center-of-mass randomization."""
    from isaaclab_tasks.core.velocity import mdp
    from isaaclab_tasks.core.velocity.velocity_env_cfg import EventsCfg

    events = resolve_presets(EventsCfg(), {"newton_mjwarp"})

    assert events.base_com is not None
    assert events.base_com.func is mdp.randomize_rigid_body_com
    assert events.base_com.mode == "startup"
    assert events.base_com.params["com_range"] == {
        "x": (-0.05, 0.05),
        "y": (-0.05, 0.05),
        "z": (-0.01, 0.01),
    }


# =============================================================================
# Tests: PresetCfg inside deeply nested dicts (e.g., event term params)
# =============================================================================


def test_collect_presets_deep_nested_dicts():
    """collect_presets discovers PresetCfg inside dict->dict->configclass->dict chains."""
    cfg = DeepDictEnvCfg()
    presets = collect_presets(cfg)
    offset_path = "events.params.terms.step_one.params.offset"
    fraction_path = "events.params.terms.step_one.params.fraction"
    assert offset_path in presets, f"Expected '{offset_path}' in {list(presets.keys())}"
    assert fraction_path in presets, f"Expected '{fraction_path}' in {list(presets.keys())}"
    assert presets[offset_path]["task_a"] == (0.0, 0.0, 0.01)
    assert presets[offset_path]["task_b"] == (0.02, 0.0, 0.005)
    assert presets[fraction_path]["task_a"] == (0.05, 0.5)
    assert presets[fraction_path]["task_b"] == (0.3, 1.0)


def test_resolve_presets_deep_nested_dicts():
    """resolve_presets resolves presets inside deeply nested dicts."""
    cfg = DeepDictEnvCfg()
    resolved = resolve_presets(cfg)
    inner = resolved.events.params["terms"]["step_one"]
    assert inner.params["offset"] == (0.0, 0.0, 0.01)
    assert inner.params["fraction"] == (0.05, 0.5)
    assert not isinstance(inner.params["offset"], PresetCfg)
    assert not isinstance(inner.params["fraction"], PresetCfg)
    assert inner.params["robot_cfg"].joint_names is None
    assert not isinstance(inner.params["robot_cfg"].joint_names, PresetCfg)


def test_deep_nested_dict_global_preset():
    """Global preset=task_b replaces deeply nested dict presets."""
    env_cfg, _ = _apply(DeepDictEnvCfg(), global_presets=["task_b"])
    inner = env_cfg.events.params["terms"]["step_one"]
    assert inner.params["offset"] == (0.02, 0.0, 0.005), f"offset should be task_b value, got {inner.params['offset']}"
    assert inner.params["fraction"] == (0.3, 1.0), f"fraction should be task_b value, got {inner.params['fraction']}"


def test_deep_nested_dict_path_selection():
    """Path selection replaces a specific deeply nested dict preset."""
    sel = [("env", "events.params.terms.step_one.params.offset", "task_b")]
    env_cfg, _ = _apply(DeepDictEnvCfg(), preset_sel=sel)
    inner = env_cfg.events.params["terms"]["step_one"]
    assert inner.params["offset"] == (0.02, 0.0, 0.005)
    assert inner.params["fraction"] == (0.05, 0.5)


def test_deep_nested_dict_mixed_global_and_path():
    """Global preset applies to nested dicts, path selection overrides one."""
    sel = [("env", "events.params.terms.step_one.params.fraction", "task_a")]
    env_cfg, _ = _apply(DeepDictEnvCfg(), global_presets=["task_b"], preset_sel=sel)
    inner = env_cfg.events.params["terms"]["step_one"]
    assert inner.params["offset"] == (0.02, 0.0, 0.005)
    assert inner.params["fraction"] == (0.05, 0.5)


# =============================================================================
# Tests: preset resolving to dict containing further presets
# =============================================================================


def test_collect_presets_discovers_presets_inside_dict_valued_alternatives():
    """collect_presets must recurse into dict-valued preset alternatives to
    discover further PresetCfg nodes nested inside them.
    """
    cfg = PresetResolvesToDictEnvCfg()
    presets = collect_presets(cfg)
    for strategy in ("strategy_a", "strategy_b"):
        assert f"events.params.terms.{strategy}.params.offset" in presets
        assert f"events.params.terms.{strategy}.params.fraction" in presets


def test_resolve_preset_resolving_to_dict_walks_contents():
    """When a preset resolves to a dict, presets inside that dict are also resolved.

    Also verifies that PresetCfg(default=None) nested inside the resolved dict
    correctly resolves to None (not skipped).
    """
    cfg = PresetResolvesToDictEnvCfg()
    resolved = resolve_presets(cfg)

    terms = resolved.events.params["terms"]
    assert isinstance(terms, dict), f"Expected dict, got {type(terms)}"
    assert not isinstance(terms, PresetCfg), "Top-level preset was not resolved"

    for name, term in terms.items():
        entity = term.params["robot_cfg"]
        assert not isinstance(entity.joint_names, PresetCfg), (
            f"PresetCfg leaked into {name}.params.robot_cfg.joint_names"
        )
        assert entity.joint_names is None
        assert not isinstance(term.params["offset"], PresetCfg)
        assert not isinstance(term.params["fraction"], PresetCfg)


def test_resolve_preset_uses_class_level_override():
    """When a robot-specific module overrides PresetCfg.default at class level
    after instances are created, resolve_presets picks up the override."""

    @configclass
    class BodyNameCfg(PresetCfg):
        default: str = "generic_body"

    @configclass
    class TermWithBody:
        func: str = "some_fn"
        params: dict = None

        def __post_init__(self):
            if self.params is None:
                self.params = {"cfg": EntityCfg(name="robot", joint_names=BodyNameCfg())}

    @configclass
    class EnvWithBody:
        events: TermWithBody = TermWithBody()

    BodyNameCfg.default = "robot_specific_body"

    cfg = EnvWithBody()
    resolved = resolve_presets(cfg)
    assert resolved.events.params["cfg"].joint_names == "robot_specific_body"
    assert not isinstance(resolved.events.params["cfg"].joint_names, PresetCfg)


def test_resolve_presets_with_selected_name_in_deeply_nested_dict():
    """resolve_presets(cfg, {"task_b"}) must select task_b alternatives
    for PresetCfg instances nested inside dict-valued preset alternatives.
    """
    cfg = PresetResolvesToDictEnvCfg()
    resolved = resolve_presets(cfg, {"task_b"})

    terms = resolved.events.params["terms"]
    assert isinstance(terms, dict)
    for name, term in terms.items():
        assert term.params["offset"] == (0.02, 0.0, 0.005), (
            f"{name}: offset should be task_b, got {term.params['offset']}"
        )
        assert term.params["fraction"] == (0.3, 1.0), (
            f"{name}: fraction should be task_b, got {term.params['fraction']}"
        )


# =============================================================================
# Tests: preset() factory function
# =============================================================================


def test_preset_factory_creates_presetcfg():
    """preset() returns a PresetCfg subclass instance with correct fields."""
    p = preset(default=0.0, high=1.0, low=-1.0)
    assert isinstance(p, PresetCfg)
    assert p.default == 0.0
    assert p.high == 1.0
    assert p.low == -1.0


def test_preset_factory_collectable():
    """preset()-created instances are discovered by collect_presets."""

    @configclass
    class FactoryEnvCfg:
        damping: object = None

        def __post_init__(self):
            if self.damping is None:
                self.damping = preset(default=5.0, high=20.0)

    cfg = FactoryEnvCfg()
    presets = collect_presets(cfg)
    assert "damping" in presets
    assert presets["damping"]["default"] == 5.0
    assert presets["damping"]["high"] == 20.0


def test_preset_factory_requires_default():
    """preset() raises ValueError when 'default' is not provided."""
    with pytest.raises(ValueError, match="default"):
        preset(high=1.0, low=-1.0)


_SOLVER_VARIANTS = {
    "cpu": {"Fast": "Disabled", "Exact": "Enabled"},
    "gpu": {"Fast": "Enabled", "Exact": "Disabled"},
}


def test_variant_presets_spreads_groups_over_variant_sets():
    """variant_presets() returns one preset per variant set, keyed by the selected group."""
    presets = variant_presets(_SOLVER_VARIANTS, default="cpu", fast="gpu")
    assert set(presets) == {"Fast", "Exact"}
    assert (presets["Fast"].default, presets["Fast"].fast) == ("Disabled", "Enabled")
    assert (presets["Exact"].default, presets["Exact"].fast) == ("Enabled", "Disabled")


def test_variant_presets_requires_default():
    with pytest.raises(ValueError, match="default"):
        variant_presets(_SOLVER_VARIANTS, fast="gpu")


def test_variant_presets_rejects_mismatched_variant_sets():
    with pytest.raises(ValueError, match="different variant sets"):
        variant_presets({**_SOLVER_VARIANTS, "partial": {"Fast": "Enabled"}}, default="cpu", fast="partial")


# =============================================================================
# Tests: _collect_fields class-vs-instance priority
# =============================================================================


def test_collect_fields_prefers_class_attr_over_instance():
    """Class-level attr mutations take priority over instance attrs in collection.

    This mirrors the pattern where robot-specific modules (e.g., joint_pos_env_cfg.py)
    mutate PresetCfg class attributes after instances are already created.
    """

    @configclass
    class MutablePresetCfg(PresetCfg):
        default: str = "original_default"
        alt: str = "alternative"

    instance = MutablePresetCfg()
    assert instance.default == "original_default"

    MutablePresetCfg.default = "robot_specific_default"

    presets = collect_presets(instance)
    assert "" in presets
    assert presets[""]["default"] == "robot_specific_default"

    MutablePresetCfg.default = "original_default"


def test_collect_fields_includes_dynamic_class_attrs():
    """Fields added to PresetCfg class at runtime are discovered."""

    @configclass
    class ExtensiblePresetCfg(PresetCfg):
        default: str = "base"
        alt_a: str = "a"

    ExtensiblePresetCfg.alt_b = "b"

    instance = ExtensiblePresetCfg()
    presets = collect_presets(instance)
    assert "" in presets
    assert "alt_b" in presets[""]
    assert presets[""]["alt_b"] == "b"

    delattr(ExtensiblePresetCfg, "alt_b")


# =============================================================================
# Tests: override error handling
# =============================================================================


def test_unknown_preset_name_raises():
    """An explicit preset path with an unknown name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown preset 'nonexistent'"):
        _apply(PresetCfgEnvCfg(), preset_sel=[("env", "backend", "nonexistent")])


def test_conflicting_global_presets_raises():
    """Two global presets matching the same path cause ValueError."""

    @configclass
    class TwoAltsPresetCfg(PresetCfg):
        default: str = "d"
        opt_a: str = "a"
        opt_b: str = "b"

    @configclass
    class ConflictEnvCfg:
        mode: TwoAltsPresetCfg = TwoAltsPresetCfg()

    with pytest.raises(ValueError, match="Conflicting global presets"):
        _apply(ConflictEnvCfg(), global_presets=["opt_a", "opt_b"])


def test_aliased_global_presets_no_conflict():
    """Two global presets resolving to equal values do not raise.

    Mirrors the Lift ObjectCfg pattern where ``newton_mjwarp = cube`` creates
    separate but equal dataclass instances after @configclass processing.
    """

    @configclass
    class SharedCfg:
        value: int = 42

    cube_val = SharedCfg()
    mjwarp_val = SharedCfg()

    @configclass
    class AliasedPresetCfg(PresetCfg):
        default: str = "d"
        cube: SharedCfg = cube_val
        newton_mjwarp: SharedCfg = mjwarp_val

    @configclass
    class AliasedEnvCfg:
        mode: AliasedPresetCfg = AliasedPresetCfg()

    env_cfg = AliasedEnvCfg()
    presets = collect_presets(env_cfg)
    assert presets["mode"]["cube"] is not presets["mode"]["newton_mjwarp"]
    assert presets["mode"]["cube"] == presets["mode"]["newton_mjwarp"]
    env_cfg, _ = _apply(env_cfg, global_presets=["cube", "newton_mjwarp"])
    assert env_cfg.mode == SharedCfg()


# =============================================================================
# Tests: legacy preset aliases and root-level selection
# =============================================================================


def test_legacy_alias_resolves_in_global_and_path_selection(class_presets):
    """Legacy names resolve to their replacement in both ``presets=`` and path selections."""
    with pytest.warns(FutureWarning, match="Preset 'newton' is deprecated"):
        env_cfg, _ = _apply(*class_presets, global_presets=["newton"], preset_sel=[("env", "backend", "newton")])
    assert isinstance(env_cfg.backend, NewtonCfg)


def test_legacy_and_current_alias_do_not_conflict(class_presets):
    """``presets=newton,newton_mjwarp`` (legacy + current) resolves to one preset, not a conflict."""
    with pytest.warns(FutureWarning, match="Preset 'newton' is deprecated"):
        env_cfg, _ = _apply(*class_presets, global_presets=["newton", "newton_mjwarp"])
    assert isinstance(env_cfg.backend, NewtonCfg)


# =============================================================================
# Tests: _parse_val
# =============================================================================


def test_parse_val_types():
    """_parse_val converts strings to correct Python types."""
    from isaaclab_tasks.utils.hydra import _parse_val

    assert _parse_val("true") is True
    assert _parse_val("True") is True
    assert _parse_val("false") is False
    assert _parse_val("none") is None
    assert _parse_val("null") is None
    assert _parse_val("42") == 42
    assert isinstance(_parse_val("42"), int)
    assert _parse_val("3.14") == 3.14
    assert isinstance(_parse_val("3.14"), float)
    assert _parse_val("hello") == "hello"
    assert _parse_val('"quoted"') == "quoted"
    assert _parse_val("'single'") == "single"


# =============================================================================
# Tests: scalar override within preset path
# =============================================================================


def test_scalar_override_within_preset_path(class_presets):
    """Scalar overrides within preset paths are applied on top of the preset."""
    env_cfg, _ = _apply(
        *class_presets, preset_sel=[("env", "backend", "newton_mjwarp")], preset_scalar=[("env.backend.dt", "0.001")]
    )
    assert isinstance(env_cfg.backend, NewtonCfg)
    assert env_cfg.backend.dt == 0.001
    assert env_cfg.backend.substeps == 4


def test_scalar_override_kamino_solver_config():
    """Concrete Kamino solver fields can be overridden through Hydra scalar paths."""
    from isaaclab_newton.physics import KaminoPADMMSolverCfg, NewtonCfg

    @configclass
    class KaminoPhysicsPreset(PresetCfg):
        default: NewtonCfg = NewtonCfg()
        newton_kamino: NewtonCfg = NewtonCfg(solver_cfg=KaminoPADMMSolverCfg(sparse_jacobian=True))

    @configclass
    class KaminoEnvCfg:
        physics: KaminoPhysicsPreset = KaminoPhysicsPreset()

    env_cfg, _ = _apply(
        KaminoEnvCfg(),
        global_presets=["newton_kamino"],
        preset_scalar=[("env.physics.solver_cfg.dynamics_solver_cfg.max_iterations", "25")],
    )
    assert isinstance(env_cfg.physics.solver_cfg, KaminoPADMMSolverCfg)
    assert env_cfg.physics.solver_cfg.dynamics_solver_cfg.max_iterations == 25


# =============================================================================
# Tests: resolve_presets idempotency
# =============================================================================


def test_resolve_presets_idempotent():
    """Calling resolve_presets twice yields the same result."""
    cfg = PresetCfgEnvCfg()
    first = resolve_presets(cfg)
    second = resolve_presets(first)
    assert isinstance(second.backend, PhysxCfg)
    assert isinstance(second.observations, NoiselessObservationsCfg)
    assert second.backend.dt == first.backend.dt


def test_unknown_global_preset_name_detected(monkeypatch):
    """Unknown presets report the bad names, legacy renames, and available config paths; ``physx`` is no rename."""
    monkeypatch.setattr(
        "isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry",
        lambda *_: {"mode": preset(default=1, fast=2)},
    )
    with pytest.raises(ValueError, match="typo_preset") as error:
        hydra_mod.register_task("test", None, overrides=["presets=typo_preset,newton,physx"])
    assert "newton' was renamed to 'newton_mjwarp'" in str(error.value)
    assert "physx' was renamed" not in str(error.value)
    assert "env.mode" in str(error.value) and "fast" in str(error.value)


def test_resolve_presets_errors_on_no_default():
    """A PresetCfg with no 'default' field and no matching selected name
    must raise ValueError, not silently linger or infinite loop."""

    @configclass
    class NoDefaultPreset(PresetCfg):
        option_a: int = 1

    @configclass
    class EnvCfg:
        mode: NoDefaultPreset = NoDefaultPreset()

    with pytest.raises(ValueError, match="no 'default' field"):
        resolve_presets(EnvCfg())


def test_resolve_presets_errors_on_chained_no_default():
    """A PresetCfg whose default is another PresetCfg with no 'default'
    must raise ValueError on the inner preset."""

    @configclass
    class InnerNoDefault(PresetCfg):
        option_a: int = 1

    @configclass
    class OuterPreset(PresetCfg):
        default: InnerNoDefault = InnerNoDefault()

    @configclass
    class EnvCfg:
        mode: OuterPreset = OuterPreset()

    with pytest.raises(ValueError, match="no 'default' field"):
        resolve_presets(EnvCfg())


def test_preset_traversal_preserves_alias_paths_and_ignores_back_edges(monkeypatch):
    """Both paths to a shared config are selectable even if the config also refers to itself."""
    shared = {"mode": preset(default=1, fast=2)}
    shared["back"] = shared
    cfg = {"left": shared, "right": shared}
    assert set(collect_presets(cfg)) == {"left.mode", "right.mode"}
    monkeypatch.setattr("isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry", lambda *_: cfg)
    resolved, _, _ = hydra_mod.register_task("test", None, overrides=["presets=fast"])
    assert resolved["right"]["back"] is resolved["left"]
    assert resolved["left"]["mode"] == 2


@pytest.mark.parametrize("root", [True, False])
def test_resolve_presets_errors_on_cyclic_preset(root):
    """A loop in the selection itself has no concrete value."""
    first, second = preset(default=None), preset(default=None)
    type(first).default = second
    type(second).default = first
    with pytest.raises(ValueError, match="[Cc]ycl"):
        resolve_presets(first if root else {"mode": first})


# =============================================================================
# Tests: typed-selector validation (physics=/renderer= must hit their type)
# =============================================================================

from isaaclab.physics import PhysicsCfg as _RealPhysicsCfg  # noqa: E402
from isaaclab.renderers.renderer_cfg import RendererCfg as _RealRendererCfg  # noqa: E402


@configclass
class _NewtonPhysicsCfg(_RealPhysicsCfg):
    """Minimal real ``PhysicsCfg`` subclass so isinstance bucketing routes to PHYSICS."""

    dt: float = 0.002


@configclass
class _PhysxPhysicsCfg(_RealPhysicsCfg):
    dt: float = 0.005


@pytest.mark.parametrize("typed", [False, True])
def test_register_task_validates_physics_selector(monkeypatch, typed):
    """A typed choice must select a physics configuration, not merely a same-named scalar."""

    @configclass
    class Cfg:
        physics = preset(default=_PhysxPhysicsCfg(), newton_mjwarp=_NewtonPhysicsCfg()) if typed else None
        armature = preset(default=0.0, newton_mjwarp=0.01)

    monkeypatch.setattr("isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry", lambda *_: Cfg())
    if typed:
        cfg, _, _ = hydra_mod.register_task("test", "", overrides=["physics=newton_mjwarp"])
        assert isinstance(cfg.physics, _NewtonPhysicsCfg) and cfg.armature == 0.01
        with pytest.raises(ValueError, match="Unknown preset\\(s\\): does_not_exist") as error:
            hydra_mod.register_task("test", "", overrides=["physics=does_not_exist"])
        assert "newton_mjwarp" in str(error.value)
    else:
        with pytest.raises(ValueError, match="physics=newton_mjwarp"):
            hydra_mod.register_task("test", "", overrides=["physics=newton_mjwarp"])
        cfg, _, _ = hydra_mod.register_task("test", "", overrides=["presets=newton_mjwarp"])
        assert cfg.armature == 0.01


@pytest.mark.parametrize("declares_physx", [False, True], ids=["ovphysx_only", "declares_physx"])
@pytest.mark.parametrize("selector", ["presets", "physics"])
def test_register_task_physx_selects_ovphysx_unless_declared(monkeypatch, selector, declares_physx):
    """``physx`` selects the ``ovphysx`` field without a warning; a declared ``physx`` field keeps its own value."""
    physx_option = {"physx": _PhysxPhysicsCfg(dt=0.02)} if declares_physx else {}

    @configclass
    class Cfg:
        physics = preset(default=_NewtonPhysicsCfg(), ovphysx=_PhysxPhysicsCfg(dt=0.01), **physx_option)

    monkeypatch.setattr("isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry", lambda *_: Cfg())
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        cfg, _, _ = hydra_mod.register_task("test", "", overrides=[f"{selector}=physx"])
    assert cfg.physics.dt == (0.02 if declares_physx else 0.01)


def test_register_task_explains_unavailable_typed_selectors(monkeypatch):
    """A defaults-only task should report all selectors and explain how to use its defaults."""

    @configclass
    class Cfg:
        physics: _PhysxPhysicsCfg = _PhysxPhysicsCfg()
        renderer: _RealRendererCfg = _RealRendererCfg()

    monkeypatch.setattr("isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry", lambda *_: Cfg())
    with pytest.raises(ValueError, match="registered default configuration") as error:
        hydra_mod.register_task("test", "", overrides=["physics=ovphysx", "renderer=ovrtx"])
    assert "physics=ovphysx" in str(error.value)
    assert "renderer=ovrtx" in str(error.value)


# =============================================================================
# Tests: play-mode overrides
# =============================================================================


def test_register_task_play_mode_applies_play_mode(monkeypatch):
    """``register_task(play_mode=True)`` applies the env cfg's play-mode overrides after loading."""
    import sys

    import gymnasium as gym

    @configclass
    class PlayModeEnvCfg:
        played: bool = False

        def play_mode(self):
            self.played = True

    gym.register(
        id="Isaac-Hydra-PlayMode-Test",
        entry_point="dummy:Env",
        kwargs={"env_cfg_entry_point": PlayModeEnvCfg},
    )
    monkeypatch.setattr(sys, "argv", ["test"])
    try:
        env_cfg, _, _ = hydra_mod.register_task("Isaac-Hydra-PlayMode-Test", None, play_mode=True)
        assert env_cfg.played
        env_cfg, _, _ = hydra_mod.register_task("Isaac-Hydra-PlayMode-Test", None)
        assert not env_cfg.played
    finally:
        del gym.registry["Isaac-Hydra-PlayMode-Test"]
