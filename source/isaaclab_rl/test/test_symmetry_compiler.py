# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetry compilation over synthetic observation and action layouts."""

import math
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

import isaaclab_rl.rsl_rl.symmetry as symmetry
from isaaclab_rl.rsl_rl import (
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
    compile_symmetry,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _stub_screw_axes(monkeypatch):
    """Stub assets carry their joints' screw axes in place of USD joint frames."""
    monkeypatch.setattr(symmetry, "_screw_axes", lambda asset: asset.screw_axes)


def _env(groups: dict, scene: dict | None = None, actions: dict | None = None):
    """Layout of ``{group: {term: (shape, params, history)}}`` and ``{action term: (width, action names)}``."""
    scene = scene or {}
    actions = actions or {"move": (1, None)}
    group_cfgs, layouts = {}, {}
    for group, terms in groups.items():
        group_cfgs[group], layouts[group], offset = SimpleNamespace(), {}, 0
        for name, (shape, params, history) in terms.items():
            vars(group_cfgs[group])[name] = SimpleNamespace(params=params)
            size = max(history, 1) * math.prod(shape)
            layouts[group][name] = torch.arange(offset, offset + size).view(max(history, 1), *shape)
            offset += size
    action_terms = {
        name: SimpleNamespace(action_names=names, action_dim=width) for name, (width, names) in actions.items()
    }
    env = SimpleNamespace(
        device="cpu",
        scene=scene,
        observation_manager=SimpleNamespace(
            active_terms={group: list(terms) for group, terms in groups.items()},
            group_obs_term_layout=layouts,
            group_obs_concatenate=dict.fromkeys(groups, True),
            cfg=SimpleNamespace(**group_cfgs),
        ),
        action_manager=SimpleNamespace(active_terms=list(action_terms), get_term=action_terms.__getitem__),
    )
    env.unwrapped = env
    return env


@pytest.mark.parametrize("channel_first", [False, True])
def test_paired_cameras_swap_flipped_images(channel_first: bool):
    """Each camera group takes the other's image, flipped along its width whichever axis holds it."""
    shape = (1, 2, 3) if channel_first else (2, 3, 1)
    term = {"image": (shape, {"channel_first": channel_first}, 0)}
    env = _env({"left_cam": term, "right_cam": term})
    cfg = RslRlSymmetryCfg(
        reflections={"y": {"left_(.*)": r"right_\1", "right_(.*)": r"left_\1"}},
        observations={"image": ("image",)},
        actions={"move": ("x",)},
    )
    obs = TensorDict({"left_cam": torch.randn(4, *shape), "right_cam": torch.randn(4, *shape)}, batch_size=[4])
    actions = torch.randn(4, 1)

    augmented, augmented_actions = compile_symmetry(cfg, env, "cpu")(obs=obs, actions=actions)

    width_axis = -1 if channel_first else -2
    assert torch.equal(augmented["left_cam"][4:], obs["right_cam"].flip(width_axis))
    assert torch.equal(augmented["right_cam"][4:], obs["left_cam"].flip(width_axis))
    assert torch.equal(augmented_actions, torch.cat((actions, actions)))


def _lidar(yaws_deg: list[float]):
    """Ray caster whose rays all start at the sensor, as LiDAR patterns do, at the given yaws."""
    yaws = torch.tensor(yaws_deg).deg2rad()
    directions = torch.stack((yaws.cos(), yaws.sin(), torch.zeros_like(yaws)), dim=-1)
    pattern_cfg = SimpleNamespace(func=lambda cfg, device: (torch.zeros_like(directions), directions))
    return SimpleNamespace(cfg=SimpleNamespace(pattern_cfg=pattern_cfg))


def test_rays_match_by_start_point_and_direction():
    """Rays from one start point are swapped by their reflected directions."""
    yaws = [-90.0, -30.0, 0.0, 30.0, 90.0]
    sensor_cfg = SimpleNamespace(name="lidar")
    env = _env({"policy": {"scan": ((5,), {"sensor_cfg": sensor_cfg}, 0)}}, scene={"lidar": _lidar(yaws)})
    cfg = RslRlSymmetryCfg(reflections={"y": {}}, observations={"scan": ("rays",)}, actions={"move": ("x",)})
    obs = TensorDict({"policy": torch.arange(5.0).unsqueeze(0)}, batch_size=[1])

    augmented, _ = compile_symmetry(cfg, env, "cpu")(obs=obs)

    assert torch.equal(augmented["policy"][1], torch.arange(5.0).flip(0))


def test_rejects_a_configuration_with_nothing_to_mirror():
    """Without reflections or an augmentation function, the mirror loss would average over no mirrored samples."""
    with pytest.raises(ValueError, match="needs reflections or a data_augmentation_func"):
        RslRlSymmetryCfg(observations={"vel": ("x", "y", "z")}, actions={"move": ("x",)}).validate()


def test_keeps_positional_arguments():
    """The fields added for reflections follow the ones existing configurations pass positionally."""
    cfg = RslRlSymmetryCfg(True, False, print, 0.25)

    assert cfg.data_augmentation_func is print and cfg.mirror_loss_coeff == 0.25


def test_renamed_group_gathers_from_its_source_layout():
    """A group takes its mirror image's terms from where they lie in that group, whatever its term order."""
    env = _env({"left": {"x": ((1,), {}, 0), "y": ((1,), {}, 0)}, "right": {"y": ((1,), {}, 0), "x": ((1,), {}, 0)}})
    cfg = RslRlSymmetryCfg(
        reflections={"y": {"left": "right", "right": "left"}},
        observations={"x": ("x",), "y": ("y",)},
        actions={"move": ("x",)},
    )
    obs = TensorDict({"left": torch.tensor([[1.0, 2.0]]), "right": torch.tensor([[20.0, 10.0]])}, batch_size=[1])

    augmented, _ = compile_symmetry(cfg, env, "cpu")(obs=obs)

    assert torch.equal(augmented["left"][1], torch.tensor([10.0, -20.0]))
    assert torch.equal(augmented["right"][1], torch.tensor([-2.0, 1.0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA learner device")
def test_maps_live_on_the_learner_device():
    """A CPU environment's augmentation reflects data on the learner's CUDA device."""
    env = _env({"policy": VEL})
    cfg = RslRlSymmetryCfg(reflections={"y": {}}, observations={"vel": ("x", "y", "z")}, actions={"move": ("y",)})
    obs, actions = TensorDict({"policy": torch.ones(1, 3)}, batch_size=[1]).cuda(), torch.ones(1, 1, device="cuda")

    augmented, augmented_actions = compile_symmetry(cfg, env, "cuda")(obs=obs, actions=actions)

    assert torch.equal(augmented["policy"][1].cpu(), torch.tensor([1.0, -1.0, 1.0]))
    assert torch.equal(augmented_actions[1].cpu(), torch.tensor([-1.0]))


def _robot(screw_axes: dict[str, tuple[float, ...]], default_joint_pos: tuple[float, ...] | None = None):
    """Articulation whose joints have the given screw axes and default positions."""
    default_joint_pos = torch.tensor([default_joint_pos or [0.0] * len(screw_axes)])
    return SimpleNamespace(
        joint_names=list(screw_axes),
        screw_axes=torch.tensor(list(screw_axes.values()), dtype=torch.float),
        data=SimpleNamespace(default_joint_pos=SimpleNamespace(torch=default_joint_pos)),
    )


VEL = {"vel": ((3,), {}, 0)}
KNEES = {"robot": _robot({"left_knee": (0, 0, 0, 0, 1, 0), "right_knee": (0, 0, 0, 0, 1, 0)})}
BENT_KNEES = {"robot": _robot({"left_knee": (0, 0, 0, 0, 1, 0), "right_knee": (0, 0, 0, 0, 1, 0)}, (0.3, 0.1))}
# knees rolling about parallel x axes, at y = 0.1 and y = -0.2: their axes are not mirror images
SKEWED_KNEES = {"robot": _robot({"left_knee": (0, 0, -0.1, 1, 0, 0), "right_knee": (0, 0, 0.2, 1, 0, 0)})}
JOINTS = {"knees": ((2,), {"asset_cfg": SimpleNamespace(name="robot", joint_ids=slice(None))}, 0)}
SCAN = {"scan": ((3,), {"sensor_cfg": SimpleNamespace(name="lidar")}, 0)}
SKEWED_LIDAR = {"lidar": _lidar([0.0, 30.0, 60.0])}


@pytest.mark.parametrize(
    "groups, scene, changes, message",
    [
        ({"policy": VEL}, {}, {"observations": {"vel": ("x", "yaw", "z")}}, "unknown component 'yaw'"),
        ({"policy": VEL}, {}, {"observations": {"vel": ("x", "y")}}, "describes 2 values"),
        ({"policy": VEL}, {}, {"observations": {}}, "'policy/vel' has no pattern"),
        ({"policy": VEL}, {}, {"actions": {}}, "'move' has no pattern"),
        ({"policy": VEL}, {}, {"actions": {"move": ("joints",)}}, "names no joints"),
        ({"policy": VEL}, {}, {"reflections": {"y": {"policy": "critic"}}}, "groups \\['policy'\\]"),
        ({"policy": JOINTS}, SKEWED_KNEES, {}, "joints \\['left_knee', 'right_knee'\\] do not move about"),
        ({"policy": JOINTS}, BENT_KNEES, {}, "default positions of joints \\['left_knee', 'right_knee'\\]"),
        ({"policy": JOINTS}, KNEES, {"reflections": {"y": {"left_(.*)": r"rear_\1"}}}, "mirror images of"),
        ({"policy": JOINTS}, KNEES, {"reflections": {"y": {"left_(.*)": r"right_\1"}}}, "or not mutual"),
        ({"a": VEL, "b": {"w": ((3,), {}, 0)}}, {}, {"reflections": {"y": {"a": "b", "b": "a"}}}, "same terms"),
        ({"cam": {"vel": ((6,), {}, 0)}}, {}, {"observations": {"vel": ("image",)}}, "images of three dimensions"),
        ({"policy": SCAN}, SKEWED_LIDAR, {"observations": {"scan": ("rays",)}}, "not symmetric about the y plane"),
    ],
)  # fmt: skip
def test_rejects_patterns_that_do_not_describe_the_terms(groups, scene, changes, message):
    """Mistakes in the configuration fail at compilation, naming the term, joint, or sensor."""
    cfg = RslRlSymmetryCfg(
        reflections={"y": {"left_(.*)": r"right_\1", "right_(.*)": r"left_\1"}},
        observations={"vel": ("x", "y", "z"), "knees": ("joints",)},
        actions={"move": ("x",)},
    ).replace(**changes)

    with pytest.raises(ValueError, match=message):
        compile_symmetry(cfg, _env(groups, scene), "cpu")


@pytest.mark.parametrize("inference", [False, True])
def test_rsl_rl_runner_compiles_the_agents_reflections(inference: bool):
    """Training hands RSL-RL the compiled augmentation; a runner that only loads a policy has no symmetry."""
    pytest.importorskip("rsl_rl")
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner

    obs = TensorDict({"obs": torch.ones(1, 2)}, batch_size=[1])
    env = _env({"obs": {"vel": ((2,), {}, 0)}})
    vars(env).update(get_observations=lambda: obs, num_envs=1, num_actions=1, cfg={})
    symmetry = RslRlSymmetryCfg(reflections={"y": {}}, observations={"vel": ("x", "y")}, actions={"move": ("y",)})
    agent_cfg = SimpleNamespace(
        class_name="rsl_rl.runners:OnPolicyRunner",
        device="cpu",
        num_steps_per_env=2,
        save_interval=10,
        obs_groups={"actor": ["obs"], "critic": ["obs"]},
        algorithm=RslRlPpoAlgorithmCfg(
            num_learning_epochs=1,
            num_mini_batches=1,
            learning_rate=1.0e-3,
            schedule="fixed",
            gamma=0.99,
            lam=0.95,
            entropy_coef=0.0,
            desired_kl=0.01,
            max_grad_norm=1.0,
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            symmetry_cfg=symmetry,
        ),
        actor={
            "class_name": "MLPModel",
            "hidden_dims": [4],
            "distribution_cfg": {"class_name": "GaussianDistribution"},
        },
        critic={"class_name": "MLPModel", "hidden_dims": [4]},
    )

    runner = create_rsl_rl_runner(env, agent_cfg, inference=inference)

    if inference:
        assert runner.alg.symmetry is None
    else:
        augmented, actions = runner.alg.symmetry.data_augmentation_func(obs=obs, actions=torch.ones(1, 1))
        assert torch.equal(augmented["obs"], torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        assert torch.equal(actions, torch.tensor([[1.0], [-1.0]]))


def _mirror_distillation_runner(inference: bool = False, student: str = "MLPModel", **symmetry):
    """Mirror distillation runner whose symmetry configuration augments data, with ``symmetry`` changes to it."""
    pytest.importorskip("rsl_rl")
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner

    from isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg import MirrorDistillationAlgorithmCfg

    obs = TensorDict({"obs": torch.ones(1, 2)}, batch_size=[1])
    env = _env({"obs": {"vel": ((2,), {}, 0)}})
    vars(env).update(get_observations=lambda: obs, num_envs=1, num_actions=1, cfg={})
    symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=True, reflections={"y": {}}, observations={"vel": ("x", "y")}, actions={"move": ("y",)}
    ).replace(**symmetry)
    agent_cfg = SimpleNamespace(
        class_name="rsl_rl.runners:DistillationRunner",
        device="cpu",
        num_steps_per_env=2,
        obs_groups={"student": ["obs"], "teacher": ["obs"]},
        algorithm=MirrorDistillationAlgorithmCfg(
            num_learning_epochs=1, learning_rate=1.0e-3, gradient_length=2, symmetry_cfg=symmetry_cfg
        ),
        student={"class_name": student, "hidden_dims": [4]},
        teacher={"class_name": "MLPModel", "hidden_dims": [4]},
    )
    return create_rsl_rl_runner(env, agent_cfg, inference=inference)


@pytest.mark.parametrize("inference", [False, True])
def test_rsl_rl_runner_compiles_the_reflections_of_a_mirror_distillation(inference: bool):
    """Training hands the mirror distillation the compiled augmentation; a runner that only loads a policy has none."""
    mirror = _mirror_distillation_runner(inference).alg.mirror

    if inference:
        assert mirror is None
    else:
        obs = TensorDict({"obs": torch.ones(1, 2)}, batch_size=[1])
        augmented, actions = mirror(obs=obs, actions=torch.ones(1, 1))
        assert torch.equal(augmented["obs"], torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        assert torch.equal(actions, torch.tensor([[1.0], [-1.0]]))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"use_mirror_loss": True}, "without the mirror loss"),
        ({"use_data_augmentation": False}, "without the mirror loss"),
        ({"student": "RNNModel"}, "feed-forward"),
    ],
)
def test_mirror_distillation_rejects_symmetry_it_does_not_apply(changes: dict, message: str):
    """Training fails instead of ignoring symmetry: the mirror distillation only augments the data of feed-forward
    models, without the mirror loss."""
    with pytest.raises(ValueError, match=message):
        _mirror_distillation_runner(**changes)


def test_mirror_distillation_passes_the_environment_to_a_custom_callback():
    """A custom augmentation receives the environment, as RSL-RL's PPO and SAC pass it."""
    runner = _mirror_distillation_runner(data_augmentation_func=lambda env, obs=None, actions=None: (env, actions))

    env, _ = runner.alg.mirror(obs=None)

    assert env is runner.env
