# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit and kit-less environment tests for tactile nut threading."""

import math
import subprocess
import sys
from contextlib import contextmanager

import gymnasium as gym
import pytest
import torch
import warp as wp
from isaaclab_newton.sensors import compute_patch_features
from omegaconf import OmegaConf

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.contrib.nut_threading.geometry import (
    DEFAULT_NUT_SIZES,
    build_threaded_bolt_mesh,
    build_threaded_nut_mesh,
    get_metric_spec,
    validate_nut_sizes,
)
from isaaclab_tasks.contrib.nut_threading.nut_threading_env import NutThreadingEnv
from isaaclab_tasks.contrib.nut_threading.nut_threading_env_cfg import NutThreadingEnvCfg
from isaaclab_tasks.contrib.nut_threading.thread_state import advance_screw_turns, nut_engaged_on_bolt
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_tasks.utils.hydra import collect_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASK_ID = "IsaacContrib-Nut-Threading-Sharpa"
_PINCH_JOINTS = [7, 9, 11, 12, 14, 15]


@contextmanager
def _managed_env(cfg: NutThreadingEnvCfg):
    env = NutThreadingEnv(cfg)
    try:
        yield env
    finally:
        env.close()


def _make_cfg(
    *, overrides: list[str] | None = None, num_envs: int = 4, nut_sizes=None, **updates
) -> NutThreadingEnvCfg:
    if overrides is not None:
        cfg, _ = resolve_task_config(TASK_ID, "rsl_rl_cfg_entry_point", overrides=overrides)
    else:
        cfg = NutThreadingEnvCfg()
    cfg.scene.num_envs = num_envs
    if nut_sizes is not None:
        cfg.nut_sizes = nut_sizes
    for k, v in updates.items():
        setattr(cfg, k, v)
    cfg.sync_derived_fields()
    return cfg


def test_nut_threading_registration_and_presets():
    spec = gym.spec(TASK_ID)
    assert spec.entry_point.endswith(".nut_threading_env:NutThreadingEnv")
    assert spec.kwargs["env_cfg_entry_point"].endswith(".nut_threading_env_cfg:NutThreadingEnvPresetsCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(".rsl_rl_ppo_cfg:NutThreadingPPORunnerPresetsCfg")
    assert spec.kwargs["default_agent"] == "rsl_rl"

    env_options = set(collect_presets(load_cfg_from_registry(TASK_ID, "env_cfg_entry_point"))[""])
    agent_options = collect_presets(load_cfg_from_registry(TASK_ID, "rsl_rl_cfg_entry_point"))[""]
    agent_variants = set(agent_options) - {"default"}
    assert agent_variants == {"no_tactile", "privileged"}
    assert all(agent_options[name] != agent_options["default"] for name in agent_variants)
    assert env_options == {"default", "tactile", "no_tactile", "privileged"}

    cases = [
        ([], True, False, True, "NutThreadingTactilePPORunnerCfg"),
        (["presets=tactile,hydroelastic"], True, False, True, "NutThreadingTactilePPORunnerCfg"),
        (["presets=no_tactile"], False, False, True, "NutThreadingNoTactilePPORunnerCfg"),
        (["presets=privileged"], False, True, True, "NutThreadingPrivilegedPPORunnerCfg"),
        (["presets=point"], True, False, False, "NutThreadingTactilePPORunnerCfg"),
        (["presets=no_tactile,point"], False, False, False, "NutThreadingNoTactilePPORunnerCfg"),
        (["presets=privileged,point"], False, True, False, "NutThreadingPrivilegedPPORunnerCfg"),
    ]
    for overrides, exp_tactile, exp_priv, exp_hydro, exp_runner in cases:
        env_cfg, agent_cfg = resolve_task_config(TASK_ID, "rsl_rl_cfg_entry_point", overrides=overrides)
        assert isinstance(env_cfg, NutThreadingEnvCfg)
        assert env_cfg.tactile.enable is exp_tactile
        assert env_cfg.enable_privileged_policy_obs is exp_priv
        assert env_cfg.contact.hydroelastic is exp_hydro
        assert type(agent_cfg).__name__ == exp_runner
        assert env_cfg.nut_sizes == DEFAULT_NUT_SIZES

        nut_cfgs = [v for k, v in env_cfg.scene.__dict__.items() if k.startswith("nut_")]
        assert len(nut_cfgs) == len(DEFAULT_NUT_SIZES)
        assert all(n.spawn.mesh_collision_props.hydroelastic_enabled is exp_hydro for n in nut_cfgs)
        exp_priv_dim = env_cfg.obs_stack * (96 + len(DEFAULT_NUT_SIZES))
        if exp_priv:
            assert env_cfg.state_space == 0
            assert env_cfg.observation_space == env_cfg.obs_stack * (88 + 14) + exp_priv_dim
        else:
            assert env_cfg.state_space == exp_priv_dim

    # Config loading must stay pure-data (no pxr/Kit/scipy imports before simulation launch).
    probe = (
        "import sys; "
        "import isaaclab_tasks; "
        "from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry; "
        f"load_cfg_from_registry({TASK_ID!r}, 'env_cfg_entry_point'); "
        f"load_cfg_from_registry({TASK_ID!r}, 'rsl_rl_cfg_entry_point'); "
        "bad = [m for m in ('pxr', 'omni', 'carb', 'isaacsim', 'scipy') if m in sys.modules]; "
        "assert not bad, f'Forbidden modules imported during config load: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("size_name", DEFAULT_NUT_SIZES)
def test_procedural_threaded_meshes_watertight(size_name):
    nut = build_threaded_nut_mesh(size_name)
    assert nut.is_watertight and nut.volume > 0.0
    if size_name in ("M6", "M8", "M10"):
        bolt = build_threaded_bolt_mesh(size_name)
        assert bolt.is_watertight and bolt.volume > 0.0


def test_screw_turn_kinematics():
    assert validate_nut_sizes(["m6", "M10"]) == ("M6", "M10")
    spec = get_metric_spec("M10")
    major, pitch, bolt_h, flange_h, nut_h = (
        torch.tensor([v])
        for v in (spec.major_diameter_m, spec.pitch_m, spec.bolt_height_m, spec.flange_height_m, spec.nut_height_m)
    )
    bolt_pos = torch.zeros((1, 3))
    z_entry = spec.bolt_tip_z_offset_m + 0.5 * spec.nut_height_m
    nut_pos = torch.tensor([[0.0, 0.0, z_entry - 0.001]])
    ident = torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    engaged, depth, radial = nut_engaged_on_bolt(
        nut_pos, ident, bolt_pos, major, bolt_h, flange_h, nut_h, 0.004, math.radians(28.0)
    )
    assert bool(engaged.item()) and float(radial.item()) == 0.0
    assert pytest.approx(float(depth.item()), abs=1e-6) == 0.001

    baseline, turns, turns_best, yaw_turns = (
        torch.tensor([-1.0]),
        torch.zeros((1,)),
        torch.zeros((1,)),
        torch.zeros((1,)),
    )
    prev_engaged = torch.zeros((1,), dtype=torch.bool)
    baseline, turns, turns_best, gain, prev_q, yaw_turns = advance_screw_turns(
        engaged, prev_engaged, depth, pitch, baseline, turns, turns_best, ident, ident, yaw_turns
    )
    prev_engaged = engaged
    assert float(turns.item()) == 0.0 and float(gain.item()) == 0.0

    # Spinning while disengaged and re-entering deeper must earn zero tightening credit.
    half_angle = -0.25 * math.pi
    q_quarter = torch.tensor([[0.0, 0.0, math.sin(half_angle), math.cos(half_angle)]])
    disengaged = torch.zeros((1,), dtype=torch.bool)
    baseline, turns, turns_best, gain, prev_q, yaw_turns = advance_screw_turns(
        disengaged, prev_engaged, depth, pitch, baseline, turns, turns_best, q_quarter, prev_q, yaw_turns
    )
    prev_engaged = disengaged
    assert float(turns.item()) == 0.0 and float(gain.item()) == 0.0
    baseline, turns, turns_best, gain, prev_q, yaw_turns = advance_screw_turns(
        engaged,
        prev_engaged,
        depth + 0.25 * spec.pitch_m,
        pitch,
        baseline,
        turns,
        turns_best,
        q_quarter,
        prev_q,
        yaw_turns,
    )
    prev_engaged = engaged
    assert float(turns.item()) == 0.0 and float(gain.item()) == 0.0

    # Continuous engaged 1/4-turn CW (-Z) with 1/4-pitch descent earns 0.25 turns even when
    # the caller mutates nut_quat_xyzw in place across steps.
    cur_q = q_quarter.clone()
    assert prev_q.data_ptr() != q_quarter.data_ptr()
    half_angle_2 = -0.5 * math.pi
    cur_q[0] = torch.tensor([0.0, 0.0, math.sin(half_angle_2), math.cos(half_angle_2)])
    baseline, turns, turns_best, gain, prev_q, yaw_turns = advance_screw_turns(
        engaged, prev_engaged, depth + 0.5 * spec.pitch_m, pitch, baseline, turns, turns_best, cur_q, prev_q, yaw_turns
    )
    assert prev_q.data_ptr() != cur_q.data_ptr()
    assert pytest.approx(float(turns.item()), abs=1e-4) == 0.25
    assert pytest.approx(float(gain.item()), abs=1e-4) == 0.25

    # Mutate cur_q in place again for another 1/4-turn CW (-Z) and 1/4-pitch descent -> +0.25 more turns.
    half_angle_3 = -0.75 * math.pi
    cur_q[0] = torch.tensor([0.0, 0.0, math.sin(half_angle_3), math.cos(half_angle_3)])
    baseline, turns, turns_best, gain, prev_q, yaw_turns = advance_screw_turns(
        engaged, prev_engaged, depth + 0.75 * spec.pitch_m, pitch, baseline, turns, turns_best, cur_q, prev_q, yaw_turns
    )
    assert pytest.approx(float(turns.item()), abs=1e-4) == 0.50
    assert pytest.approx(float(gain.item()), abs=1e-4) == 0.25


def test_patch_features_zero_and_contact():
    pts = torch.zeros((16, 3))
    pts[:, 0] = torch.linspace(-0.005, 0.005, 16)
    feats_zero = compute_patch_features(
        torch.zeros((2, 4, 4)), pts, cell_area_m2=1e-6, full_scale_m=0.0015, pad_stiffness_pa_m=8.59e8
    )
    assert feats_zero.shape == (2, 7) and torch.all(feats_zero == 0.0)

    active = torch.zeros((2, 4, 4))
    active[0, 1:3, 1:3] = 0.5
    feats = compute_patch_features(active, pts, cell_area_m2=1e-6, full_scale_m=0.0015, pad_stiffness_pa_m=8.59e8)
    assert torch.isfinite(feats).all() and float(feats[0, 0]) > 0.0
    assert float(feats[0, 4]) == pytest.approx(0.25) and float(feats[0, 5]) == pytest.approx(0.5)
    assert torch.all(feats[1] == 0.0)


def test_hydra_omegaconf_serializable_and_cfg_propagation():
    for overrides in ([], ["presets=no_tactile"], ["presets=privileged"], ["presets=point"]):
        env_cfg, agent_cfg = resolve_task_config(TASK_ID, "rsl_rl_cfg_entry_point", overrides=overrides)
        assert OmegaConf.create(env_cfg.to_dict()) is not None
        assert OmegaConf.create(agent_cfg.to_dict()) is not None

    # Propagate contact.nut_kh overrides to retained fasteners while preserving unrelated per-entry edits.
    cfg = NutThreadingEnvCfg()
    cfg.scene.nut_m8.spawn.mass_props.mass = 0.042
    cfg.contact.nut_kh = 1.0e7
    cfg.sync_derived_fields()
    assert cfg.scene.nut_m8.spawn.mass_props.mass == pytest.approx(0.042)
    for attr, entry in cfg.scene.__dict__.items():
        if attr.startswith(("nut_", "bolt_")):
            assert entry.spawn.mesh_collision_props.hydroelastic_stiffness == pytest.approx(1.0e7)

    # play_mode must evaluate the finished curriculum from the first reset.
    play_cfg = NutThreadingEnvCfg()
    play_cfg.play_mode()
    assert play_cfg.scene.num_envs == 50
    assert play_cfg.curriculum.tilt_ramp_env_steps == (0.0, 0.0)
    assert play_cfg.curriculum.non_hex_ramp_env_steps == (0.0, 0.0)
    assert play_cfg.curriculum.screw_torque_ramp_env_steps == (0.0, 0.0)

    for bad_pool in (7, 8, 4.0, True):
        bad = NutThreadingEnvCfg()
        bad.tactile.pool_size = bad_pool
        with pytest.raises(ValueError, match="tactile.pool_size"):
            bad.sync_derived_fields()


def test_tactile_env_reset_step_and_obs():
    cfg = _make_cfg(nut_sizes=("M6", "M10W"))
    cfg.curriculum.tilt_max_deg = 0.0
    cfg.curriculum.non_hex_ramp_env_steps = (0.0, 1.0)
    cfg.curriculum.screw_torque_ramp_env_steps = (0.0, 1.0)
    with _managed_env(cfg) as env:
        # Transient TactileSensorCfgs must be cleaned off cfg.scene after scene creation.
        assert not hasattr(env.cfg.scene, "tactile_thumb") and not hasattr(env.cfg.scene, "tactile_index")
        assert OmegaConf.create(env.cfg.to_dict()) is not None

        obs, _ = env.reset()
        assert set(obs.keys()) == {"policy", "tactile", "critic"}
        stack = cfg.obs_stack
        assert obs["policy"].shape == (4, stack * 136)
        assert obs["tactile"].shape == (4, 2 * stack, 60, 60)
        assert obs["critic"].shape == (4, stack * (96 + len(cfg.nut_sizes)))
        assert all(torch.isfinite(v).all() for v in obs.values())

        # Coarse vision nut position in assembled policy obs (indices 102:105 of latest frame) stays within 10 mm.
        seen_nut_obs = obs["policy"][:, -136 + 102 : -136 + 105]
        seen_err = torch.linalg.vector_norm(seen_nut_obs - env.active_nut_pos, dim=-1)
        assert float(seen_err.max().item()) <= cfg.vision_noise.coarse_max_error_m + 1.0e-5

        # Zero-action hold keeps nuts engaged; after torque ramp, active nuts receive non-zero frictionloss
        # while inactive nut spin DOFs stay zeroed.
        zero_action = torch.zeros((4, env.cfg.action_space), device=env.device)
        for _ in range(5):
            obs, rew, term, trunc, extras = env.step(zero_action)
            assert (
                torch.isfinite(obs["policy"]).all()
                and torch.isfinite(obs["tactile"]).all()
                and torch.isfinite(rew).all()
            )
            assert term.shape == (4,) and trunc.shape == (4,)
        assert float(extras["log"]["engaged_frac"]) >= 0.75

        env.reset()
        env.step(zero_action)
        dr = env.randomization
        assert dr.dof_frictionloss is not None and dr.nut_spin_dofs is not None
        fl = dr.dof_frictionloss[:4, dr.nut_spin_dofs]
        assert float(fl.max().item()) > 0.001
        inactive_mask = torch.arange(env._num_nuts, device=env.device).unsqueeze(0) != env.active_nut_idx.unsqueeze(-1)
        assert torch.all(fl[inactive_mask] == 0.0)

        # Noise-blind reset must leak zero nut size/style info across guaranteed contrasting variants (M6 vs M10W).
        saved_noise = (
            env.cfg.vision_noise.bolt_pos_noise_m,
            env.cfg.vision_noise.coarse_bias_m,
            env.cfg.vision_noise.coarse_max_error_m,
            env.cfg.reset.bolt_xy_jitter_m,
            env.cfg.reset.pinch_clearance_range_m,
            env.cfg.curriculum.non_hex_fraction,
        )
        env.cfg.vision_noise.bolt_pos_noise_m = 0.0
        env.cfg.vision_noise.coarse_bias_m = 0.0
        env.cfg.vision_noise.coarse_max_error_m = 0.0
        env.cfg.reset.bolt_xy_jitter_m = 0.0
        env.cfg.reset.pinch_clearance_range_m = (0.0015, 0.0015)
        env.cfg.curriculum.non_hex_fraction = 0.0
        env._reset_idx(torch.tensor([0, 1], device=env.device))
        env.cfg.curriculum.non_hex_fraction = 1.0
        env._reset_idx(torch.tensor([2, 3], device=env.device))
        assert env.active_nut_idx[:2].tolist() == [0, 0] and env.active_nut_idx[2:].tolist() == [1, 1]
        q_init = env.robot.data.joint_pos.torch.clone()
        q_spread = float((q_init.max(dim=0).values - q_init.min(dim=0).values).max().item())
        assert q_spread < 1.0e-5, f"Blind reset leaked nut size/style info (joint spread={q_spread:.6f})."
        (
            env.cfg.vision_noise.bolt_pos_noise_m,
            env.cfg.vision_noise.coarse_bias_m,
            env.cfg.vision_noise.coarse_max_error_m,
            env.cfg.reset.bolt_xy_jitter_m,
            env.cfg.reset.pinch_clearance_range_m,
            env.cfg.curriculum.non_hex_fraction,
        ) = saved_noise

        # Flat downward palm facing +X (palm +X -> world -Z, palm +Z -> world +X).
        x, y, z, w = [float(v) for v in env.palm_rot[0]]
        assert 2.0 * (x * z - y * w) < -0.95 and 2.0 * (x * z + y * w) > 0.95
        assert cfg.scene.robot.spawn.articulation_props.self_collision_enabled is True

        # Gentle pinch closure produces non-zero hydroelastic deformation.
        pinch_action = torch.zeros((4, env.cfg.action_space), device=env.device)
        pinch_action[:, _PINCH_JOINTS] = 0.65
        peak_tactile = 0.0
        for _ in range(20):
            obs, rew, _, _, _ = env.step(pinch_action)
            assert torch.isfinite(obs["tactile"]).all() and torch.isfinite(rew).all()
            peak_tactile = max(peak_tactile, float(obs["tactile"][:, -2:].max().item()))
        assert peak_tactile > 0.0, "Expected non-zero hydroelastic tactile deformation during pinch."

        # Self-collision check: remove nut and step physics directly (no auto-reset) under full pinch closure.
        act_idx = int(env.active_nut_idx[0].item())
        far_pose = torch.tensor([[0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0]], device=env.device)
        far_pose[:, :3] += env.scene.env_origins[0:1]
        env.nuts[act_idx].write_root_pose_to_sim_index(root_pose=far_pose, env_ids=torch.tensor([0], device=env.device))
        hard_pinch = torch.zeros((4, env.cfg.action_space), device=env.device)
        hard_pinch[:, _PINCH_JOINTS] = 1.0
        th_dp, ix_dp = env.robot.body_names.index("right_thumb_DP"), env.robot.body_names.index("right_index_DP")
        min_dp = float("inf")
        for _ in range(30):
            env._pre_physics_step(hard_pinch)
            for _ in range(env.cfg.decimation):
                env._apply_action()
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(dt=env.physics_dt)
            dp = float(
                torch.linalg.vector_norm(
                    env.robot.data.body_pos_w.torch[0, ix_dp] - env.robot.data.body_pos_w.torch[0, th_dp]
                ).item()
            )
            min_dp = min(min_dp, dp)
        assert float(env.nuts[act_idx].data.root_pos_w.torch[0, 1].item()) < -0.5
        assert min_dp > 0.015, f"Thumb and index distal phalanges clipped through each other ({min_dp * 1e3:.1f} mm)."


def test_no_tactile_point_and_privileged_envs():
    # No-tactile asymmetric actor (proprio + noisy pose MLP, privileged critic).
    vcfg = _make_cfg(overrides=["presets=no_tactile"], nut_sizes=("M8", "M8S"))
    with _managed_env(vcfg) as venv:
        obs, _ = venv.reset()
        assert set(obs.keys()) == {"policy", "critic"}
        assert obs["policy"].shape == (4, vcfg.obs_stack * 122) and obs["critic"].shape == (4, vcfg.obs_stack * 98)
        obs, rew, _, _, _ = venv.step(torch.zeros((4, vcfg.action_space), device=venv.device))
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()

    # Point-contact tactile actor (Warp raycast tactile maps without hydroelastic contact).
    pcfg = _make_cfg(overrides=["presets=point"], nut_sizes=("M8", "M10W"))
    with _managed_env(pcfg) as penv:
        obs, _ = penv.reset()
        assert set(obs.keys()) == {"policy", "tactile", "critic"}
        assert obs["tactile"].shape == (4, 2 * pcfg.obs_stack, 60, 60)
        pinch = torch.zeros((4, pcfg.action_space), device=penv.device)
        pinch[:, _PINCH_JOINTS] = 0.65
        peak = 0.0
        for _ in range(20):
            obs, rew, _, _, _ = penv.step(pinch)
            assert torch.isfinite(obs["tactile"]).all() and torch.isfinite(rew).all()
            peak = max(peak, float(obs["tactile"][:, -2:].max().item()))
        assert peak > 0.0, "Expected non-zero raycast tactile map under point-contact physics."

    # Privileged state oracle actor (point-contact ablation).
    scfg = _make_cfg(overrides=["presets=privileged,point"], nut_sizes=("M10",))
    with _managed_env(scfg) as senv:
        obs, _ = senv.reset()
        assert set(obs.keys()) == {"policy"} and obs["policy"].shape == (4, scfg.obs_stack * 199)
        obs, rew, _, _, _ = senv.step(torch.zeros((4, scfg.action_space), device=senv.device))
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()


def test_direct_dr_and_contact_budgets():
    cfg = _make_cfg()
    with _managed_env(cfg) as env:
        dr = env.randomization
        assert env._num_nuts == len(DEFAULT_NUT_SIZES) and dr.direct_geom_friction
        coll_cfg = env.cfg.sim.physics.collision_cfg
        assert coll_cfg.rigid_contact_max is not None and coll_cfg.max_triangle_pairs is not None

        obs, _ = env.reset()
        assert obs["critic"].shape == (4, cfg.obs_stack * (96 + len(DEFAULT_NUT_SIZES)))
        gf, ea = dr.mjw_geom_friction, torch.arange(4, device=env.device).unsqueeze(-1)
        # Pads and nuts carry mu_grip (keeping condim=6 nut-bolt contact friction >= 0.6 for solver stability);
        # bolts carry mu_bolt.
        for geoms, target, width in (
            (dr.pad_geoms, dr.grip_friction, 2),
            (dr.nut_geoms, dr.grip_friction, env._num_nuts),
            (dr.bolt_geoms, dr.bolt_friction, env._num_nuts),
        ):
            assert torch.allclose(gf[ea, geoms, 0], target.unsqueeze(-1).expand(-1, width), atol=1e-6)

        pad_set = set(dr.pad_shapes.cpu().numpy().ravel().tolist())
        nut_set = set(dr.nut_shapes.cpu().numpy().ravel().tolist())
        env._reset_idx(torch.tensor([0, 2], device=env.device))
        pinch = torch.zeros((4, cfg.action_space), device=env.device)
        pinch[:, _PINCH_JOINTS] = 0.6
        max_pcs = 0.0
        for _ in range(15):
            obs, rew, _, _, _ = env.step(pinch)
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
            contacts = env.sim.backend_manager.backend.contacts
            assert contacts.per_contact_shape_properties and contacts.rigid_contact_stiffness is not None
            cnt = int(contacts.rigid_contact_count.numpy()[0])
            if cnt > 0:
                s0 = contacts.rigid_contact_shape0.numpy()[:cnt]
                s1 = contacts.rigid_contact_shape1.numpy()[:cnt]
                stiff = contacts.rigid_contact_stiffness.numpy()[:cnt]
                for a, b, k_val in zip(s0, s1, stiff):
                    if (int(a) in pad_set and int(b) in nut_set) or (int(b) in pad_set and int(a) in nut_set):
                        max_pcs = max(max_pcs, float(k_val))
        assert max_pcs > 0.0, "Expected non-zero per-contact hydroelastic stiffness on pad-nut pairs during pinch."


def test_solver_fault_recovery_and_final_episode_logging():
    """Verify faulted-world recovery, final-episode logging, and no history duplication under compute_final_obs."""
    cfg = _make_cfg(nut_sizes=("M8", "M8S", "M8W"), episode_length_s=0.2, compute_final_obs=True)
    with _managed_env(cfg) as env:
        env.reset()
        zero = torch.zeros((4, cfg.action_space), device=env.device)
        obs_prev, _, _, _, _ = env.step(zero)

        mjw = env.sim.backend_manager.backend.solver.mjw_data
        for buf in (mjw.qpos, mjw.qvel, mjw.qacc, mjw.qacc_warmstart, mjw.qfrc_actuator, mjw.qfrc_applied):
            wp.to_torch(buf)[1].fill_(float("nan"))

        obs, rew, term, _, extras = env.step(zero)
        assert bool(term[1].item()) and float(rew[1].item()) == 0.0 and torch.isfinite(obs["policy"]).all()
        # With compute_final_obs=True, non-reset env 0 must advance history once (matches final_obs), not twice.
        assert torch.allclose(obs["policy"][0], extras["final_obs"]["policy"][0])
        assert torch.allclose(obs["policy"][0, :-136], obs_prev["policy"][0, 136:])

        saw_final_log = False
        for _ in range(8):
            obs, rew, term, _, extras = env.step(zero)
            nf = wp.to_torch(env.sim.backend_manager.get_non_finite_worlds())
            assert not bool(term[1].item()) and not bool(nf[1].item())
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
            if "final_screw_turns_best" in extras["log"]:
                saw_final_log = True
                assert "final_screw_turns" in extras["log"] and "final_engaged_frac" in extras["log"]
        assert saw_final_log, "Expected final_screw_turns_best to be logged upon episode timeout."


def test_rsl_rl_runner_smoke(tmp_path):
    """Verify stock RSL-RL runner builds the matched CNN + LayerNorm MLP actor and completes a PPO update."""
    pytest.importorskip("rsl_rl")
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
        configure_rsl_rl_env_cfg,
        create_rsl_rl_runner,
        wrap_rsl_rl_env,
    )

    env_cfg, agent_cfg = resolve_task_config(TASK_ID, "rsl_rl_cfg_entry_point", overrides=[])
    env_cfg.scene.num_envs = 4
    env_cfg.nut_sizes = ("M8",)
    env_cfg.sync_derived_fields()
    agent_cfg.num_steps_per_env, agent_cfg.max_iterations, agent_cfg.logger = 2, 1, "tensorboard"
    agent_cfg.algorithm.num_learning_epochs, agent_cfg.algorithm.num_mini_batches = 1, 2

    configure_rsl_rl_env_cfg(env_cfg, agent_cfg)
    with _managed_env(env_cfg) as env:
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(env, agent_cfg), agent_cfg, log_dir=str(tmp_path))
        assert runner.alg.actor.cnn_latent_dim == 512
        actor_before = [p.detach().clone() for p in runner.alg.actor.parameters()]
        critic_before = [p.detach().clone() for p in runner.alg.critic.parameters()]
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
        actor_after = list(runner.alg.actor.parameters())
        critic_after = list(runner.alg.critic.parameters())
        assert all(torch.isfinite(p).all() for p in actor_after + critic_after)
        assert any(not torch.equal(a, b) for a, b in zip(actor_before, actor_after))
        assert any(not torch.equal(a, b) for a, b in zip(critic_before, critic_after))
