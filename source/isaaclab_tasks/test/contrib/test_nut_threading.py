# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit and kit-less environment tests for tactile nut threading."""

import math

import gymnasium as gym
import pytest
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.contrib.nut_threading.geometry import (
    DEFAULT_NUT_SIZES,
    advance_screw_turns,
    build_threaded_bolt_mesh,
    build_threaded_nut_mesh,
    get_metric_spec,
    nut_engaged_on_bolt,
    validate_nut_sizes,
)
from isaaclab_tasks.contrib.nut_threading.nut_threading_env import NutThreadingEnv, compute_patch_features
from isaaclab_tasks.contrib.nut_threading.nut_threading_env_cfg import NutThreadingEnvCfg
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_tasks.utils.hydra import collect_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


@pytest.mark.kitless
def test_nut_threading_registration_and_presets():
    task_id = "IsaacContrib-Nut-Threading-Sharpa"
    spec = gym.spec(task_id)
    assert spec.entry_point.endswith(".nut_threading_env:NutThreadingEnv")
    assert spec.kwargs["env_cfg_entry_point"].endswith(".nut_threading_env_cfg:NutThreadingEnvPresetsCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(".rsl_rl_ppo_cfg:NutThreadingPPORunnerPresetsCfg")
    assert spec.kwargs["default_agent"] == "rsl_rl"

    # Agent root declares only modality variants that change the agent (matching Isaac Lab preset contract).
    env_options = set(collect_presets(load_cfg_from_registry(task_id, "env_cfg_entry_point"))[""])
    agent_options = collect_presets(load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point"))[""]
    agent_variants = set(agent_options) - {"default"}
    assert env_options == {"default", "tactile", "no_tactile", "privileged"}
    assert agent_variants == {"no_tactile", "privileged"}
    assert all(agent_options[name] != agent_options["default"] for name in agent_variants)

    # All 6 composable (modality x contact_mode) combinations resolve cleanly with matching env + PPO runner.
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
        env_cfg, agent_cfg = resolve_task_config(task_id, "rsl_rl_cfg_entry_point", overrides=overrides)
        assert isinstance(env_cfg, NutThreadingEnvCfg)
        assert env_cfg.enable_tactile_obs is exp_tactile
        assert env_cfg.enable_privileged_policy_obs is exp_priv
        assert env_cfg.hydroelastic_contact is exp_hydro
        assert type(agent_cfg).__name__ == exp_runner

        assert env_cfg.nut_sizes == DEFAULT_NUT_SIZES == ("M8", "M8S", "M8W")
        assert env_cfg.scene.num_envs == 2048
        assert env_cfg.reset_tilt_max_deg == 20.0
        assert env_cfg.tilt_curriculum_steps == 20_000_000
        assert env_cfg.non_hex_ramp_env_steps == (4_000_000.0, 20_000_000.0)
        assert env_cfg.screw_torque_ramp_env_steps == (10_000_000.0, 20_000_000.0)
        assert agent_cfg.max_iterations == 3000

        # Every spawned nut's SDF hydroelastic flag and fastener count must match the resolved preset.
        nut_cfgs = [v for k, v in env_cfg.scene.__dict__.items() if k.startswith("nut_")]
        assert len(nut_cfgs) == len(DEFAULT_NUT_SIZES)
        assert all(n.spawn.mesh_collision_props.hydroelastic_enabled is exp_hydro for n in nut_cfgs)
        exp_priv_dim = env_cfg.obs_stack * (56 + len(DEFAULT_NUT_SIZES))
        if exp_priv:
            assert env_cfg.state_space == 0
            assert env_cfg.observation_space == env_cfg.obs_stack * (72 + 14) + exp_priv_dim
        else:
            assert env_cfg.state_space == exp_priv_dim


@pytest.mark.kitless
@pytest.mark.parametrize("size_name", DEFAULT_NUT_SIZES)
def test_procedural_threaded_meshes_watertight(size_name):
    nut = build_threaded_nut_mesh(size_name)
    bolt = build_threaded_bolt_mesh(size_name)
    assert nut.is_watertight
    assert bolt.is_watertight
    assert nut.volume > 0.0
    assert bolt.volume > 0.0


@pytest.mark.kitless
def test_screw_turn_kinematics():
    assert validate_nut_sizes(["m6", "M10"]) == ("M6", "M10")
    spec = get_metric_spec("M10")
    major = torch.tensor([spec.major_diameter_m])
    pitch = torch.tensor([spec.pitch_m])
    bolt_h = torch.tensor([spec.bolt_height_m])
    flange_h = torch.tensor([spec.flange_height_m])
    nut_h = torch.tensor([spec.nut_height_m])

    bolt_pos = torch.zeros((1, 1, 3))
    z_entry = spec.bolt_tip_z_offset_m + 0.5 * spec.nut_height_m
    nut_pos = torch.tensor([[[0.0, 0.0, z_entry - 0.001]]])
    ident = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]])

    engaged, depth, radial = nut_engaged_on_bolt(
        nut_pos, ident, bolt_pos, major, bolt_h, flange_h, nut_h, 0.004, math.radians(28.0)
    )
    assert bool(engaged.item())
    assert pytest.approx(float(depth.item()), abs=1e-6) == 0.001
    assert float(radial.item()) == 0.0

    baseline = torch.tensor([[-1.0]])
    turns = torch.zeros((1, 1))
    turns_best = torch.zeros((1, 1))
    yaw_turns = torch.zeros((1, 1))
    baseline, turns, turns_best, gain, prev_q, yaw_turns = advance_screw_turns(
        engaged, depth, pitch, baseline, turns, turns_best, ident, ident, yaw_turns
    )
    assert float(turns.item()) == 0.0
    assert float(gain.item()) == 0.0

    # Advance 1/4 turn clockwise (-Z) and descend 1/4 pitch.
    half_angle = -0.25 * math.pi
    q_quarter = torch.tensor([[[0.0, 0.0, math.sin(half_angle), math.cos(half_angle)]]])
    depth_next = depth + 0.25 * spec.pitch_m
    baseline, turns, turns_best, gain, prev_q, yaw_turns = advance_screw_turns(
        engaged, depth_next, pitch, baseline, turns, turns_best, q_quarter, prev_q, yaw_turns
    )
    assert pytest.approx(float(turns.item()), abs=1e-4) == 0.25
    assert pytest.approx(float(gain.item()), abs=1e-4) == 0.25


@pytest.mark.kitless
def test_patch_features_zero_and_contact():
    pts = torch.zeros((16, 3))
    pts[:, 0] = torch.linspace(-0.005, 0.005, 16)
    zero_levels = torch.zeros((2, 4, 4))
    feats_zero = compute_patch_features(
        zero_levels, pts, cell_area_m2=1e-6, full_scale_m=0.0015, pad_stiffness_pa_m=8.59e8
    )
    assert feats_zero.shape == (2, 7)
    assert torch.all(feats_zero == 0.0)

    active = torch.zeros((2, 4, 4))
    active[0, 1:3, 1:3] = 0.5
    feats = compute_patch_features(active, pts, cell_area_m2=1e-6, full_scale_m=0.0015, pad_stiffness_pa_m=8.59e8)
    assert torch.isfinite(feats).all()
    assert float(feats[0, 0]) > 0.0
    assert float(feats[0, 4]) == pytest.approx(0.25)
    assert float(feats[0, 5]) == pytest.approx(0.5)
    assert torch.all(feats[1] == 0.0)


@pytest.mark.kitless
def test_hydra_omegaconf_serializable():
    from omegaconf import OmegaConf

    task_id = "IsaacContrib-Nut-Threading-Sharpa"
    for overrides in (
        [],
        ["presets=no_tactile"],
        ["presets=privileged"],
        ["presets=point"],
        ["presets=no_tactile,point"],
        ["presets=privileged,point"],
    ):
        env_cfg, agent_cfg = resolve_task_config(task_id, "rsl_rl_cfg_entry_point", overrides=overrides)
        assert OmegaConf.create(env_cfg.to_dict()) is not None
        assert OmegaConf.create(agent_cfg.to_dict()) is not None


@pytest.mark.kitless
def test_tactile_env_reset_step_and_obs():
    cfg = NutThreadingEnvCfg()
    cfg.scene.num_envs = 4
    cfg.nut_sizes = ("M6", "M10W")
    cfg.reset_tilt_max_deg = 0.0
    cfg.non_hex_ramp_env_steps = (0.0, 1.0)
    cfg.screw_torque_ramp_env_steps = (0.0, 1.0)
    cfg.__post_init__()
    env = NutThreadingEnv(cfg)
    try:
        obs, _ = env.reset()
        assert set(obs.keys()) == {"policy", "tactile", "critic"}
        stack = cfg.obs_stack
        num_nuts = len(cfg.nut_sizes)
        assert obs["policy"].shape == (4, stack * 117)
        assert obs["tactile"].shape == (4, 2 * stack, 60, 60)
        assert obs["critic"].shape == (4, stack * (56 + num_nuts))
        assert torch.isfinite(obs["policy"]).all()
        assert torch.isfinite(obs["tactile"]).all()
        assert torch.isfinite(obs["critic"]).all()

        # Coarse vision nut position noise must stay bounded by coarse_vision_max_error_m (10 mm).
        env_idx = torch.arange(4, device=env.device)
        true_nut_pos = env.nut_pos[env_idx, env.active_nut_idx]
        seen_err = torch.linalg.vector_norm(env._seen_nut_pos() - true_nut_pos, dim=-1)
        assert float(seen_err.max().item()) <= cfg.coarse_vision_max_error_m + 1.0e-5

        # Zero-action hold should keep all nuts calmly engaged on their bolts with a flat forward palm.
        zero_action = torch.zeros((4, env.cfg.action_space), device=env.device)
        for _ in range(5):
            obs, rew, term, trunc, extras = env.step(zero_action)
            assert torch.isfinite(obs["policy"]).all()
            assert torch.isfinite(obs["tactile"]).all()
            assert torch.isfinite(rew).all()
            assert term.shape == (4,)
            assert trunc.shape == (4,)
        assert float(extras["log"]["engaged_frac"]) >= 0.75

        # After advancing past the torque ramp and resetting, active nuts receive non-zero thread frictionloss.
        env.reset()
        env.step(zero_action)
        assert env._dof_frictionloss is not None
        assert float(env._dof_frictionloss[:4, env._nut_spin_dofs].max().item()) > 0.001

        # Noise-blind reset must leak zero nut size/style info into initial joint positions.
        saved_noise = (
            env.cfg.bolt_pos_noise_m,
            env.cfg.coarse_vision_bias_m,
            env.cfg.coarse_vision_max_error_m,
            env.cfg.reset_bolt_xy_jitter_m,
        )
        env.cfg.bolt_pos_noise_m = 0.0
        env.cfg.coarse_vision_bias_m = 0.0
        env.cfg.coarse_vision_max_error_m = 0.0
        env.cfg.reset_bolt_xy_jitter_m = 0.0
        env.reset()
        q_init = env.robot.data.joint_pos.torch.clone()
        q_spread = float((q_init.max(dim=0).values - q_init.min(dim=0).values).max().item())
        assert q_spread < 1.0e-5, f"Blind reset leaked nut size/style info (joint spread={q_spread:.6f})."
        (
            env.cfg.bolt_pos_noise_m,
            env.cfg.coarse_vision_bias_m,
            env.cfg.coarse_vision_max_error_m,
            env.cfg.reset_bolt_xy_jitter_m,
        ) = saved_noise

        # Verify flat downward palm facing +X (palm +X -> world -Z, palm +Z -> world +X).
        q_palm = env.palm_rot[0]
        x, y, z, w = [float(v) for v in q_palm]
        palm_normal_z = 2.0 * (x * z - y * w)
        palm_distal_x = 2.0 * (x * z + y * w)
        assert palm_normal_z < -0.95, f"Expected flat downward palm normal, got z={palm_normal_z:.3f}"
        assert palm_distal_x > 0.95, f"Expected forward-aligned palm distal axis, got x={palm_distal_x:.3f}"
        assert cfg.scene.robot.spawn.articulation_props.self_collision_enabled is True

        # Gentle pinch closure should produce non-zero hydroelastic deformation.
        pinch_action = torch.zeros((4, env.cfg.action_space), device=env.device)
        pinch_action[:, [7, 9, 11, 12, 14, 15]] = 0.65
        peak_tactile = 0.0
        for _ in range(20):
            obs, rew, _, _, _ = env.step(pinch_action)
            assert torch.isfinite(obs["tactile"]).all()
            assert torch.isfinite(rew).all()
            peak_tactile = max(peak_tactile, float(obs["tactile"][:, -2:].max().item()))
        assert peak_tactile > 0.0, "Expected non-zero hydroelastic tactile deformation during pinch."

        # Self-collision check: remove nut and flex thumb+index hard; distal phalanges must not interpenetrate.
        act_idx = int(env.active_nut_idx[0].item())
        far_pose = torch.tensor([[0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0]], device=env.device)
        far_pose[:, :3] += env.scene.env_origins[0:1]
        env.nuts[act_idx].write_root_pose_to_sim_index(root_pose=far_pose, env_ids=torch.tensor([0], device=env.device))
        env.cfg.max_tip_nut_distance_m = 10.0
        hard_pinch = torch.zeros((4, env.cfg.action_space), device=env.device)
        hard_pinch[:, [7, 9, 11, 12, 14, 15]] = 1.0
        thumb_dp = env.robot.body_names.index("right_thumb_DP")
        index_dp = env.robot.body_names.index("right_index_DP")
        min_dp_dist_m = float("inf")
        for _ in range(30):
            env.step(hard_pinch)
            d = torch.linalg.vector_norm(
                env.robot.data.body_pos_w.torch[0, index_dp] - env.robot.data.body_pos_w.torch[0, thumb_dp]
            )
            min_dp_dist_m = min(min_dp_dist_m, float(d.item()))
        assert min_dp_dist_m > 0.015, (
            f"Thumb and index distal phalanges clipped through each other ({min_dp_dist_m * 1e3:.1f} mm)."
        )
    finally:
        env.close()


@pytest.mark.kitless
def test_no_tactile_point_and_privileged_envs():
    task_id = "IsaacContrib-Nut-Threading-Sharpa"

    # No-tactile asymmetric actor (proprio + noisy pose MLP, privileged critic).
    vcfg, _ = resolve_task_config(task_id, "rsl_rl_cfg_entry_point", overrides=["presets=no_tactile"])
    vcfg.scene.num_envs = 4
    vcfg.nut_sizes = ("M8", "M8S")
    venv = NutThreadingEnv(vcfg)
    try:
        obs, _ = venv.reset()
        assert set(obs.keys()) == {"policy", "critic"}
        assert obs["policy"].shape == (4, vcfg.obs_stack * 103)
        assert obs["critic"].shape == (4, vcfg.obs_stack * (56 + 2))
        obs, rew, _, _, _ = venv.step(torch.zeros((4, vcfg.action_space), device=venv.device))
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
    finally:
        venv.close()

    # Point-contact tactile actor (Warp raycast tactile maps without hydroelastic contact).
    pcfg, _ = resolve_task_config(task_id, "rsl_rl_cfg_entry_point", overrides=["presets=point"])
    pcfg.scene.num_envs = 4
    pcfg.nut_sizes = ("M8", "M10W")
    penv = NutThreadingEnv(pcfg)
    try:
        obs, _ = penv.reset()
        assert set(obs.keys()) == {"policy", "tactile", "critic"}
        assert obs["tactile"].shape == (4, 2 * pcfg.obs_stack, 60, 60)
        pinch = torch.zeros((4, pcfg.action_space), device=penv.device)
        pinch[:, [7, 9, 11, 12, 14, 15]] = 0.65
        peak = 0.0
        for _ in range(20):
            obs, rew, _, _, _ = penv.step(pinch)
            assert torch.isfinite(obs["tactile"]).all() and torch.isfinite(rew).all()
            peak = max(peak, float(obs["tactile"][:, -2:].max().item()))
        assert peak > 0.0, "Expected non-zero raycast tactile map under point-contact physics."
    finally:
        penv.close()

    # Privileged state oracle actor (point-contact ablation).
    scfg, _ = resolve_task_config(task_id, "rsl_rl_cfg_entry_point", overrides=["presets=privileged,point"])
    scfg.scene.num_envs = 4
    scfg.nut_sizes = ("M10",)
    senv = NutThreadingEnv(scfg)
    try:
        obs, _ = senv.reset()
        assert set(obs.keys()) == {"policy"}
        assert obs["policy"].shape == (4, scfg.obs_stack * (142 + 1))
        obs, rew, _, _, _ = senv.step(torch.zeros((4, scfg.action_space), device=senv.device))
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
    finally:
        senv.close()


@pytest.mark.kitless
def test_direct_dr_and_contact_budgets():
    # Verify direct mjw_model.geom_friction DR, explicit contact budgets, and per-contact hydroelastic stiffness.
    cfg = NutThreadingEnvCfg()
    cfg.scene.num_envs = 4
    cfg.__post_init__()
    env = NutThreadingEnv(cfg)
    try:
        assert env._num_nuts == len(DEFAULT_NUT_SIZES)
        assert env._direct_geom_friction, "Expected direct mjw_model.geom_friction DR path to be active."
        coll_cfg = env.cfg.sim.physics.collision_cfg
        assert coll_cfg.rigid_contact_max is not None and coll_cfg.max_triangle_pairs is not None

        obs, _ = env.reset()
        assert obs["critic"].shape == (4, cfg.obs_stack * (56 + len(DEFAULT_NUT_SIZES)))
        # Verify mjw_model.geom_friction matches sampled env_grip_friction and env_bolt_friction.
        gf = env._mjw_geom_friction
        ea = torch.arange(4, device=env.device).unsqueeze(-1)
        assert torch.allclose(
            gf[ea, env._dr_pad_geoms, 0], env.env_grip_friction.unsqueeze(-1).expand(-1, 2), atol=1e-6
        )
        assert torch.allclose(
            gf[ea, env._dr_nut_geoms, 0], env.env_grip_friction.unsqueeze(-1).expand(-1, 3), atol=1e-6
        )
        assert torch.allclose(
            gf[ea, env._dr_bolt_geoms, 0], env.env_bolt_friction.unsqueeze(-1).expand(-1, 3), atol=1e-6
        )

        # Partial async reset should keep everything finite and skip untouched parked slots cleanly.
        env._reset_idx(torch.tensor([0, 2], device=env.device))
        pinch = torch.zeros((4, cfg.action_space), device=env.device)
        pinch[:, [7, 9, 11, 12, 14, 15]] = 0.6
        max_pcs = 0.0
        for _ in range(15):
            obs, rew, _, _, _ = env.step(pinch)
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
            contacts = env.sim.backend_manager.backend.contacts
            assert contacts.per_contact_shape_properties and contacts.rigid_contact_stiffness is not None
            cnt = int(contacts.rigid_contact_count.numpy()[0])
            if cnt > 0:
                max_pcs = max(max_pcs, float(contacts.rigid_contact_stiffness.numpy()[:cnt].max()))
        assert max_pcs > 0.0, "Expected non-zero per-contact hydroelastic stiffness under pinch contact."
    finally:
        env.close()


@pytest.mark.kitless
def test_solver_fault_recovery_and_final_episode_logging():
    """Verify a solver-faulted world recovers cleanly on reset (no length-1 loop) and logs episode-final metrics."""
    import warp as wp

    cfg = NutThreadingEnvCfg()
    cfg.nut_sizes = ("M8", "M8S", "M8W")
    cfg.scene.num_envs = 4
    cfg.episode_length_s = 0.2  # 6 steps at 30 Hz so timeout triggers quickly
    cfg.__post_init__()
    env = NutThreadingEnv(cfg)
    try:
        env.reset()
        zero = torch.zeros((4, cfg.action_space), device=env.device)
        env.step(zero)

        # Inject a full MJWarp solver NaN fault into world 1 (including parked slots & warmstart).
        mjw_data = env.sim.backend_manager.backend.solver.mjw_data
        for name in ("qpos", "qvel", "qacc", "qacc_warmstart", "qfrc_actuator", "qfrc_applied"):
            wp.to_torch(getattr(mjw_data, name))[1].fill_(float("nan"))

        # Step 1 catches the fault, zeroes its reward, and resets all bolts/nuts in world 1.
        obs, rew, term, _, _ = env.step(zero)
        assert bool(term[1].item())
        assert float(rew[1].item()) == 0.0
        assert torch.isfinite(obs["policy"]).all()

        # Subsequent steps must remain finite & non-terminated (no length-1 reset loop).
        saw_final_log = False
        for _ in range(8):
            obs, rew, term, trunc, extras = env.step(zero)
            assert not bool(term[1].item()), "Faulted world stuck in length-1 termination loop after reset."
            assert not bool(wp.to_torch(env.sim.backend_manager.get_non_finite_worlds())[1].item())
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
            if "final_screw_turns_best" in extras["log"]:
                saw_final_log = True
                assert "final_screw_turns" in extras["log"]
                assert "final_engaged_frac" in extras["log"]
        assert saw_final_log, "Expected final_screw_turns_best to be logged upon episode timeout."
    finally:
        env.close()
