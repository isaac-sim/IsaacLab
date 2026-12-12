# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for BAM actuator authoring and its Newton-native composition.

The authored composition is imported into a Newton model and stepped through the actuator adapter with
test-supplied joint state and external load. Newton's control, clamp and motor, with Isaac Lab's gearbox friction,
are checked against upstream BAM recordings.
"""

import sys
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.actuators.bam import BamCommandLag, BamFriction
from newton import ModelBuilder
from newton.actuators import (
    ActuatorControlPD,
    ActuatorSensorEncoder,
    ClampingCurrentDuty,
    MotorDC,
    PowerSupplyDCSource,
)

from pxr import Usd, UsdPhysics

from isaaclab.actuators import BamActuatorCfg, BamMotorCfg
from isaaclab.actuators.newton import NewtonActuatorAdapter
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.sim.schemas.schemas_actuators import author_actuator_prims, define_actuator_properties
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

pytestmark = [pytest.mark.unit, pytest.mark.filterwarnings("error::DeprecationWarning")]

BAM_DATA_DIR = f"{ISAACLAB_NUCLEUS_DIR}/Tests/BAM"
"""Hosted BAM fixtures: the upstream XL330/m6 recordings."""

JOINT_NAMES = ["servo_0", "servo_1"]
"""Joints of the fixture; two, so the shared supply is observable."""

DT = 1.0 / 120.0
"""Physics timestep [s]."""

VIN = 7.4
"""Nominal supply voltage [V]."""

KP_FW = 200.0
"""Firmware proportional gain [-]."""


@pytest.fixture(scope="module")
def goldens() -> dict[str, np.ndarray]:
    """Upstream BAM 62bd8ce recordings and the identified fit they were made with."""
    with np.load(retrieve_file_path(f"{BAM_DATA_DIR}/bam_xl330_m6_goldens.npz")) as data:
        return {key: data[key] for key in data.files}


def make_cfg(goldens: dict[str, np.ndarray], **overrides) -> BamActuatorCfg:
    """Build a BAM configuration from the recorded m6 fit."""
    params = {key.removeprefix("attr_"): goldens[key].item() for key in goldens if key.startswith("attr_")}
    params["resistance"] = params.pop("R")
    motor = BamMotorCfg(model="m6", **{f.name: params[f.name] for f in fields(BamMotorCfg) if f.name in params})
    return BamActuatorCfg(**{"joint_names_expr": ["servo_.*"], "motor": motor, "vin": VIN, "kp_fw": KP_FW, **overrides})


def make_stage(backlash: bool = False) -> Usd.Stage:
    """Create a fixed-base articulation with two servo hinges, each optionally followed by a play hinge."""
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    UsdPhysics.ArticulationRootAPI.Apply(stage.DefinePrim("/Robot", "Xform"))

    def add_body(name: str) -> None:
        mass = UsdPhysics.MassAPI.Apply(stage.DefinePrim(f"/Robot/{name}", "Xform"))
        UsdPhysics.RigidBodyAPI.Apply(mass.GetPrim())
        mass.CreateMassAttr(0.1)
        mass.CreateDiagonalInertiaAttr((1.0e-3, 1.0e-3, 1.0e-3))

    def add_hinge(name: str, parent: str, child: str) -> UsdPhysics.RevoluteJoint:
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Robot/{name}")
        joint.CreateBody0Rel().SetTargets([f"/Robot/{parent}"])
        joint.CreateBody1Rel().SetTargets([f"/Robot/{child}"])
        joint.CreateAxisAttr("Z")
        return joint

    add_body("base")
    UsdPhysics.FixedJoint.Define(stage, "/Robot/root").CreateBody1Rel().SetTargets(["/Robot/base"])
    for name in JOINT_NAMES:
        add_body(f"{name}_rotor")
        add_hinge(name, "base", f"{name}_rotor")
        if backlash:
            add_body(f"{name}_link")
            play = add_hinge(f"passive_{name}_backlash", f"{name}_rotor", f"{name}_link")
            play.CreateLowerLimitAttr(-1.0)
            play.CreateUpperLimitAttr(1.0)
    return stage


def make_model(cfg: BamActuatorCfg, num_envs: int, device: str, backlash: bool = False) -> SimpleNamespace:
    """Author *cfg*, import it into Newton per environment and bind an adapter, as the articulation path does."""
    stage = make_stage(backlash)
    author_actuator_prims(stage, "/Robot", {"servo": cfg})
    prototype = ModelBuilder()
    prototype.add_usd(stage)
    builder = ModelBuilder()
    builder.replicate(prototype, num_envs)
    model = builder.finalize(device=device)
    (actuator,) = model.actuators
    if isinstance(actuator.command_interface, BamCommandLag):
        actuator.command_interface.env_dof_stride = len(JOINT_NAMES)
    adapter = NewtonActuatorAdapter(
        list(model.actuators),
        num_envs,
        model.joint_dof_count // num_envs,
        dof_offset=0,
        device=device,
        power_supplies=model.power_supplies,
    )
    control = model.control()
    adapter.finalize(control)
    dofs = actuator.indices.numpy().reshape(num_envs, len(JOINT_NAMES))
    names = ("qfrc_bias", "qfrc_constraint", "qfrc_frictionloss")
    return SimpleNamespace(
        model=model,
        adapter=adapter,
        actuator=actuator,
        dofs=dofs,
        state=model.state(),
        control=control,
        friction=BamFriction(cfg.motor, wp.array(dofs.ravel(), dtype=wp.uint32, device=device), num_envs),
        # Stand-ins for the solver's load observables.
        loads=SimpleNamespace(
            **{name: wp.zeros(model.joint_dof_count, dtype=wp.float32, device=device) for name in names}
        ),
        device=device,
    )


def scatter(array: wp.array, dofs: np.ndarray, values: np.ndarray) -> None:
    """Write *values* into the entries *dofs* of a flat array."""
    full = array.numpy()
    full[dofs] = values
    array.assign(full)


def step(bam: SimpleNamespace, joint_pos: np.ndarray, joint_vel: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """Run one physics step's actuator hooks and return the applied effort [N.m], shape ``(num_envs, J)``."""
    # Revolute joints only: joint_q and joint_target_q share joint_qd's layout.
    arrays = (bam.state.joint_q, bam.state.joint_qd, bam.control.joint_target_q)
    for array, values in zip(arrays, (joint_pos, joint_vel, target_pos), strict=True):
        scatter(array, bam.dofs, values)
    with wp.ScopedDevice(bam.device):
        bam.friction.compute_budget(bam.state.joint_qd, bam.loads, bam.model.joint_friction)
        bam.adapter.step(bam.state, bam.control, DT)
        bam.friction.record_applied_effort(bam.control.joint_f)
    return bam.control.joint_f.numpy()[bam.dofs]


def supply_voltage(bam: SimpleNamespace) -> np.ndarray:
    """Supply voltage each environment's servos read on the next step [V], shape ``(num_envs, J)``."""
    rows = bam.actuator.actuator_indices.numpy().reshape(bam.dofs.shape)
    return bam.control.actuator_supply_voltage.numpy()[rows]


"""
Configuration and authoring.
"""


def test_bam_requires_the_newton_backend(monkeypatch, goldens):
    """BAM is rejected on a PhysX simulation, even without the Newton package installed."""
    sim_ctx = SimpleNamespace(
        cfg=SimulationCfg(use_newton_actuators=True), backend_manager=SimpleNamespace(backend_name="physx")
    )
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim_ctx)
    monkeypatch.setitem(sys.modules, "isaaclab_newton", None)
    with pytest.raises(ValueError, match="BAM requires.*Newton backend"):
        define_actuator_properties("/Robot", {"servo": make_cfg(goldens)})


def test_authoring_rejects_unsupported_settings(goldens):
    """An effort limit would silently clamp the motor duty, and a missing play hinge would read no backlash."""
    with pytest.raises(ValueError, match="BAM has no effort limit"):
        author_actuator_prims(make_stage(), "/Robot", {"servo": make_cfg(goldens, actuator_effort_limit=0.5)})
    with pytest.raises(ValueError, match="BAM backlash requires a revolute sibling play hinge: /Robot/servo_0_play"):
        author_actuator_prims(make_stage(), "/Robot", {"servo": make_cfg(goldens, backlash_joint_template="{}_play")})


@pytest.mark.parametrize("max_delay, backlash", [(0, False), (3, True)])
def test_newton_imports_the_authored_composition(goldens, max_delay, backlash):
    """Newton builds the duty control, clamp, motor, lag and encoder, with one supply per environment."""
    cfg = make_cfg(goldens, supply_resistance=0.05, max_delay=max_delay, min_delay=min(max_delay, 1))
    if backlash:
        cfg.backlash_joint_template = "passive_{}_backlash"
    bam = make_model(cfg, num_envs=3, device="cpu", backlash=backlash)
    actuator = bam.actuator
    assert isinstance(actuator.control, ActuatorControlPD)
    np.testing.assert_allclose(actuator.control.kp.numpy(), KP_FW * cfg.motor.error_gain, rtol=1e-6)
    assert [type(clamp) for clamp in actuator.clamping] == [ClampingCurrentDuty]
    assert isinstance(actuator.motor, MotorDC)
    assert isinstance(actuator.command_interface, BamCommandLag) == bool(max_delay)
    if max_delay:
        assert actuator.command_interface.buf_depth == max_delay
        assert actuator.command_interface.min_delay == 1
    assert isinstance(actuator.sensor, ActuatorSensorEncoder) == backlash
    if backlash:
        # Each servo's encoder reads its play hinge, the next coordinate of its pair.
        np.testing.assert_array_equal(actuator.sensor.output_joint_pos_indices.numpy(), bam.dofs.ravel() + 1)
    (supply,) = bam.model.power_supplies
    assert isinstance(supply, PowerSupplyDCSource)
    np.testing.assert_array_equal(supply.world.numpy(), [0, 1, 2])
    np.testing.assert_allclose(supply.resistance.numpy(), 0.05)
    np.testing.assert_allclose(supply_voltage(bam), VIN)


"""
Actuator behavior.
"""


@pytest.mark.parametrize("device", test_devices())
def test_motor_and_friction_match_upstream_goldens(goldens, device):
    """Newton's control, clamp and motor and Isaac Lab's friction budget reproduce upstream motor and m6 outputs.

    Nothing clamps the motor torque, so the applied and the computed effort are both the motor torque.
    """
    cfg = make_cfg(goldens)
    bam = make_model(cfg, num_envs=len(goldens["q"]) // 2, device=device)
    # The previous applied torque is an independent golden input, not recomputed by the port.
    bam.friction.prev_applied_torque.assign(goldens["prev_tau"].astype(np.float32).reshape(-1, 2))
    # Spread the external load over the observables: -bias + constraint - the servo's own friction loss.
    ext_tau = goldens["ext_tau"].astype(np.float32)
    bias = np.float32(-0.25) * ext_tau
    frictionloss = np.full_like(ext_tau, 0.125)
    for name, values in (("qfrc_bias", bias), ("qfrc_frictionloss", frictionloss)):
        scatter(getattr(bam.loads, name), bam.dofs.ravel(), values)
    scatter(bam.loads.qfrc_constraint, bam.dofs.ravel(), ext_tau + bias + frictionloss)
    effort = step(bam, *(goldens[key].reshape(-1, 2) for key in ("q", "dq", "q_target")))
    np.testing.assert_allclose(effort.ravel(), goldens["motor_torque"], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(bam.adapter.computed_effort_2d.numpy()[:, :2], effort)
    budget = bam.friction.friction_budget.numpy().ravel()
    np.testing.assert_allclose(budget, goldens["frictionloss_budget"], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(bam.model.joint_friction.numpy()[bam.dofs.ravel()], budget)


@pytest.mark.parametrize("device", test_devices())
def test_effort_feedback_and_environment_reset(goldens, device):
    """Friction feeds back the applied torque, the supply sags, and a reset restores only its environment."""
    cfg = make_cfg(goldens, supply_resistance=0.5)
    bam = make_model(cfg, num_envs=2, device=device)
    pos, vel, zeros = np.array([[0.3, -0.1]] * 2), np.array([[0.5, -0.4]] * 2), np.zeros((2, 2))
    effort = step(bam, pos, vel, zeros)
    budget = bam.friction.friction_budget.numpy().copy()

    # The next budget reads the previously applied torque.
    step(bam, zeros, zeros, zeros)
    rest_budget = cfg.motor.friction_base + cfg.motor.friction_stribeck
    load_gain = cfg.motor.load_friction_motor + cfg.motor.load_friction_motor_stribeck
    np.testing.assert_allclose(
        bam.friction.friction_budget.numpy(), rest_budget + np.abs(effort) * load_gain, rtol=1e-6
    )

    # Reset clears the selected environment's history and supply; the other keeps its sagged supply.
    step(bam, pos, vel, zeros)
    sagged = supply_voltage(bam)
    assert (sagged < VIN).all(), "the servos must load their supply"
    bam.adapter.reset(torch.tensor([0], device=device))
    bam.friction.reset(torch.tensor([0], device=device))
    np.testing.assert_allclose(supply_voltage(bam)[0], VIN, rtol=1e-6)
    np.testing.assert_array_equal(supply_voltage(bam)[1], sagged[1])
    np.testing.assert_allclose(step(bam, pos, vel, zeros)[0], effort[0], rtol=1e-6)
    np.testing.assert_allclose(bam.friction.friction_budget.numpy()[0], budget[0], rtol=1e-6)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_command_lags_differ_per_environment_and_episode(goldens, device):
    """Lags refresh on staggered per-environment phases, change after a reset, and replay through a CUDA graph."""
    num_envs, period = 16, 4
    cfg = make_cfg(goldens, min_delay=1, max_delay=3, delay_update_period=period)
    # The second model never resets after start-up, so it continues every untouched environment.
    models = [make_model(cfg, num_envs, device) for _ in range(2)]
    zeros = np.zeros((num_envs, 2))
    graphs = []
    for bam in models:
        step(bam, zeros, zeros, zeros)  # Compile before CUDA capture.
        bam.adapter.reset(torch.arange(num_envs, device=device))
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            bam.adapter.step(bam.state, bam.control, DT, swap_state=False)
        graphs.append(capture.graph)
    # Small commands stay in the linear firmware regime at rest, so each torque identifies the delayed command.
    command_step = 0.001
    kt, resistance = goldens["attr_kt"].item(), goldens["attr_R"].item()
    torque_step = command_step * KP_FW * goldens["attr_error_gain"].item() * VIN * kt / resistance

    def rollout(steps: range) -> np.ndarray:
        """Replay a ramped command and return each step's lag, shape ``(steps, model, env, joint)``."""
        lags = []
        for index in steps:
            for bam, graph in zip(models, graphs, strict=True):
                bam.control.joint_target_q.fill_(command_step * index)
                with wp.ScopedDevice(device):
                    wp.capture_launch(graph)
            efforts = np.stack([bam.control.joint_f.numpy()[bam.dofs] for bam in models])
            lags.append(index - np.rint(efforts / torque_step).astype(int))
        return np.stack(lags)

    first = rollout(range(24))
    # Step 0 has no history to delay; later lags are drawn or held within [min_delay, max_delay].
    np.testing.assert_array_equal(np.unique(first[1:]), [1, 2, 3])
    np.testing.assert_array_equal(first[..., 0], first[..., 1])
    np.testing.assert_array_equal(first[:, 0], first[:, 1])
    phases = set()
    # Skip warm-up, where the buffer clips the lag to the available history.
    for env_lags in first[period:, 0, :, 0].T:
        changed = np.flatnonzero(np.diff(env_lags)) + period + 1
        residues = {int(index) % period for index in changed}
        assert len(residues) <= 1
        phases.update(residues)
    assert len(phases) > 1, "lag refreshes must not synchronize every environment"
    histories = {tuple(env_lags) for env_lags in first[:, 0, :, 0].T}
    assert len(histories) > period, "environments sharing a phase must draw independent lags"

    models[0].adapter.reset(torch.tensor([0], device=device))
    second = rollout(range(24, 48))
    assert not np.array_equal(first[:, 0, 0], second[:, 0, 0]), "reset replayed the same delay sequence"
    np.testing.assert_array_equal(second[:, 0, 1:], second[:, 1, 1:])
