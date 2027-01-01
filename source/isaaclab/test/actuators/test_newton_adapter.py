# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the PhysX-side Newton actuator adapter and its host runtime."""

import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnx
import pytest
import torch
import warp as wp
from newton._src.actuators.utils import load_checkpoint
from newton.actuators import (
    ActuatorControlNeuralMLP,
    ActuatorControlPD,
    ActuatorParsed,
    ClampingEffortSpeed,
    ClampingMaxEffort,
    ClampingPositionBased,
    CommandInterfaceDelay,
    parse_actuator_prim,
)

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from isaaclab.actuators import (
    ActuatorBaseCfg,
    ActuatorNetMLPCfg,
    DCMotor,
    DCMotorCfg,
    DelayedPDActuatorCfg,
    IdealPDActuatorCfg,
    RemotizedPDActuatorCfg,
)
from isaaclab.actuators.newton import NewtonActuatorAdapter
from isaaclab.actuators.newton.physx_runtime import PhysxActuatorRuntime
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.sim.schemas import schemas_actuators
from isaaclab.sim.schemas.schemas_actuators import (
    author_actuator_prims,
    define_actuator_properties,
    resave_checkpoint_with_metadata,
)
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.test.utils.actuator_equivalence import (
    make_dummy_lstm_checkpoint,
    make_dummy_mlp_checkpoint,
    make_newton_lstm_checkpoint,
)

_JOINT_NAMES = ["pd_a", "pd_b", "dc_a", "dc_b", "remote_a", "remote_b"]


class MisleadingImplicitActuatorDCMotor(DCMotor):
    """Explicit actuator whose class name contains ``ImplicitActuator``."""


def _write_pickle_marker(marker_path: str) -> str:
    Path(marker_path).write_text("deserialized", encoding="utf-8")
    return "deserialized"


class _PickleMarker:
    def __init__(self, marker_path: str):
        self.marker_path = marker_path

    def __reduce__(self):
        return _write_pickle_marker, (self.marker_path,)


def _make_robot_stage() -> Usd.Stage:
    """Create a robot with one revolute joint per entry of ``_JOINT_NAMES`` and no actuators."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/Robot")

    bodies = [UsdGeom.Xform.Define(stage, f"/World/Robot/body_{index}") for index in range(len(_JOINT_NAMES))]
    for body in bodies:
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())

    joints = [UsdPhysics.RevoluteJoint.Define(stage, f"/World/Robot/{name}") for name in _JOINT_NAMES]
    for joint, body in zip(joints, bodies, strict=True):
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
    return stage


def _make_actuator_stage() -> Usd.Stage:
    stage = _make_robot_stage()
    author_actuator_prims(
        stage,
        "/World/Robot",
        {
            "pd_a": DelayedPDActuatorCfg(
                joint_names_expr=["pd_a"], stiffness=11.0, damping=1.5, actuator_effort_limit=21.0, max_delay=2
            ),
            "pd_b": DelayedPDActuatorCfg(
                joint_names_expr=["pd_b"], stiffness=22.0, damping=2.5, actuator_effort_limit=32.0, max_delay=4
            ),
            "dc_a": DCMotorCfg(
                joint_names_expr=["dc_a"],
                stiffness=33.0,
                damping=3.5,
                actuator_effort_limit=43.0,
                actuator_velocity_limit=7.0,
                saturation_effort=53.0,
            ),
            "dc_b": DCMotorCfg(
                joint_names_expr=["dc_b"],
                stiffness=44.0,
                damping=4.5,
                actuator_effort_limit=54.0,
                actuator_velocity_limit=8.0,
                saturation_effort=64.0,
            ),
            "remote_a": RemotizedPDActuatorCfg(
                joint_names_expr=["remote_a"],
                stiffness=55.0,
                damping=5.5,
                actuator_effort_limit=65.0,
                max_delay=1,
                joint_parameter_lookup=[[-1.0, 1.0, 10.0], [1.0, 1.0, 20.0]],
            ),
            "remote_b": RemotizedPDActuatorCfg(
                joint_names_expr=["remote_b"],
                stiffness=55.0,
                damping=5.5,
                actuator_effort_limit=65.0,
                max_delay=1,
                joint_parameter_lookup=[[-1.0, 1.0, 11.0], [1.0, 1.0, 21.0]],
            ),
        },
    )
    return stage


def _make_asset_stage(tmp_path: Path, asset: Usd.Stage) -> Usd.Stage:
    """Reference *asset* as a spawned robot whose joints carry USD actuators."""
    asset_path = tmp_path / "robot.usda"
    asset.GetRootLayer().Export(str(asset_path))
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/Robot").GetReferences().AddReference(str(asset_path), "/World/Robot")
    return stage


def _parsed_actuator(stage: Usd.Stage, joint_name: str) -> ActuatorParsed:
    """Parse the single active actuator that Newton builds for *joint_name*."""
    parsed = [
        entry
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"))
        if (entry := parse_actuator_prim(prim, allow_unsafe_torch_checkpoints=True))
        and entry.target_path == f"/World/Robot/{joint_name}"
    ]
    assert len(parsed) == 1, parsed
    return parsed[0]


def test_newton_actuator_path_is_enabled_by_default():
    """Use the Newton actuator path unless the legacy path is explicitly requested."""
    assert SimulationCfg().use_newton_actuators
    assert not SimulationCfg(use_newton_actuators=False).use_newton_actuators


def test_checkpoint_metadata_rejects_pickle_without_deserializing(monkeypatch, tmp_path):
    """Reject legacy pickle checkpoints before their payload can execute."""
    checkpoint_path = tmp_path / "actuator.pt"
    marker_path = tmp_path / "pickle-executed"
    torch.save({"model": _PickleMarker(str(marker_path))}, checkpoint_path)
    monkeypatch.setattr("isaaclab.utils.assets.retrieve_file_path", lambda _: str(checkpoint_path))

    with pytest.raises(ValueError, match="expected a TorchScript archive"):
        resave_checkpoint_with_metadata(str(checkpoint_path), {})

    assert not marker_path.exists()


@pytest.mark.parametrize(
    ("model_path", "expected_opt_in"),
    [
        ("network.pt", True),
        ("network.pth", True),
        ("network.PT2", True),
        (None, False),
        ("network.onnx", False),
        ("network.pt.backup", False),
    ],
)
def test_from_usd_limits_torch_checkpoint_opt_in(monkeypatch, model_path, expected_opt_in):
    """Pass Newton's unsafe-import opt-in only for authored Torch checkpoint paths."""
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/Actuator", "NewtonActuator")
    if model_path is not None:
        prim.CreateAttribute("newton:modelPath", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(model_path))
    parse = Mock(return_value=None)
    monkeypatch.setattr("isaaclab.actuators.newton.adapter.parse_actuator_prim", parse)

    with pytest.raises(ValueError, match="No NewtonActuator prims found"):
        NewtonActuatorAdapter.from_usd(stage, ["joint"], 1, 1, "cpu", articulation_prim_path="/Actuator")

    parse.assert_called_once_with(prim, allow_unsafe_torch_checkpoints=expected_opt_in)


@pytest.mark.parametrize("kind", ["mlp", "lstm"])
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_checkpoint_export_preserves_metadata_and_variable_batches(kind, device):
    """Newton can move exported Lab checkpoints to CUDA and evaluate any environment count."""
    path = make_dummy_mlp_checkpoint() if kind == "mlp" else make_dummy_lstm_checkpoint()
    converted_path = None
    try:
        original = torch.jit.load(path).eval()
        converted_path = resave_checkpoint_with_metadata(path, {"model_type": kind, "torque_scale": 3.0})
        converted, metadata = load_checkpoint(converted_path)
        original, converted = original.to(device), converted.to(device)
        assert metadata["model_type"] == kind
        assert metadata["torque_scale"] == 3.0
        if kind == "mlp":
            assert metadata["input_idx"] == [0, 1, 2]
            assert metadata["vel_scale"] == 0.5
        else:
            assert (metadata["num_layers"], metadata["hidden_size"]) == (1, 4)
        for batch_size in (1, 3, 8):
            if kind == "mlp":
                args = (torch.randn(batch_size, 6, device=device),)
            else:
                hidden = torch.randn(1, batch_size, 4, device=device)
                cell = torch.randn_like(hidden)
                args = (torch.randn(batch_size, 1, 2, device=device), (hidden, cell))
            torch.testing.assert_close(converted(*args), original(*args))
    finally:
        Path(path).unlink()
        if converted_path is not None:
            Path(converted_path).unlink()


def test_onnx_checkpoint_reaches_newton_as_is_with_the_configured_metadata(tmp_path):
    """Newton gets an ONNX checkpoint as it is, with the configured metadata over the file's and its other properties
    kept, or the file itself when the file already holds the configured metadata."""
    onnx_path = make_newton_lstm_checkpoint(str(tmp_path))
    source = onnx.load(onnx_path)
    source.metadata_props.add(key="license", value="BSD-3-Clause")
    onnx.save(source, onnx_path)
    configured = resave_checkpoint_with_metadata(onnx_path, {"model_type": "lstm", "vel_scale": 0.5})
    model = onnx.load(configured)
    Path(configured).unlink()
    assert model.graph == source.graph
    assert {prop.key: prop.value for prop in model.metadata_props}["license"] == "BSD-3-Clause"
    assert {k: schemas_actuators._read_onnx_metadata(model)[k] for k in ("hidden_size", "vel_scale")} == {
        "hidden_size": 4,
        "vel_scale": 0.5,
    }
    assert resave_checkpoint_with_metadata(onnx_path, {"model_type": "lstm"}) == onnx_path


def test_mlp_config_torque_scale_overrides_the_onnx_effort_scale(tmp_path):
    """The configured MLP torque scale is written as the key Newton reads first, so the file's cannot shadow it."""
    path = tmp_path / "mlp.onnx"
    torch.onnx.export(torch.nn.Linear(6, 1), (torch.zeros(1, 6),), str(path), dynamo=False)
    model = onnx.load(str(path))
    model.metadata_props.add(key="metadata", value='{"model_type": "mlp", "effort_scale": 5.0}')
    onnx.save(model, str(path))
    cfg = ActuatorNetMLPCfg(
        joint_names_expr=["mlp"],
        network_file=str(path),
        input_order="pos_vel",
        input_idx=[0, 1, 2],
        pos_scale=1.0,
        vel_scale=1.0,
        torque_scale=2.0,
        saturation_effort=10.0,
    )
    exported = schemas_actuators._exported_model_path(cfg, ["mlp"])["mlp"].path
    assert ActuatorControlNeuralMLP(exported).effort_scale == 2.0
    Path(exported).unlink()


def test_mlp_history_indices_reach_newton_as_isaac_lab_reads_them(tmp_path):
    """A negative MLP history index counts back from the oldest sample on both actuator paths: Newton, which takes only
    non-negative indices, gets the index Isaac Lab's actuator reads, and an index before the oldest sample is rejected
    as Isaac Lab's actuator rejects it."""
    path = tmp_path / "mlp.onnx"
    input_idx = [3, 0, -2, 3]
    num_inputs = 2 * len(input_idx)
    torch.onnx.export(torch.nn.Linear(num_inputs, 1), (torch.zeros(1, num_inputs),), str(path), dynamo=False)
    cfg = ActuatorNetMLPCfg(
        joint_names_expr=["mlp"],
        network_file=str(path),
        input_order="pos_vel",
        input_idx=iter(input_idx),  # any iterable: the hand-off reads it once
        pos_scale=1.0,
        vel_scale=1.0,
        torque_scale=1.0,
        saturation_effort=10.0,
    )
    exported = schemas_actuators._exported_model_path(cfg, ["mlp"])["mlp"].path
    assert ActuatorControlNeuralMLP(exported).input_idx == [3, 0, 2, 3]
    Path(exported).unlink()
    cfg.input_idx = [max(input_idx), -max(input_idx) - 2]
    with pytest.raises(IndexError, match="must be at least"):
        schemas_actuators._exported_model_path(cfg, ["mlp"])


def test_from_usd_groups_by_structure_and_preserves_per_dof_values():
    """Aggregate scalar variants while keeping incompatible shared lookup tables separate."""
    actuators = NewtonActuatorAdapter.from_usd(
        stage=_make_actuator_stage(),
        joint_names=_JOINT_NAMES,
        num_envs=2,
        num_joints=len(_JOINT_NAMES),
        device="cpu",
        articulation_prim_path="/World/Robot",
    ).actuators

    assert len(actuators) == 4

    pd = next(actuator for actuator in actuators if [type(c) for c in actuator.clamping] == [ClampingMaxEffort])
    assert type(pd.control) is ActuatorControlPD
    np.testing.assert_array_equal(pd.indices.numpy(), [0, 1, 6, 7])
    np.testing.assert_allclose(pd.control.kp.numpy(), [11.0, 22.0, 11.0, 22.0])
    np.testing.assert_allclose(pd.control.kd.numpy(), [1.5, 2.5, 1.5, 2.5])
    np.testing.assert_allclose(pd.clamping[0].max_effort.numpy(), [21.0, 32.0, 21.0, 32.0])
    np.testing.assert_array_equal(pd.command_interface.delay_steps.numpy(), [2, 4, 2, 4])
    assert pd.command_interface.buf_depth == 4

    dc = next(actuator for actuator in actuators if [type(c) for c in actuator.clamping] == [ClampingEffortSpeed])
    assert type(dc.control) is ActuatorControlPD
    assert dc.command_interface is None
    np.testing.assert_array_equal(dc.indices.numpy(), [2, 3, 8, 9])
    np.testing.assert_allclose(dc.control.kp.numpy(), [33.0, 44.0, 33.0, 44.0])
    np.testing.assert_allclose(dc.control.kd.numpy(), [3.5, 4.5, 3.5, 4.5])
    np.testing.assert_allclose(dc.clamping[0].saturation_effort.numpy(), [53.0, 64.0, 53.0, 64.0])
    np.testing.assert_allclose(dc.clamping[0].velocity_limit.numpy(), [7.0, 8.0, 7.0, 8.0])
    np.testing.assert_allclose(dc.clamping[0].max_motor_effort.numpy(), [43.0, 54.0, 43.0, 54.0])

    remotized = [
        actuator
        for actuator in actuators
        if any(type(clamping) is ClampingPositionBased for clamping in actuator.clamping)
    ]
    assert len(remotized) == 2
    assert {tuple(actuator.indices.numpy()) for actuator in remotized} == {(4, 10), (5, 11)}
    assert all(not any(type(clamping) is ClampingMaxEffort for clamping in actuator.clamping) for actuator in remotized)
    assert {
        tuple(next(c for c in actuator.clamping if type(c) is ClampingPositionBased).lookup_efforts.numpy())
        for actuator in remotized
    } == {(10.0, 20.0), (11.0, 21.0)}


def test_is_stateful_only_with_delay_state():
    """Report the adapter as stateful when an actuator keeps a delay buffer, and stateless otherwise."""
    stateless_stage = _make_robot_stage()
    author_actuator_prims(
        stateless_stage,
        "/World/Robot",
        {
            "dc": DCMotorCfg(
                joint_names_expr=[".*"],
                stiffness=1.0,
                damping=0.1,
                actuator_effort_limit=2.0,
                actuator_velocity_limit=3.0,
                saturation_effort=4.0,
            )
        },
    )
    for stage, expected in ((_make_actuator_stage(), True), (stateless_stage, False)):
        adapter = NewtonActuatorAdapter.from_usd(
            stage=stage,
            joint_names=_JOINT_NAMES,
            num_envs=2,
            num_joints=len(_JOINT_NAMES),
            device="cpu",
            articulation_prim_path="/World/Robot",
        )
        assert adapter.is_stateful is expected


def test_schema_authoring_matches_lab_effort_limit_resolution():
    """New actuator prims match the Lab path's authored fallback and partial-map limits; a zero delay authors none."""
    stage = _make_robot_stage()
    for joint_name, authored_limit in zip(("pd_a", "pd_b", "dc_a", "dc_b"), (71.0, 72.0, 73.0, 74.0), strict=True):
        joint_prim = stage.GetPrimAtPath(f"/World/Robot/{joint_name}")
        UsdPhysics.DriveAPI.Apply(joint_prim, "angular").CreateMaxForceAttr(authored_limit)
    cfgs = {
        "mapped": DelayedPDActuatorCfg(
            joint_names_expr=["pd_.*"], stiffness=1.0, damping=0.0, actuator_effort_limit={"pd_a": 5.0}, max_delay=0
        ),
        "fallback": DelayedPDActuatorCfg(joint_names_expr=["dc_.*"], stiffness=1.0, damping=0.0, max_delay=0),
    }

    author_actuator_prims(stage, "/World/Robot", cfgs)

    for joint_name, limit in {"pd_a": 5.0, "pd_b": 0.0, "dc_a": 73.0, "dc_b": 74.0}.items():
        assert _parsed_actuator(stage, joint_name).component_specs == [(ClampingMaxEffort, {"max_effort": limit})]


def test_configuration_overrides_only_the_values_it_sets(tmp_path, caplog):
    """Unset values keep the asset's actuator, and the config type keeps, swaps, or removes its components."""
    asset = _make_actuator_stage()
    remote_a = asset.GetPrimAtPath("/World/Robot/remote_a_remote_a_actuator")
    remote_a.AddAppliedSchema("NewtonMaxEffortClampingAPI")
    remote_a.CreateAttribute("newton:maxEffort", Sdf.ValueTypeNames.Float).Set(65.0)
    pd_b = asset.GetPrimAtPath("/World/Robot/pd_b_pd_b_actuator")
    pd_b.RemoveAppliedSchema("NewtonMaxEffortClampingAPI")
    pd_b.RemoveProperty("newton:maxEffort")
    # Callback-backed fields keep the asset's lookup table and trusted local checkpoints too.
    UsdPhysics.RevoluteJoint.Define(asset, "/World/Robot/remote_keep")
    layer = asset.GetRootLayer()
    Sdf.CopySpec(layer, "/World/Robot/remote_b_remote_b_actuator", layer, "/World/Robot/remote_keep_actuator")
    asset.GetPrimAtPath("/World/Robot/remote_keep_actuator").GetRelationship("newton:targets").SetTargets(
        ["/World/Robot/remote_keep"]
    )
    checkpoint = tmp_path / "mlp.pt2"
    original = make_dummy_mlp_checkpoint()
    try:
        Path(resave_checkpoint_with_metadata(original, {"model_type": "mlp"})).replace(checkpoint)
    finally:
        Path(original).unlink()
    joint = UsdPhysics.RevoluteJoint.Define(asset, "/World/Robot/mlp")
    prim = asset.DefinePrim("/World/Robot/mlp_actuator", "NewtonActuator")
    prim.AddAppliedSchema("NewtonNeuralControlAPI")
    prim.AddAppliedSchema("NewtonDCMotorClampingAPI")
    prim.CreateRelationship("newton:targets").SetTargets([joint.GetPath()])
    prim.CreateAttribute("newton:modelPath", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(checkpoint)))
    prim.CreateAttribute("newton:saturationEffort", Sdf.ValueTypeNames.Float).Set(20.0)
    stage = _make_asset_stage(tmp_path, asset)
    asset_layer = Sdf.Layer.FindOrOpen(str(tmp_path / "robot.usda"))
    asset_opinions = asset_layer.ExportToString()
    # Cover a removed value in the edit target as well as ones inherited from the asset.
    stage.GetPrimAtPath("/World/Robot/dc_a_dc_a_actuator").GetAttribute("newton:velocityLimit").Set(3.0)
    # A component the asset lacks takes its joint's drive limit; a kept clamp keeps the asset's limit.
    for index, joint_name in enumerate(_JOINT_NAMES):
        joint_prim = stage.GetPrimAtPath(f"/World/Robot/{joint_name}")
        UsdPhysics.DriveAPI.Apply(joint_prim, "angular").CreateMaxForceAttr(80.0 + index)
    cfgs = {
        # Mappings that do not match pd_b keep its asset gain and give its added clamp the drive limit, not zero.
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=["pd_.*"], stiffness={"pd_a": 99.0}, damping=None, actuator_effort_limit={"pd_a": 5.0}
        ),
        # IdealPD swaps the asset's DC clamp for a max-effort clamp.
        "dc_a": IdealPDActuatorCfg(joint_names_expr=["dc_a"], stiffness=None, damping=None),
        # A DC motor without a saturation effort keeps the asset's motor curve.
        "dc_b": DCMotorCfg(joint_names_expr=["dc_b"], stiffness=1.0, damping=None),
        # A DC motor models no max-effort clamp, lookup table or delay, so all three are removed.
        "remote_a": DCMotorCfg(joint_names_expr=["remote_a"], stiffness=None, damping=None, saturation_effort=5.0),
        # A zero delay removes the asset's delay.
        "remote_b": DelayedPDActuatorCfg(joint_names_expr=["remote_b"], stiffness=None, damping=None, max_delay=0),
        "remote_keep": RemotizedPDActuatorCfg(joint_names_expr=["remote_keep"], stiffness=99.0, damping=None),
        "mlp": ActuatorNetMLPCfg(joint_names_expr=["mlp"], actuator_effort_limit=0.5),
    }
    with caplog.at_level(logging.WARNING):
        author_actuator_prims(stage, "/World/Robot", cfgs)
    # A warning names each joint whose asset components the config type does not model.
    assert {name for name in _JOINT_NAMES if f"of joint '{name}'" in caplog.text} == {"dc_a", "remote_a", "remote_b"}
    # Authoring again overrides the same prims, so the stage does not change.
    authored = stage.GetRootLayer().ExportToString()
    author_actuator_prims(stage, "/World/Robot", cfgs)
    assert stage.GetRootLayer().ExportToString() == authored

    dc_b_curve = {"saturation_effort": 64.0, "velocity_limit": 8.0, "max_motor_effort": 54.0}
    expected = {
        "pd_a": (
            {"kp": 99.0, "kd": 1.5},
            {ClampingMaxEffort: {"max_effort": 5.0}, CommandInterfaceDelay: {"delay_steps": 2}},
        ),
        "pd_b": (
            {"kp": 22.0, "kd": 2.5},
            {ClampingMaxEffort: {"max_effort": 81.0}, CommandInterfaceDelay: {"delay_steps": 4}},
        ),
        "dc_a": ({"kp": 33.0, "kd": 3.5}, {ClampingMaxEffort: {"max_effort": 82.0}}),
        "dc_b": ({"kp": 1.0, "kd": 4.5}, {ClampingEffortSpeed: dc_b_curve}),
        "remote_a": (
            {"kp": 55.0, "kd": 5.5},
            {ClampingEffortSpeed: {"saturation_effort": 5.0, "max_motor_effort": 84.0}},
        ),
        "remote_b": ({"kp": 55.0, "kd": 5.5}, {ClampingMaxEffort: {"max_effort": 85.0}}),
        "remote_keep": (
            {"kp": 99.0, "kd": 5.5},
            {
                ClampingPositionBased: {"lookup_positions": [-1.0, 1.0], "lookup_efforts": [11.0, 21.0]},
                CommandInterfaceDelay: {"delay_steps": 1},
            },
        ),
        "mlp": (
            {"model_path": str(checkpoint)},
            {ClampingEffortSpeed: {"saturation_effort": 20.0, "max_motor_effort": 0.5}},
        ),
    }
    for joint_name, (drive, components) in expected.items():
        actuator = _parsed_actuator(stage, joint_name)
        assert (actuator.control_kwargs, dict(actuator.component_specs)) == (drive, components), joint_name

    # Re-adding the DC clamp must not resurrect values from before its removal.
    stage.GetPrimAtPath("/World/Robot/dc_a").GetAttribute("drive:angular:physics:maxForce").Block()
    author_actuator_prims(
        stage,
        "/World/Robot",
        {"dc_a": DCMotorCfg(joint_names_expr=["dc_a"], stiffness=None, damping=None, saturation_effort=20.0)},
    )
    assert _parsed_actuator(stage, "dc_a").component_specs == [(ClampingEffortSpeed, {"saturation_effort": 20.0})]
    assert asset_layer.ExportToString() == asset_opinions


def test_actuators_without_a_matching_drive_are_replaced(tmp_path, caplog):
    """Another drive, several actuators on one joint, or an unknown schema fall back to a new prim with defaults."""
    asset = _make_actuator_stage()
    pid = asset.GetPrimAtPath("/World/Robot/pd_a_pd_a_actuator")
    pid.RemoveAppliedSchema("NewtonPDControlAPI")
    pid.AddAppliedSchema("NewtonPIDControlAPI")
    asset.GetPrimAtPath("/World/Robot/dc_a_dc_a_actuator").AddAppliedSchema("NewtonUnknownAPI")
    layer = asset.GetRootLayer()
    Sdf.CopySpec(layer, "/World/Robot/pd_b_pd_b_actuator", layer, "/World/Robot/pd_b_copy")
    # Newton drives only an actuator's first target, so dc_b's actuator is not a third pd_b actuator.
    asset.GetPrimAtPath("/World/Robot/dc_b_dc_b_actuator").GetRelationship("newton:targets").AddTarget(
        "/World/Robot/pd_b"
    )
    stage = _make_asset_stage(tmp_path, asset)
    cfg = IdealPDActuatorCfg(joint_names_expr=["pd_.*", "dc_a"], stiffness=7.0, damping=None)

    # The group name makes pd_a's new prim path that of the replaced asset prim.
    with caplog.at_level(logging.WARNING):
        author_actuator_prims(stage, "/World/Robot", {"pd_a": cfg})

    for joint_name in ("pd_a", "pd_b", "dc_a"):
        actuator = _parsed_actuator(stage, joint_name)
        assert actuator.control_class is ActuatorControlPD
        assert actuator.control_kwargs == {"kp": 7.0, "kd": 0.0}
        assert actuator.component_specs == []
    for path in ("pd_a_pd_a_actuator", "pd_b_pd_b_actuator", "pd_b_copy", "dc_a_dc_a_actuator"):
        assert not stage.GetPrimAtPath(f"/World/Robot/{path}").IsActive()
    assert all(f"joint '{name}'" in caplog.text for name in ("pd_a", "pd_b", "dc_a"))
    # Joints no config covers keep their USD actuators.
    assert _parsed_actuator(stage, "dc_b").control_kwargs == {"kp": 44.0, "kd": 4.5}


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        (
            {
                "unsupported": ActuatorBaseCfg(
                    class_type=DCMotor, joint_names_expr=["pd_a"], stiffness=0.0, damping=0.0
                ),
                "custom_dc": DCMotorCfg(
                    class_type=f"{__name__}:MisleadingImplicitActuatorDCMotor",
                    joint_names_expr=["pd_a"],
                    stiffness=0.0,
                    damping=0.0,
                    saturation_effort=1.0,
                ),
            },
            r"'unsupported' \(ActuatorBaseCfg\), 'custom_dc' \(DCMotorCfg\).*use_newton_actuators",
        ),
        (
            {
                "group": DelayedPDActuatorCfg(
                    joint_names_expr=["pd_.*"], stiffness=1.0, damping=0.0, actuator_effort_limit={"missing_joint": 5.0}
                )
            },
            "missing_joint",
        ),
        (
            {"group": DCMotorCfg(joint_names_expr=["pd_a"], stiffness=1.0, damping=1.0)},
            "saturation_effort.*pd_a",
        ),
        (
            {"group": ActuatorNetMLPCfg(joint_names_expr=["pd_a"], network_file="unused.pt")},
            "network_file.*input_order",
        ),
    ],
    ids=[
        "unsupported_cfgs",
        "unmatched_effort_limit",
        "added_clamp_without_saturation",
        "incomplete_mlp_metadata",
    ],
)
def test_rejected_config_raises_before_editing_the_joint(groups, match):
    """A config Newton cannot author, or one that leaves a required value unset, raises before it edits the joint."""
    stage = _make_actuator_stage()
    before = stage.GetRootLayer().ExportToString()

    with pytest.raises(ValueError, match=match):
        author_actuator_prims(stage, "/World/Robot", groups)

    assert stage.GetRootLayer().ExportToString() == before


def test_schema_authoring_accepts_supported_public_actuator_alias():
    """Accept a public import path that resolves to a supported actuator class."""
    stage = _make_robot_stage()
    cfg = DCMotorCfg(
        class_type="isaaclab.actuators:DCMotor",
        joint_names_expr=["pd_a"],
        stiffness=1.0,
        damping=0.1,
        actuator_effort_limit=2.0,
        actuator_velocity_limit=3.0,
        saturation_effort=4.0,
    )

    author_actuator_prims(stage, "/World/Robot", {"public_alias": cfg})

    assert stage.GetPrimAtPath("/World/Robot/public_alias_pd_a_actuator").IsValid()


def test_define_actuator_properties_authors_every_spawned_articulation(monkeypatch):
    """A multi-asset spawner creates one articulation per match, and each needs its own actuator prims."""
    stage = Usd.Stage.CreateInMemory()
    robot_paths = [f"/World/envs/env_{index}/Robot" for index in range(3)]
    for robot_path in robot_paths:
        UsdGeom.Xform.Define(stage, robot_path)
        body = UsdGeom.Xform.Define(stage, f"{robot_path}/body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{robot_path}/pd_a")
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
    monkeypatch.setattr(
        SimulationContext,
        "from_stage",
        staticmethod(lambda stage=None: SimpleNamespace(cfg=SimpleNamespace(use_newton_actuators=True))),
    )
    cfg = DelayedPDActuatorCfg(
        joint_names_expr=["pd_a"], stiffness=11.0, damping=1.5, actuator_effort_limit=21.0, max_delay=2
    )

    define_actuator_properties(r"/World/envs/env_.*/Robot", {"pd": cfg}, stage=stage)

    for robot_path in robot_paths:
        actuators = [prim for prim in stage.Traverse() if prim.GetTypeName() == "NewtonActuator"]
        assert any(str(prim.GetPath()).startswith(robot_path + "/") for prim in actuators), robot_path


# ---------------------------------------------------------------------------
# CUDA-graph handling of the host-side PhysX actuator runtime
# ---------------------------------------------------------------------------


def _runtime() -> PhysxActuatorRuntime:
    """Create a runtime for a CUDA articulation with a mocked logger."""
    return PhysxActuatorRuntime(SimpleNamespace(device="cuda:0"), logger=Mock())


def _failing_capture(fail_at: int) -> type:
    """Return a ``wp.ScopedCapture`` double whose capture number ``fail_at`` (0-based) raises on entry."""

    class _Capture:
        count = 0

        def __init__(self, *args, **kwargs) -> None:
            self.index = type(self).count
            type(self).count += 1
            self.graph = object()

        def __enter__(self):
            if self.index >= fail_at:
                raise RuntimeError("capture unavailable")
            return self

        def __exit__(self, *exc_info) -> bool:
            return False

    return _Capture


def test_graph_capture_failure_restores_adapter_state_and_falls_back_to_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed second capture discards the graphs and restores the state swapped by the first capture."""
    state_a, state_b = object(), object()
    runtime = _runtime()
    runtime.adapter = SimpleNamespace(_states_a=state_a, _states_b=state_b)

    def _swap_adapter_state(*args, **kwargs) -> None:
        runtime.adapter._states_a, runtime.adapter._states_b = runtime.adapter._states_b, runtime.adapter._states_a

    monkeypatch.setattr(wp, "ScopedCapture", _failing_capture(fail_at=1))
    monkeypatch.setattr(runtime, "_run_native_actuator_kernels", _swap_adapter_state)

    runtime._capture_native_actuator_graphs(SimpleNamespace(), 0.01)

    assert runtime.native_actuator_graphs == ()
    assert runtime.adapter._states_a is state_a
    assert runtime.adapter._states_b is state_b
    runtime._logger.warning.assert_called_once()


def test_compute_runs_eagerly_after_graph_capture_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A graphable adapter whose capture fails still computes the current command eagerly."""
    capture = _failing_capture(fail_at=0)
    runtime = _runtime()
    runtime.adapter = SimpleNamespace(is_stateful=False, is_all_graphable=True, _states_a=object(), _states_b=object())
    eager_compute = Mock()
    monkeypatch.setattr(wp, "get_device", lambda device: SimpleNamespace(is_cuda=True, is_capturing=False))
    monkeypatch.setattr(wp, "ScopedCapture", capture)
    monkeypatch.setattr(runtime, "_run_native_actuator_kernels", eager_compute)
    collection = SimpleNamespace()

    runtime.compute(collection, 0.01)
    runtime.compute(collection, 0.01)

    # The failed capture is not retried, and every step falls back to the eager kernels.
    assert capture.count == 1
    assert runtime.native_actuator_graphs == ()
    assert eager_compute.call_count == 2
    eager_compute.assert_called_with(collection, 0.01)


def test_stateful_actuator_rejects_outer_cuda_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stateful adapters cannot safely mutate their buffers inside an outer CUDA capture."""
    runtime = _runtime()
    runtime.adapter = SimpleNamespace(is_stateful=True)
    monkeypatch.setattr(wp, "get_device", lambda device: SimpleNamespace(is_cuda=True, is_capturing=True))

    with pytest.raises(RuntimeError, match="stateful Newton actuators cannot run inside an outer CUDA graph capture"):
        runtime.compute(SimpleNamespace(), 0.01)


@pytest.mark.parametrize("device", test_devices())
def test_masked_reset_resets_only_selected_env_states(device):
    """A mask reset clears the delay state of the masked environments in both state buffers and keeps the rest."""
    adapter = NewtonActuatorAdapter.from_usd(
        stage=_make_actuator_stage(),
        joint_names=_JOINT_NAMES,
        num_envs=3,
        num_joints=len(_JOINT_NAMES),
        device=device,
        articulation_prim_path="/World/Robot",
    )
    states = [
        state.command_interface_state
        for state in (*adapter._states_a, *adapter._states_b)
        if state is not None and isinstance(state.command_interface_state, CommandInterfaceDelay.State)
    ]
    assert states
    for state in states:
        state.num_pushes.fill_(5)
    env_mask = torch.tensor([True, False, True], device=device)

    adapter.reset(env_mask=wp.from_torch(env_mask, dtype=wp.bool))

    for actuator, pair in zip(adapter.actuators, zip(adapter._states_a, adapter._states_b)):
        envs = torch.as_tensor(actuator.indices.numpy().astype(np.int64), device=device) // len(_JOINT_NAMES)
        expected = torch.where(env_mask[envs], 0, 5).to(torch.int32)
        for state in pair:
            if state is not None and isinstance(state.command_interface_state, CommandInterfaceDelay.State):
                torch.testing.assert_close(wp.to_torch(state.command_interface_state.num_pushes), expected)


def test_custom_native_layout_preserves_stock_defaults_and_constructs_its_drive(monkeypatch):
    """Reuse stock fields while preserving asset values, fallback limits, and custom-drive construction."""
    from newton._src.actuators import usd_parser
    from newton.actuators import ComponentKind, register_actuator_component

    from isaaclab.actuators import IdealPDActuator

    monkeypatch.setattr(usd_parser, "_SCHEMA_REGISTRY", dict(usd_parser._SCHEMA_REGISTRY))

    class CustomDrive(ActuatorControlPD):
        @classmethod
        def resolve_arguments(cls, args):
            values = super().resolve_arguments(args)
            values["kp"] *= 2
            return values

    class CustomActuator(IdealPDActuator):
        pass

    class CustomCfg(DelayedPDActuatorCfg):
        def get_native_actuator_layout(self):
            return replace(
                super().get_native_actuator_layout().with_drive("TestCustomDriveAPI"), actuator_class=CustomActuator
            )

    register_actuator_component("TestCustomDriveAPI", CustomDrive, ComponentKind.CONTROL)
    stage = _make_actuator_stage()
    prim = stage.GetPrimAtPath("/World/Robot/pd_a_pd_a_actuator")
    prim.RemoveAppliedSchema("NewtonPDControlAPI")
    prim.AddAppliedSchema("TestCustomDriveAPI")
    UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath("/World/Robot/pd_b"), "angular").CreateMaxForceAttr(22.0)
    stage.GetPrimAtPath("/World/Robot/pd_b_pd_b_actuator").SetActive(False)
    cfg = CustomCfg(class_type=CustomActuator, joint_names_expr=["pd_.*"], stiffness=None, damping=None, max_delay=0)
    author_actuator_prims(stage, "/World/Robot", {"custom": cfg})
    assert prim.IsActive()
    assert prim.GetAttribute("newton:kp").Get() == 11.0
    assert prim.GetAttribute("newton:maxEffort").Get() == 21.0
    assert "NewtonActuatorDelayAPI" not in prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    assert prim.GetAttribute("newton:delaySteps").Get() is None
    assert _parsed_actuator(stage, "pd_b").component_specs == [(ClampingMaxEffort, {"max_effort": 22.0})]
    [actuator] = NewtonActuatorAdapter.from_usd(stage, ["pd_a"], 2, 1, "cpu", "/World/Robot").actuators
    assert type(actuator.control) is CustomDrive
    np.testing.assert_allclose(actuator.control.kp.numpy(), [22.0, 22.0])


@pytest.mark.parametrize("component", ["custom_delay", "multiple_delays"])
def test_from_usd_rejects_components_the_physx_adapter_cannot_execute(monkeypatch, component):
    """Reject unsupported components before the PhysX adapter can silently discard their behavior."""
    from newton._src.actuators import usd_parser
    from newton.actuators import ComponentKind, register_actuator_component

    monkeypatch.setattr(usd_parser, "_SCHEMA_REGISTRY", dict(usd_parser._SCHEMA_REGISTRY))

    class CustomDelay(CommandInterfaceDelay):
        pass

    stage = _make_actuator_stage()
    prim = stage.GetPrimAtPath("/World/Robot/pd_a_pd_a_actuator")
    # The stage already authors one stock delay on this prim.
    delay_class = CustomDelay if component == "custom_delay" else CommandInterfaceDelay
    register_actuator_component("TestUnsupportedAdapterAPI", delay_class, ComponentKind.COMMAND_INTERFACE)
    prim.AddAppliedSchema("TestUnsupportedAdapterAPI")
    unsupported = "CustomDelay" if component == "custom_delay" else "multiple delay components"
    with pytest.raises(NotImplementedError, match=unsupported) as error:
        NewtonActuatorAdapter.from_usd(stage, ["pd_a"], 1, 1, "cpu", "/World/Robot")
    assert "PhysX/OVPhysX" in str(error.value)
    assert str(prim.GetPath()) in str(error.value)


@pytest.mark.parametrize(
    "schema, attribute", [("PhysicsMassAPI", "physics:mass"), ("TestOpaqueRemovalAPI", "newton:customLimit")]
)
def test_removed_component_uses_usd_ownership_or_replaces_the_prim(monkeypatch, tmp_path, caplog, schema, attribute):
    """Block removed schema properties across asset layers, or replace a prim whose ownership is unknown."""
    from newton._src.actuators import usd_parser
    from newton.actuators import ComponentKind, register_actuator_component

    monkeypatch.setattr(usd_parser, "_SCHEMA_REGISTRY", dict(usd_parser._SCHEMA_REGISTRY))
    # Exercise real property metadata without a test-only USD plugin.
    register_actuator_component(schema, ClampingMaxEffort, ComponentKind.CLAMPING)
    asset = _make_actuator_stage()
    prim = asset.GetPrimAtPath("/World/Robot/pd_a_pd_a_actuator")
    prim.AddAppliedSchema(schema)
    prim.CreateAttribute(attribute, Sdf.ValueTypeNames.Float).Set(3.0)
    stage = _make_asset_stage(tmp_path, asset)
    config = {"custom": IdealPDActuatorCfg(joint_names_expr=["pd_a"], stiffness=None, damping=None)}
    with caplog.at_level(logging.WARNING):
        author_actuator_prims(stage, "/World/Robot", config)
    result = stage.GetPrimAtPath(prim.GetPath())
    if schema == "TestOpaqueRemovalAPI":
        assert not result.IsActive()
        assert "needs their USD schema definitions" in caplog.text
        assert _parsed_actuator(stage, "pd_a").control_kwargs["kp"] == 0.0
    else:
        assert result.GetAttribute(attribute).Get() is None
        assert result.GetAttribute("newton:kp").Get() == 11.0
        assert schema not in result.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    assert prim.GetAttribute(attribute).Get() == 3.0


def test_layout_opt_out_and_unregistered_schemas_are_rejected_before_authoring():
    """A None layout opts out of native execution, and a layout naming an unregistered drive never reaches USD."""

    class OptOutCfg(IdealPDActuatorCfg):
        def get_native_actuator_layout(self):
            return None

    class UnregisteredDriveCfg(IdealPDActuatorCfg):
        def get_native_actuator_layout(self):
            return super().get_native_actuator_layout().with_drive("TestUnregisteredDriveAPI")

    stage = _make_robot_stage()
    before = stage.GetRootLayer().ExportToString()
    for cfg_class, match in ((OptOutCfg, "does not support"), (UnregisteredDriveCfg, "TestUnregisteredDriveAPI")):
        cfg = cfg_class(joint_names_expr=["pd_a"], stiffness=1.0, damping=0.1)
        with pytest.raises(ValueError, match=match):
            author_actuator_prims(stage, "/World/Robot", {"custom": cfg})
    assert stage.GetRootLayer().ExportToString() == before
