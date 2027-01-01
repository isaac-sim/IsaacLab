# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend-agnostic helpers for Lab-vs-Newton actuator equivalence tests.

Shared between the Newton-backend and PhysX-backend actuator test twins:

* the actuator configuration dictionaries under test (ANYmal-C leg groups
  plus the cartpole explicit group),
* :class:`EquivalenceAssertionsMixin` with the trajectory/telemetry
  ``test_*_match`` oracles,
* dummy TorchScript checkpoint factories for the neural actuator tests,
* mock scene/env plumbing for driving ``randomize_actuator_gains``.

This module must stay free of backend packages (``isaaclab_newton``,
``isaaclab_ov``) and of ``isaaclab_assets``; everything backend-specific
is injected by the twin test files through subclass hooks.
"""

import json
import tempfile

import torch

from ...actuators import DCMotorCfg, DelayedPDActuatorCfg, IdealPDActuatorCfg, ImplicitActuatorCfg
from ...managers import EventTermCfg, SceneEntityCfg, finalize_scene_entities

# ---------------------------------------------------------------------------
# Actuator configurations under test
# ---------------------------------------------------------------------------

IDEAL_PD_ACTUATORS = {
    "legs": IdealPDActuatorCfg(
        joint_names_expr=[".*HAA", ".*HFE", ".*KFE"],
        stiffness=40.0,
        damping=5.0,
        actuator_effort_limit=80.0,
    ),
}

MIXED_ACTUATORS = {
    "hips": IdealPDActuatorCfg(
        joint_names_expr=[".*HAA"],
        stiffness=40.0,
        damping=5.0,
        actuator_effort_limit=80.0,
    ),
    "knees": DCMotorCfg(
        joint_names_expr=[".*HFE", ".*KFE"],
        saturation_effort=120.0,
        actuator_effort_limit=80.0,
        actuator_velocity_limit=7.5,
        stiffness={".*": 40.0},
        damping={".*": 5.0},
    ),
}

MIXED_WITH_IMPLICIT_ACTUATORS = {
    "hips": ImplicitActuatorCfg(
        joint_names_expr=[".*HAA"],
        stiffness=40.0,
        damping=5.0,
    ),
    "thighs": IdealPDActuatorCfg(
        joint_names_expr=[".*HFE"],
        stiffness=40.0,
        damping=5.0,
        actuator_effort_limit=80.0,
    ),
    "knees": DCMotorCfg(
        joint_names_expr=[".*KFE"],
        saturation_effort=120.0,
        actuator_effort_limit=80.0,
        actuator_velocity_limit=7.5,
        stiffness=40.0,
        damping=5.0,
    ),
}

DELAYED_PD_ACTUATORS = {
    "legs": DelayedPDActuatorCfg(
        joint_names_expr=[".*HAA", ".*HFE", ".*KFE"],
        stiffness=40.0,
        damping=5.0,
        actuator_effort_limit=80.0,
        min_delay=2,
        max_delay=4,
    ),
}

IMPLICIT_ONLY_ACTUATORS = {
    "legs": ImplicitActuatorCfg(
        joint_names_expr=[".*HAA", ".*HFE", ".*KFE"],
        stiffness=40.0,
        damping=5.0,
    ),
}

CARTPOLE_EXPLICIT_ACTUATORS = {
    "all_joints": IdealPDActuatorCfg(
        joint_names_expr=["slider_to_cart", "cart_to_pole"],
        stiffness=10.0,
        damping=1.0,
        actuator_effort_limit=100.0,
    ),
}

# ---------------------------------------------------------------------------
# Equivalence assertions
# ---------------------------------------------------------------------------


class EquivalenceAssertionsMixin:
    """Trajectory/telemetry oracles shared by the Lab-vs-Newton equivalence bases.

    Mixed into each twin's ``_EquivalenceTestBase`` (alongside
    ``unittest.TestCase``). The twin's ``setUpClass`` must populate
    ``cls.lab_result`` and ``cls.newton_result`` with the dictionaries
    returned by its backend-specific simulation runner.
    """

    pos_atol: float = 2e-3
    pos_rtol: float = 1e-3
    vel_atol: float = 1e-2
    vel_rtol: float = 1e-2
    torque_atol: float = 1e-3
    torque_rtol: float = 1e-3

    def test_joint_positions_match(self):
        for step_i, (lab, newton) in enumerate(zip(self.lab_result["joint_pos"], self.newton_result["joint_pos"])):
            torch.testing.assert_close(
                lab,
                newton,
                atol=self.pos_atol,
                rtol=self.pos_rtol,
                msg=f"Joint positions diverged at step {step_i}",
            )

    def test_joint_velocities_match(self):
        for step_i, (lab, newton) in enumerate(zip(self.lab_result["joint_vel"], self.newton_result["joint_vel"])):
            torch.testing.assert_close(
                lab,
                newton,
                atol=self.vel_atol,
                rtol=self.vel_rtol,
                msg=f"Joint velocities diverged at step {step_i}",
            )

    def test_applied_effort_match(self):
        for step_i, (lab, newton) in enumerate(
            zip(self.lab_result["applied_effort"], self.newton_result["applied_effort"])
        ):
            torch.testing.assert_close(
                lab,
                newton,
                atol=self.torque_atol,
                rtol=self.torque_rtol,
                msg=f"applied_effort diverged at step {step_i}",
            )

    def test_computed_effort_match(self):
        for step_i, (lab, newton) in enumerate(
            zip(self.lab_result["computed_effort"], self.newton_result["computed_effort"])
        ):
            torch.testing.assert_close(
                lab,
                newton,
                atol=self.torque_atol,
                rtol=self.torque_rtol,
                msg=f"computed_effort diverged at step {step_i}",
            )


# ---------------------------------------------------------------------------
# Neural network actuator checkpoints
# ---------------------------------------------------------------------------


def make_dummy_mlp_checkpoint(device: str = "cpu") -> str:
    """Create a minimal TorchScript MLP checkpoint with metadata.

    The network accepts 6 inputs (3 history steps x 2 features per step
    in pos_vel order) and outputs 1 effort.
    """
    torch.manual_seed(42)
    net = (
        torch.nn.Sequential(
            torch.nn.Linear(6, 8),
            torch.nn.ELU(),
            torch.nn.Linear(8, 1),
        )
        .to(device)
        .eval()
    )
    scripted = torch.jit.script(net)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = tmp.name
    extra = {
        "metadata.json": json.dumps(
            {
                "model_type": "mlp",
                "input_order": "pos_vel",
                "input_idx": [0, 1, 2],
                "pos_scale": 1.0,
                "vel_scale": 0.5,
                "torque_scale": 2.0,
            }
        )
    }
    torch.jit.save(scripted, tmp_path, _extra_files=extra)
    return tmp_path


class DummyLSTM(torch.nn.Module):
    """Minimal LSTM network for actuator testing."""

    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=2, hidden_size=4, num_layers=1, batch_first=True)
        self.fc = torch.nn.Linear(4, 1)

    def forward(
        self,
        x: torch.Tensor,
        hc: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        out, hc_new = self.lstm(x, hc)
        # one time step per call; squeezing it exports to an operator Warp-NN runs (indexing exports to Gather)
        return self.fc(out.squeeze(1)), hc_new


def make_dummy_lstm_checkpoint(device: str = "cpu") -> str:
    """Create a minimal TorchScript LSTM checkpoint with metadata."""
    torch.manual_seed(42)
    net = DummyLSTM().to(device).eval()
    scripted = torch.jit.script(net)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = tmp.name
    extra = {"metadata.json": json.dumps({"model_type": "lstm"})}
    torch.jit.save(scripted, tmp_path, _extra_files=extra)
    return tmp_path


class NewtonLayoutLSTM(torch.nn.Module):
    """An LSTM shaped like the ANYdrive network, in the graph Newton's LSTM drive runs: time-major input
    ``(1, batch, 2)``, effort ``(batch, 1)``, and its input and output scales inside the graph."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=2, hidden_size=4, num_layers=2)
        self.linear = torch.nn.Linear(4, 1)
        self.register_buffer("in_scale", torch.tensor([[[2.0, 0.25]]]))
        self.register_buffer("out_scale", torch.tensor([20.0]))

    def forward(
        self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y, (h, c) = self.lstm(self.in_scale * x, (h, c))
        return self.out_scale * self.linear(y.squeeze(0)), h, c


def make_newton_lstm_checkpoint(directory: str) -> str:
    """Save a scaled two-layer LSTM network as an ONNX model in Newton's neural-drive layout.

    The model takes the time-major input, hidden and cell states that Newton's LSTM drive passes, keeps its scales in
    its graph and the graph names of Isaac Lab's LSTM actuator, and its metadata gives Newton those names and the state
    size, as Newton documents its ONNX LSTM checkpoints.

    Args:
        directory: Directory to write ``lstm.onnx`` to.

    Returns:
        The ONNX path.
    """
    import onnx  # noqa: PLC0415

    torch.manual_seed(0)
    onnx_path = f"{directory}/lstm.onnx"
    state = torch.zeros(2, 2, 4)
    names = {"input_name": "input", "hidden_in_name": "h0", "cell_in_name": "c0"}
    names |= {"output_name": "torque", "hidden_out_name": "h1", "cell_out_name": "c1"}
    torch.onnx.export(
        NewtonLayoutLSTM().eval(),
        (torch.zeros(1, 2, 2), state, state),
        onnx_path,
        input_names=["input", "h0", "c0"],
        output_names=["torque", "h1", "c1"],
        dynamic_axes={
            "input": {1: "b"},
            "h0": {1: "b"},
            "c0": {1: "b"},
            "torque": {0: "b"},
            "h1": {1: "b"},
            "c1": {1: "b"},
        },
        dynamo=False,
    )
    model = onnx.load(onnx_path)
    metadata = {"model_type": "lstm", "num_layers": 2, "hidden_size": 4} | names
    onnx.helper.set_model_props(model, {"metadata": json.dumps(metadata)})
    onnx.save(model, onnx_path)
    return onnx_path


# ---------------------------------------------------------------------------
# Domain randomization mocks
# ---------------------------------------------------------------------------


class MockScene:
    """Minimal stand-in for ``InteractiveScene`` accepted by ``ManagerTermBase``."""

    def __init__(self, assets: dict, num_envs: int):
        self._assets = assets
        self.num_envs = num_envs

    def __getitem__(self, name: str):
        return self._assets[name]


class MockEnv:
    """Minimal stand-in for ``ManagerBasedEnv`` for invoking DR terms.

    ``randomize_actuator_gains`` only reads ``env.scene[name]`` and
    ``env.scene.num_envs`` (plus ``env.num_envs`` / ``env.device`` from the
    ``ManagerTermBase`` properties). No simulator access is needed because
    the DR term reaches the actuator adapter through the articulation.
    """

    def __init__(self, assets: dict, num_envs: int, device: str):
        self.scene = MockScene(assets, num_envs)
        self.num_envs = num_envs
        self.device = device


def build_dr_term(env, asset_name, joint_ids=None):
    """Build a ``randomize_actuator_gains`` event term bound to ``asset_name``."""
    from ...envs.mdp.events import randomize_actuator_gains  # noqa: PLC0415

    asset_cfg = SceneEntityCfg(asset_name)
    if joint_ids is not None:
        asset_cfg.joint_ids = joint_ids
    cfg = EventTermCfg(
        func=randomize_actuator_gains,
        params={
            "asset_cfg": asset_cfg,
            "stiffness_distribution_params": (100.0, 100.0),
            "damping_distribution_params": (5.0, 5.0),
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    term = randomize_actuator_gains(cfg, env)
    # term configs copy their params; finalize the term's selection as managers do after construction
    asset_cfg = cfg.params["asset_cfg"]
    finalize_scene_entities([asset_cfg], env.device)
    return term, asset_cfg
