# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Order of a :class:`NewtonBackend` step and of the manager's reset masks, on a recording solver without a model."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import warp as wp
from isaaclab_newton.physics import NewtonCfg, NewtonManager, NewtonSolver, NewtonSolverCfg, newton_backend
from isaaclab_newton.physics.newton_scene_data import NewtonSceneDataBackend
from isaaclab_newton.test.fixtures.mock_newton import backend_stub
from newton import ModelFlags

pytestmark = pytest.mark.pr


class _State:
    """Named state stand-in that records force clearing and copies."""

    body_count = particle_count = 0

    def __init__(self, name, events):
        self.name, self._events = name, events

    def clear_forces(self):
        self._events.append(("clear", self.name))

    def assign(self, other):
        self._events.append(("assign", self.name, other.name))


def _recording_backend(
    events, *, single_state=True, num_substeps=1, device="cpu", captures=False, ignored_model_changes=None, **cfg
):
    """A backend whose solver hooks and states record every operation of a step."""

    class RecordingSolver(NewtonSolver):
        def build(self, model, mode, env_template):
            return SimpleNamespace(notify_model_changed=lambda flags: events.append(("notify", flags)))

        def supports_capture(self):
            return captures

        def uses_collision_pipeline(self):
            return False

        def pre_step(self, state):
            events.append(("pre_step", state.name))

        def step(self, state_in, state_out, *_args, observables=None):
            events.append(("step", state_in.name, state_out.name))
            if observables is not None:
                events.append(("observables", observables))

        def post_step(self, state):
            events.append(("post_step", state.name))

        def eval_fk(self, state, worlds, articulations):
            events.append(("fk",))

        def check_step(self, captured, debug):
            events.append(("check", captured))

    RecordingSolver.single_state = single_state
    RecordingSolver.ignored_model_changes = ignored_model_changes or {}
    physics_cfg = NewtonCfg(num_substeps=num_substeps, solver_cfg=NewtonSolverCfg(class_type=RecordingSolver), **cfg)
    backend = backend_stub(
        cfg=physics_cfg,
        device=wp.get_device(device),
        deterministic_mode=wp.DeterministicMode.NOT_GUARANTEED,
        model=object(),
        state_0=_State("state_0", events),
        state_1=_State("state_1", events),
        control=object(),
        collision_pipeline=None,
        contacts=None,
        dt=0.002,
        num_substeps=num_substeps,
        solver_dt=0.002 / num_substeps,
        actuators=None,
        actuators_active=False,
        lab_actuators_active=False,
        handles_actions=False,
        contact_sensors={},
        imu_sensors=[],
        world_mask=wp.zeros(2, dtype=wp.bool, device=device),
        fk_mask=wp.zeros(1, dtype=wp.bool, device=device),
        kinematics_dirty=False,
        transforms_may_change_on_graph_replay=False,
        timestamp=0,
        model_changes=set(),
        warned_model_changes=set(),
        pre_actuator_callbacks=[],
        post_actuator_callbacks=[],
        state_force_callbacks=[],
        post_solver_substep_callbacks=[],
        solver_observables=None,
        post_step_callbacks=[],
        solver_init_callbacks=[],
        decimation=1,
        capture=None,
        graphs={},
    )
    backend.init_solver()
    events.clear()
    return backend


@pytest.mark.parametrize(
    ("decimation", "graphable", "substep_consumer"),
    [(1, True, False), (2, True, False), (2, False, False), (2, True, True)],
    ids=["physics_only", "captured_actuators", "eager_actuators", "shared_contact_f"],
)
def test_solver_observables_reach_contact_sensors_once_per_step(decimation, graphable, substep_consumer):
    events = []
    backend = _recording_backend(events, num_substeps=2)
    backend.contacts = object()
    backend.contact_observables = object()
    backend.contact_sensors["foot"] = SimpleNamespace(
        update=lambda state, contacts, *, observables: events.append(("sensor", contacts, observables))
    )
    if substep_consumer:
        backend.solver_observables = backend.contact_observables
        backend.post_solver_substep_callbacks.append(
            lambda contacts, outputs, state, dt: events.append(("substep", outputs, state.name))
        )
    if decimation > 1:
        backend.actuators_active = True
        backend.actuators = SimpleNamespace(is_all_graphable=graphable, step=lambda *args, **kwargs: None)
        backend.set_decimation(decimation)

    backend.step()

    assert events.count(("observables", backend.contact_observables)) == (4 if substep_consumer else 1)
    assert events.count(("sensor", backend.contacts, backend.contact_observables)) == 1
    if substep_consumer:
        assert events.count(("substep", backend.contact_observables, "state_0")) == 4
        for index, event in enumerate(events):
            if event[0] == "substep":
                assert events[index - 1] == ("observables", backend.contact_observables)
                assert events[index + 1] == ("clear", "state_0")


@pytest.mark.parametrize("single_state", [True, False], ids=["single_state", "double_state"])
def test_state_forces_apply_before_every_substep_and_the_step_ends_in_state_0(single_state):
    events = []
    backend = _recording_backend(events, single_state=single_state, num_substeps=2)
    backend.state_force_callbacks.append(lambda state: events.append(("force", state.name)))

    backend.step()

    if single_state:
        substeps = [("force", "state_0"), ("step", "state_0", "state_0"), ("clear", "state_0")] * 2
    else:
        substeps = [
            ("force", "state_0"),
            ("step", "state_0", "state_1"),
            ("clear", "state_1"),
            ("force", "state_1"),
            ("step", "state_1", "state_0"),
            ("clear", "state_0"),
        ]
    assert events == [("pre_step", "state_0"), *substeps, ("post_step", "state_0"), ("check", False)]


@pytest.mark.parametrize("graphable", [True, False], ids=["captured_actuators", "eager_actuators"])
def test_decimation_loop_runs_actuator_callbacks_per_physics_step_and_post_step_callbacks_once(graphable):
    """Capture-safe and eager actuators run the same order: pre-actuator, actuators, post-actuator, substeps."""
    events = []
    backend = _recording_backend(events, single_state=False)
    backend.pre_actuator_callbacks.append(lambda: events.append(("pre_actuator",)))
    backend.post_actuator_callbacks.append(lambda: events.append(("post_actuator",)))
    backend.post_step_callbacks.append(lambda: events.append(("post_physics_step",)))
    backend.actuators = SimpleNamespace(
        is_all_graphable=graphable, step=lambda *args, **kwargs: events.append(("act",))
    )
    backend.actuators_active = True
    backend.set_decimation(2)

    backend.step()

    physics_step = [
        ("pre_step", "state_0"),
        ("pre_actuator",),
        ("act",),
        ("post_actuator",),
        ("step", "state_0", "state_1"),
        ("assign", "state_0", "state_1"),
        ("clear", "state_0"),
        ("post_step", "state_0"),
    ]
    assert events == physics_step * 2 + [("post_physics_step",), ("check", False)]


@pytest.mark.parametrize(
    ("collision_decimation", "horizons"),
    [(0, [8]), (2, [2, 2, 2, 2]), (7, [7, 1])],
    ids=["disabled", "every_2nd", "only_7th"],
)
def test_collision_decimation_recollides_between_substeps_except_after_the_last(collision_decimation, horizons):
    events = []
    backend = _recording_backend(events, num_substeps=8, collision_decimation=collision_decimation)
    backend.collision_pipeline = SimpleNamespace(collide=lambda state, contacts, *, dt: events.append(("collide", dt)))
    backend.contacts = object()

    backend.step()

    assert [event[1] for event in events if event[0] == "collide"] == [
        horizon * backend.solver_dt for horizon in horizons
    ]


def test_model_changes_notify_the_solver_once_per_step_and_warn_once_when_ignored(caplog):
    events = []
    ignored = ModelFlags.BODY_INERTIAL_PROPERTIES
    backend = _recording_backend(events, ignored_model_changes={ignored: "Ignored model change"})

    # Construction incorporates setup edits; edits made by solver-init consumers still need notification.
    backend.model_changes.add(ignored)
    backend.solver_init_callbacks.append(lambda: backend.model_changes.add(ModelFlags.JOINT_PROPERTIES))
    backend.init_solver()
    backend.step()
    assert [event for event in events if event[0] == "notify"] == [("notify", ModelFlags.JOINT_PROPERTIES)]
    events.clear()

    with caplog.at_level(logging.WARNING, logger=newton_backend.__name__):
        for flag in (ignored, ModelFlags.JOINT_DOF_PROPERTIES, ignored):
            backend.model_changes.add(flag)
        backend.step()
        backend.step()
        backend.model_changes.add(ignored)
        backend.step()

    notifications = [event for event in events if event[0] == "notify"]
    assert notifications == [("notify", ignored | ModelFlags.JOINT_DOF_PROPERTIES), ("notify", ignored)]
    assert [record.message for record in caplog.records].count("Ignored model change") == 1


@pytest.mark.parametrize("supported", [True, False])
def test_step_runs_eagerly_once_then_replays_a_graph_only_when_the_solver_supports_capture(monkeypatch, supported):
    events, replays = [], []
    monkeypatch.setattr(newton_backend, "capture_graph", lambda device, segment, relaxed=False: segment)
    monkeypatch.setattr(wp, "capture_launch", lambda segment: (replays.append(segment), segment()))
    backend = _recording_backend(events, captures=supported)

    captured = [backend.step() for _ in range(2)]

    assert captured == [supported, supported]
    assert len(replays) == int(supported)
    assert events.count(("step", "state_0", "state_0")) == 2
    assert [event for event in events if event[0] == "check"] == [("check", supported)] * 2


# ----- Reset masks -------------------------------------------------------------------------


def test_forward_resolves_flagged_worlds_once_and_not_while_an_outer_graph_records_the_read():
    """Reading published state resolves pending FK once; a raw read during capture leaves it pending."""
    resets, fks = [], []

    class RecordingSolver(NewtonSolver):
        def build(self, model, mode, env_template):
            return object()

        def reset(self, state, worlds):
            resets.append(worlds.numpy().tolist())

        def eval_fk(self, state, worlds, articulations):
            fks.append((worlds.numpy().tolist(), articulations.numpy().tolist()))

    manager = NewtonManager(NewtonCfg(solver_cfg=NewtonSolverCfg(class_type=RecordingSolver)))
    manager._device = "cpu"
    world_mask = wp.array([False, True], dtype=wp.bool, device="cpu")
    fk_mask = wp.array([True, False], dtype=wp.bool, device="cpu")
    manager.backend = backend_stub(
        cfg=manager._cfg,
        state_0=object(),
        solver=object(),
        solver_ops=RecordingSolver(manager._cfg.solver_cfg, None, wp.DeterministicMode.NOT_GUARANTEED),
        device=wp.get_device("cpu"),
        world_mask=world_mask,
        fk_mask=fk_mask,
        kinematics_dirty=True,
        transforms_may_change_on_graph_replay=False,
        model_changes=set(),
        timestamp=0,
    )
    scene_data = NewtonSceneDataBackend(manager)

    with wp.ScopedCapture(device="cpu"):
        assert scene_data.state is manager.backend.state_0
    assert fks == resets == []
    assert scene_data.state is scene_data.state is manager.backend.state_0

    assert fks == [([False, True], [True, False])]
    assert resets == [[False, True]]
    assert not world_mask.numpy().any() and not fk_mask.numpy().any()


@pytest.mark.parametrize("articulation_mask", [None, [False, True]], ids=["all_articulations", "masked"])
def test_manager_flags_the_masked_worlds_and_articulations(articulation_mask):
    """Masks select worlds and view-local articulations; a consumed mask is cleared and a caller mask is kept."""
    manager = NewtonManager(NewtonCfg())
    manager.backend = backend_stub(
        device=wp.get_device("cpu"),
        model=SimpleNamespace(
            world_count=3, articulation_world=wp.array([0, 0, 1, 1, 2, 2], dtype=wp.int32, device="cpu")
        ),
        world_mask=wp.zeros(4, dtype=wp.bool, device="cpu"),
        fk_mask=wp.zeros(6, dtype=wp.bool, device="cpu"),
        kinematics_dirty=False,
        transforms_may_change_on_graph_replay=False,
    )
    articulation_ids = wp.array([[0, 1], [2, 3], [4, 5]], dtype=wp.int32, device="cpu")
    env_mask = wp.array([True, False, True], dtype=wp.bool, device="cpu")
    if articulation_mask is not None:
        articulation_mask = wp.array(articulation_mask, dtype=wp.bool, device="cpu")

    manager.invalidate_fk(env_mask, articulation_ids, articulation_mask=articulation_mask, consume_mask=True)

    assert manager.backend.world_mask.numpy().tolist() == [True, False, True, False]
    if articulation_mask is None:
        assert manager.backend.fk_mask.numpy().tolist() == [True, True, False, False, True, True]
    else:
        assert manager.backend.fk_mask.numpy().tolist() == [False, True, False, False, False, True]
    assert not env_mask.numpy().any()

    manager.backend.world_mask.zero_()
    body_mask = wp.array([False, True, False], dtype=wp.bool, device="cpu")
    manager.invalidate_body_state(body_mask)

    assert manager.backend.world_mask.numpy().tolist() == [False, True, False, False]
    assert body_mask.numpy().tolist() == [False, True, False]
    assert manager.backend.kinematics_dirty
