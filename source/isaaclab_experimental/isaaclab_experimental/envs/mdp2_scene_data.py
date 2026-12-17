# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scene data that MDP2 terms read and write, from the assets of an interactive scene."""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Collection, Sequence
from typing import Any

import torch
import warp as wp

from isaaclab.actuators import ActuatorBase
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import BaseContactSensor, BaseJointWrenchSensor, Camera, SensorBase
from isaaclab.sensors.ray_caster import BaseRayCaster, BaseRayCasterCamera
from isaaclab.sim import SimulationContext
from isaaclab.utils.warp import ProxyArray

from isaaclab_experimental.mdp2 import EntitySchema, FieldSchema, FieldSelector, SceneSchema
from isaaclab_experimental.mdp2.capture import torch_in_warp_capture


class InteractiveSceneData:
    """Live views of the asset data of an :class:`InteractiveScene`, by scene entity name and field.

    Fields keep the names, units, and frames of the asset data: positions in m, orientations as ``(x, y, z, w)``
    quaternions, joint values in rad or m for revolute or prismatic joints, and times in s. Articulations and rigid
    objects provide their root state:

    - ``root_link_pose_w``, ``default_root_pose``: ``wp.transformf`` per world, in the world frame and in the
      frame of the world's environment origin respectively;
    - ``root_link_vel_w``, ``root_com_vel_w``, ``default_root_vel``: ``wp.spatial_vectorf`` per world, linear [m/s]
      then angular [rad/s], in the world frame;
    - ``body_link_pose_w``: ``wp.transformf`` per world and body, in the world frame.

    Rigid objects spawned with several mesh variants also provide ``mesh_variant_ids`` on Newton: the variant of each
    world's object, ``wp.int32`` in the spawner's order. Writing it selects the variant's shapes and inertial
    properties; its commit reloads them, so events that randomize them must run after it is committed.

    Articulations provide ``body_com_vel_w`` (a world-frame ``wp.spatial_vectorf`` per world and body, linear [m/s]
    then angular [rad/s]). They also provide ``joint_pos``, ``joint_vel``, ``joint_acc`` [rad/s^2 or m/s^2],
    ``default_joint_pos``, ``default_joint_vel``, ``joint_pos_target``, ``joint_effort_target``,
    ``applied_effort`` [N·m or N], ``joint_vel_limits`` (the solver's), ``soft_joint_vel_limits``,
    ``joint_pos_limits`` and ``soft_joint_pos_limits`` (``wp.vec2f``), per world and joint.

    The ``scene`` entity has ``env_origins`` [m] and ``gravity_w`` (``wp.vec3f``, with magnitude) [m/s^2] per world.
    With a generated terrain, it also provides ``level_origins`` [m] per world and terrain level, between which
    events may move ``env_origins``.

    Newton MPM objects provide writable ``particle_pos_w`` [m] and ``particle_vel_w`` [m/s] in the world frame
    (``wp.vec3f`` per world and particle). Use separate MPM grids per world for independent resets.

    Contact sensors provide ``net_forces_w`` [N] and their histories ``net_forces_w_history`` and
    ``net_normal_forces_w_history`` (``wp.vec3f``, most recent first), and the air and contact times
    ``current_air_time``, ``last_air_time``, ``current_contact_time``, and ``last_contact_time``, per world and body.
    Sensors with filter objects also provide ``normal_force_matrix_w`` and ``force_matrix_w``, the normal and the
    total (normal and friction) force (``wp.vec3f``) [N] per world, body, and filter.

    Ray casters provide their position ``pos_w`` [m] per world and their hit points ``ray_hits_w`` [m] (``wp.vec3f``,
    infinite for misses) per world and ray, both in the world frame.

    Joint wrench sensors provide ``force`` [N] and ``torque`` [N·m] as ``wp.vec3f`` per world and body, in the
    incoming joint frame.

    Cameras provide each of their data types, such as ``rgb`` (``uint8``) or ``depth`` [m], per world, pixel row,
    pixel column, and channel, with the dimensions ``height``, ``width``, and ``<data type>_channels``. The
    environment renders them once per control step, after the physics. Their fields are read-only.

    Events and actions write fields in place. :meth:`commit` applies joint, root and particle state in the masked
    worlds through the asset's ``write_*_to_sim_mask`` methods, which take the asset's own data as input, and
    invalidates derived data once per asset. The default state, the joint
    targets, and ``env_origins`` are plain buffers that need no commit. A commit of ``gravity_w`` sets the gravity of
    the masked worlds; on backends with one gravity for the scene, such as OvPhysX, it sets every world's to that of
    the first masked world. Derived and sensor fields are read-only.
    """

    def __init__(self, scene: InteractiveScene, sim: SimulationContext, step_dt: float, physics_steps: int = 1) -> None:
        self.scene = scene
        self.sim = sim
        self.step_dt = step_dt
        self.physics_steps = physics_steps
        # What a CUDA graph can capture, as the backend and the renderers declare it. Backends that synchronize on
        # scene writes, such as OvPhysX, write between the graphs. Newton actuators that it cannot capture, such as
        # networks loaded from Torch checkpoints, run on the host: the physics, which steps them, and the scene reset,
        # which resets them, then run between the graphs. The scene reset also resets the cameras' renderers.
        self.writes_capturable = sim.backend_manager.supports_write_capture()
        actuators = sim.backend_manager.backend.actuators if self.writes_capturable else None
        self.actuators_capturable = actuators is None or actuators.is_all_graphable
        self.reset_capturable = (
            self.actuators_capturable
            and self.writes_capturable
            and all(
                sim.get_or_create_backend(sensor.cfg.renderer_cfg).is_reset_graphable
                for sensor in scene.sensors.values()
                if isinstance(sensor, Camera)
            )
        )
        # The cameras render when the environment renders them; the other sensors refresh with every physics step,
        # together where they support it, as in the scene's update.
        sensors = [sensor for sensor in scene.sensors.values() if not isinstance(sensor, Camera)]
        self._batched_sensors = [sensor for sensor in sensors if sensor.supports_batch_update]
        self._sensors = [sensor for sensor in sensors if not sensor.supports_batch_update]
        self._updated_assets = [
            asset
            for assets in (
                scene.articulations,
                scene.rigid_objects,
                scene.rigid_object_collections,
                scene.deformable_objects,
                scene.cable_objects,
                scene.surface_grippers,
            )
            for asset in assets.values()
        ]
        assets = {**scene.articulations, **scene.rigid_objects}
        entities: dict[str, EntitySchema] = {}
        self._views: dict[str, dict[str, ProxyArray]] = {}
        # How a commit passes the writes of each state field to the simulation. The assets' writers skip their
        # forward, which the commit does once per asset.
        self._writers: dict[FieldSelector, Callable[[wp.array], None]] = {}
        self._assets = assets
        # Newton's asset data is the solver's own state, and its writes are kernels. Other backends, such as OvPhysX,
        # read asset data from the simulation when it is read and write it with synchronizing calls: terms read their
        # views in kernels, so :meth:`refresh` reads those that :meth:`data` binds, and commits run between the graphs.
        self._reads: dict[str, dict[str, Callable[[Any], ProxyArray]]] = {}
        self._refreshes: dict[tuple[str, str], Callable[[], ProxyArray]] = {}

        # Articulations and rigid objects.
        for name, asset in assets.items():
            reads = _ARTICULATION_READS if name in scene.articulations else _ROOT_READS
            views = {field: read(asset) for field, read in reads.items()}
            # These fields require a gather even on Newton. Bind and refresh only those the task uses.
            self._reads[name] = {"root_link_vel_w": lambda asset: asset.data.root_link_vel_w}
            if not self.writes_capturable:
                self._reads[name].update(reads)
            fields = {
                "root_link_pose_w": FieldSchema((), wp.transformf, writable=True),
                "root_com_vel_w": FieldSchema((), wp.spatial_vectorf, writable=True),
                "root_link_vel_w": FieldSchema(
                    (), wp.spatial_vectorf, derived_from=("root_link_pose_w", "root_com_vel_w")
                ),
                "default_root_pose": FieldSchema((), wp.transformf, writable=True),
                "default_root_vel": FieldSchema((), wp.spatial_vectorf, writable=True),
                # Forward kinematics computes it from the root and joint state.
                "body_link_pose_w": FieldSchema(
                    ("bodies",),
                    wp.transformf,
                    derived_from=("root_link_pose_w", "joint_pos")
                    if name in scene.articulations
                    else ("root_link_pose_w",),
                ),
            }
            names = {"bodies": tuple(asset.body_names)}
            state = {
                "root_link_pose_w": lambda mask, a=asset, v=views["root_link_pose_w"]: (
                    a.write_root_link_pose_to_sim_mask(root_pose=v.warp, env_mask=mask, skip_forward=True)
                ),
                "root_com_vel_w": lambda mask, a=asset, v=views["root_com_vel_w"]: (
                    a.write_root_com_velocity_to_sim_mask(root_velocity=v.warp, env_mask=mask, skip_forward=True)
                ),
            }

            if name in scene.articulations:
                # Terms read the asset's data in kernels, which the asset does not reorder after binding.
                if asset.cfg.joint_ordering is not None or asset.cfg.body_ordering is not None:
                    raise ValueError(
                        f"MDP2 needs the solver's joint and body order, but '{name}' sets a joint or body ordering."
                    )
                # Captured steps replay the actuators' computes and masked resets.
                unsupported = sorted(group for group, actuator in asset.actuators.items() if not _capturable(actuator))
                if unsupported:
                    raise ValueError(
                        f"MDP2 replays actuators inside CUDA graphs, so it supports capturable actuators only"
                        f" (ActuatorBase.capturable), but '{name}' has the actuator groups {unsupported}."
                    )
                fields |= dict.fromkeys(
                    ("joint_acc", "applied_effort", "joint_vel_limits", "soft_joint_vel_limits"),
                    FieldSchema(("joints",)),
                )
                fields |= dict.fromkeys(
                    (
                        "joint_pos",
                        "joint_vel",
                        "default_joint_pos",
                        "default_joint_vel",
                        "joint_pos_target",
                        "joint_effort_target",
                    ),
                    FieldSchema(("joints",), writable=True),
                )
                self._reads[name]["joint_pos_limits"] = lambda asset: asset.data.joint_pos_limits
                fields["joint_pos_limits"] = fields["soft_joint_pos_limits"] = FieldSchema(("joints",), wp.vec2f)
                fields["body_com_vel_w"] = FieldSchema(("bodies",), wp.spatial_vectorf)
                names["joints"] = tuple(asset.joint_names)
                state |= {
                    "joint_pos": lambda mask, a=asset, v=views["joint_pos"]: a.write_joint_position_to_sim_mask(
                        position=v.warp, env_mask=mask, skip_forward=True
                    ),
                    "joint_vel": lambda mask, a=asset, v=views["joint_vel"]: a.write_joint_velocity_to_sim_mask(
                        velocity=v.warp, env_mask=mask, skip_forward=True
                    ),
                }

            if name in scene.rigid_objects and asset.num_mesh_variants > 1 and self.writes_capturable:
                views["mesh_variant_ids"] = asset.mesh_variant_ids
                fields["mesh_variant_ids"] = FieldSchema((), wp.int32, writable=True)
                # Every world selects, those outside the mask variant -1, which Newton leaves unchanged.
                unchanged = torch.full((scene.num_envs,), -1, dtype=torch.int32, device=scene.device)
                selection = torch.empty_like(unchanged)
                state["mesh_variant_ids"] = lambda mask, a=asset, v=views[
                    "mesh_variant_ids"
                ], u=unchanged, s=selection: (
                    a.write_mesh_variant_to_sim(variant_ids=torch.where(wp.to_torch(mask), v.torch, u, out=s))
                )

            self._writers |= {FieldSelector(name, field): writer for field, writer in state.items()}
            entities[name] = EntitySchema(names=names, fields=fields)
            self._views[name] = views

        self._mpm_world_mask = None
        for name, asset in scene.deformable_objects.items():
            from isaaclab_newton.assets import MPMObject  # noqa: PLC0415

            if not isinstance(asset, MPMObject):
                continue
            if self._mpm_world_mask is None:
                # Newton's last mask entry selects global particles, which never reset with an episode.
                self._mpm_world_mask = wp.zeros(scene.num_envs + 1, dtype=wp.bool, device=scene.device)
            self._reads[name] = {
                "particle_pos_w": lambda asset: asset.data.particle_pos_w,
                "particle_vel_w": lambda asset: asset.data.particle_vel_w,
            }
            entities[name] = EntitySchema(
                names={"particles": tuple(map(str, range(asset.particles_per_object)))},
                fields=dict.fromkeys(self._reads[name], FieldSchema(("particles",), wp.vec3f, writable=True)),
            )
            self._views[name] = {field: read(asset) for field, read in self._reads[name].items()}
            for field, writer in (
                ("particle_pos_w", asset.write_particle_pos_to_sim_mask),
                ("particle_vel_w", asset.write_particle_velocity_to_sim_mask),
            ):
                self._writers[FieldSelector(name, field)] = functools.partial(writer, self._views[name][field])

        for name, sensor in scene.sensors.items():
            if isinstance(sensor, BaseJointWrenchSensor):
                data = sensor.data
                views = {"force": data.force, "torque": data.torque}
                self._views[name] = {field: view for field, view in views.items() if view is not None}
                entities[name] = EntitySchema(
                    names={"bodies": tuple(sensor.body_names)},
                    fields=dict.fromkeys(self._views[name], FieldSchema(("bodies",), wp.vec3f)),
                )
                continue
            if not isinstance(sensor, BaseContactSensor):
                continue

            data = sensor.data
            forces = {
                "net_forces_w": data.net_forces_w,
                "net_forces_w_history": data.net_forces_w_history,
                "net_normal_forces_w_history": data.net_normal_forces_w_history,
                "normal_force_matrix_w": data.normal_force_matrix_w,
                "force_matrix_w": data.force_matrix_w,
            }
            times = {
                "current_air_time": data.current_air_time,
                "last_air_time": data.last_air_time,
                "current_contact_time": data.current_contact_time,
                "last_contact_time": data.last_contact_time,
            }
            fields = {
                "net_forces_w": FieldSchema(("bodies",), wp.vec3f),
                "net_forces_w_history": FieldSchema(("history", "bodies"), wp.vec3f),
                "net_normal_forces_w_history": FieldSchema(("history", "bodies"), wp.vec3f),
                "normal_force_matrix_w": FieldSchema(("bodies", "filters"), wp.vec3f),
                "force_matrix_w": FieldSchema(("bodies", "filters"), wp.vec3f),
                **dict.fromkeys(times, FieldSchema(("bodies",))),
            }

            # Fields the sensor does not track, like air times without ``track_air_time``, or the forces against
            # filter objects without ``filter_prim_paths_expr``, are left out.
            views = {field: view for field, view in {**forces, **times}.items() if view is not None}
            history = tuple(str(step) for step in range(data.net_forces_w_history.shape[1]))
            matrix = data.normal_force_matrix_w
            filters = () if matrix is None else tuple(str(index) for index in range(matrix.shape[2]))
            entities[name] = EntitySchema(
                names={"bodies": tuple(sensor.body_names), "history": history, "filters": filters},
                fields={field: fields[field] for field in views},
            )
            self._views[name] = views

        # Ray casters.
        for name, sensor in scene.sensors.items():
            if not isinstance(sensor, BaseRayCaster) or isinstance(sensor, BaseRayCasterCamera):
                continue
            self._views[name] = {"pos_w": sensor.data.pos_w, "ray_hits_w": sensor.data.ray_hits_w}
            entities[name] = EntitySchema(
                names={"rays": tuple(map(str, range(sensor.num_rays)))},
                fields={"pos_w": FieldSchema((), wp.vec3f), "ray_hits_w": FieldSchema(("rays",), wp.vec3f)},
            )

        # Cameras.
        for name, sensor in scene.sensors.items():
            if not isinstance(sensor, Camera):
                continue
            if sensor.cfg.update_period > 0.0:
                raise ValueError(
                    f"MDP2 renders cameras once per control step, so camera '{name}' must have an update_period of 0."
                )
            # Data types have their own number of channels, such as rgb_channels.
            views = dict(sensor.data.output)
            _, height, width, _ = next(iter(views.values())).shape
            names = {"height": tuple(map(str, range(height))), "width": tuple(map(str, range(width)))}
            names |= {f"{field}_channels": tuple(map(str, range(view.shape[3]))) for field, view in views.items()}
            entities[name] = EntitySchema(
                names=names,
                fields={
                    field: FieldSchema(("height", "width", f"{field}_channels"), view.warp.dtype)
                    for field, view in views.items()
                },
            )
            self._views[name] = views

        # Scene-wide fields.
        self._views["scene"] = {
            "env_origins": ProxyArray(wp.from_torch(scene.env_origins.contiguous(), dtype=wp.vec3f))
        }
        scene_fields = {"env_origins": FieldSchema((), wp.vec3f, writable=True)}
        scene_names = {}
        terrain = scene.terrain
        if terrain is not None and terrain.terrain_origins is not None:
            # The origin at each level of the world's terrain type, which terrain curricula move the world between.
            levels = terrain.terrain_origins[:, terrain.terrain_types].transpose(0, 1).contiguous()
            self._views["scene"]["level_origins"] = ProxyArray(wp.from_torch(levels, dtype=wp.vec3f))
            scene_fields["level_origins"] = FieldSchema(("terrain_levels",), wp.vec3f)
            scene_names["terrain_levels"] = tuple(map(str, range(levels.shape[1])))
        if assets:
            scene_fields["gravity_w"] = FieldSchema((), wp.vec3f, writable=True)
            if self.writes_capturable:
                # The asset data holds Newton's own gravity of every world.
                gravity = next(iter(assets.values())).data.GRAVITY_VEC_W
            else:
                gravity = ProxyArray(wp.array([sim.cfg.gravity] * scene.num_envs, dtype=wp.vec3f, device=scene.device))
            self._views["scene"]["gravity_w"] = gravity
            self._writers[FieldSelector("scene", "gravity_w")] = self._write_gravity
        entities["scene"] = EntitySchema(names=scene_names, fields=scene_fields)

        # Capturing generator writes makes Newton reset the grid before its first physics graph has
        # populated the warm-start partition. Generate MPM starts eagerly, then capture the environment step.
        self.generator_capturable = self._mpm_world_mask is None
        # Newton checks the mask on the host to promote the only world to a full grid reset.
        self._single_mpm_world = self._mpm_world_mask is not None and scene.num_envs == 1
        if self._single_mpm_world:
            self.writes_capturable = False
        self.schema = SceneSchema(
            num_worlds=scene.num_envs, step_dt=step_dt, entities=entities, capturable_commit=self.writes_capturable
        )

    def data(self, entity: str, field: str) -> ProxyArray:
        """Return a live view of an entity field, of shape ``(num_envs, ...)``, which :meth:`refresh` then keeps
        current."""
        read = self._reads.get(entity, {}).get(field)
        if read is not None:
            refresh = functools.partial(read, self.scene[entity])
            self._refreshes[entity, field] = refresh
            if field not in self._views[entity]:
                self._views[entity][field] = refresh()
        return self._views[entity][field]

    def entity(self, name: str) -> Any:
        """Return the scene object of an entity, such as an articulation."""
        return self.scene[name]

    @property
    def physics_capturable(self) -> bool:
        """Whether a CUDA graph can capture :meth:`simulate`: the backend captures its step and every actuator."""
        # A coupled step can run forward kinematics and read the single-world MPM reset mask on the host.
        return (
            not self._single_mpm_world
            and self.sim.backend_manager.supports_step_capture()
            and self.actuators_capturable
        )

    def capture(
        self, work: Sequence[tuple[bool, Callable[[], None]]], pool: torch.cuda.MemPool
    ) -> list[Callable[[], None]]:
        """Capture each run of consecutive capturable ``work``, each item with whether a graph can capture it, as one
        CUDA graph, and return the graph replays and the other work between them, in order. Torch allocates from
        ``pool`` meanwhile, which must live as long as the graphs. Capturing runs only the host work."""
        runs = []
        for capturable, group in itertools.groupby(work, lambda item: item[0]):
            steps = [step for _, step in group]
            if not capturable:
                # Eager work may change the model or the state through the assets, such as new masses, which the
                # simulation applies when it next steps on the host; replayed graphs do not, so apply them here.
                runs += [*steps, self.sim.forward]
                continue

            def run_all(steps: list[Callable[[], None]] = steps) -> None:
                # Torch launches, of either backend, join the Warp capture, on the stream the physics captures on.
                with torch_in_warp_capture(str(self.scene.device), pool):
                    for step in steps:
                        step()

            # The physics backend records the graph as it records its own step, such as on a stream of its own.
            runs.append(functools.partial(wp.capture_launch, self.sim.backend_manager.capture(run_all)))
        return runs

    def commit(self, mask: wp.array, fields: Collection[FieldSelector], *, reset_mask: wp.array | None = None) -> None:
        """Apply writes and update derived state. Only reset solver history in worlds starting an episode.

        Args:
            mask: Worlds with state writes, including interval events.
            fields: Fields to commit.
            reset_mask: Worlds starting an episode. Omit for intermediate commits within a reset.
        """
        written = [selector for selector in fields if selector in self._writers]
        for selector in written:
            self._writers[selector](mask)
        for name in dict.fromkeys(selector.entity for selector in written if selector.entity in self._assets):
            self._assets[name].invalidate_state_mask(env_mask=mask)
        self.sim.forward()
        if self._mpm_world_mask is not None and reset_mask is not None:
            from isaaclab_newton.physics import reset_mpm_solver_state  # noqa: PLC0415
            from newton import StateFlags  # noqa: PLC0415

            # MPM records the colliders' new poses, so clear its history after forward kinematics.
            wp.copy(self._mpm_world_mask, reset_mask, count=self.scene.num_envs)
            reset_mpm_solver_state(
                self.sim.backend_manager.backend,
                world_mask=self._mpm_world_mask,
                flags=StateFlags.BODY | StateFlags.PARTICLE,
            )
        self.refresh()

    def _write_gravity(self, mask: wp.array) -> None:
        """Set the gravity of the masked worlds, which Newton's view already holds. Where the scene has one gravity,
        as on OvPhysX, it becomes that of the first masked world, which every world's view then holds."""
        manager = self.sim.backend_manager
        if manager.supports_write_capture():
            from newton import ModelFlags  # noqa: PLC0415

            manager.add_model_change(ModelFlags.MODEL_PROPERTIES)
            return
        gravity = self._views["scene"]["gravity_w"].torch
        worlds = wp.to_torch(mask).nonzero()
        if len(worlds):
            gravity.copy_(gravity[worlds[0, 0]].expand_as(gravity).clone())
            manager.set_gravity(tuple(gravity[0].tolist()))

    def reset(self, mask: wp.array) -> None:
        """Reset the assets and sensors of the masked worlds, such as actuator delays, external wrenches, and contact
        histories, before reset events write their state."""
        self.scene.reset(env_mask=mask)
        if self._mpm_world_mask is not None:
            # MPM objects restore their default particles before the reset events read or modify them.
            self.refresh()

    def simulate(self, before_physics: Callable[[], None] | None = None) -> None:
        """Advance the simulation by one control step of ``step_dt``: ``physics_steps`` times, run ``before_physics``,
        such as applying actions, write the asset data to the simulation, step the physics, and refresh the assets,
        the sensors other than cameras, and the bound views. Safe to capture where the physics is."""
        for _ in range(self.physics_steps):
            if before_physics is not None:
                before_physics()
            self.scene.write_data_to_sim()
            self.sim.step(visualize=False)
            self.update(self.step_dt / self.physics_steps)
            self.refresh()

    def update(self, dt: float) -> None:
        """Refresh the asset data and the sensors other than cameras after a physics step of ``dt``, as the scene
        would. Renderers take the scene state when the cameras render."""
        for asset in self._updated_assets:
            asset.update(dt)
        if self._batched_sensors:
            SensorBase.update_batch(self._batched_sensors, dt)
        for sensor in self._sensors:
            sensor.update(dt, force_recompute=True)

    def refresh(self) -> None:
        """Refresh the bound views of assets that read their data from the simulation when it is read, after the
        simulation steps or the state is written, so that terms see the current state and events write over it."""
        for read in self._refreshes.values():
            read()


# Reads of the asset data that views show, which refresh it where the asset reads its data from the simulation when
# it is read, as on OvPhysX.
_ROOT_READS: dict[str, Callable[[Any], ProxyArray]] = {
    "root_link_pose_w": lambda asset: asset.data.root_link_pose_w,
    "root_com_vel_w": lambda asset: asset.data.root_com_vel_w,
    "default_root_pose": lambda asset: asset.data.default_root_pose,
    "default_root_vel": lambda asset: asset.data.default_root_vel,
    "body_link_pose_w": lambda asset: asset.data.body_link_pose_w,
}
_ARTICULATION_READS = _ROOT_READS | {
    "body_com_vel_w": lambda asset: asset.data.body_com_vel_w,
    "joint_pos": lambda asset: asset.data.joint_pos,
    "joint_vel": lambda asset: asset.data.joint_vel,
    "default_joint_pos": lambda asset: asset.data.default_joint_pos,
    "default_joint_vel": lambda asset: asset.data.default_joint_vel,
    "joint_acc": lambda asset: asset.data.joint_acc,
    "joint_pos_target": lambda asset: asset.actuators.target_command.position,
    "joint_effort_target": lambda asset: asset.actuators.target_command.effort,
    "applied_effort": lambda asset: asset.actuators.applied_effort,
    "soft_joint_pos_limits": lambda asset: asset.data.soft_joint_pos_limits,
    "joint_vel_limits": lambda asset: asset.data.joint_vel_limits,
    "soft_joint_vel_limits": lambda asset: asset.data.soft_joint_vel_limits,
}


def _capturable(actuator: Any) -> bool:
    """Return whether a CUDA graph can replay an actuator: an Isaac Lab model that is capturable, or a backend-native
    actuator that is graphable, such as a delayed one that Newton runs."""
    if isinstance(actuator, ActuatorBase):
        return actuator.capturable
    # Newton runs and resets its own actuators; where it cannot capture them, the physics runs between the graphs.
    return True
