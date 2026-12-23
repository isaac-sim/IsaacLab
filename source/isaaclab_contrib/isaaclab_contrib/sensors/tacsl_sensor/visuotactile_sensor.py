# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import itertools
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp

from pxr import Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors.camera import Camera
from isaaclab.sensors.sensor_base import SensorBase
from isaaclab.utils.math import quat_apply, quat_inv
from isaaclab.utils.mesh import create_trimesh_from_geom_mesh

from .visuotactile_render import GelsightRender
from .visuotactile_sensor_data import VisuoTactileSensorData

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext

    from .visuotactile_sensor_cfg import VisuoTactileSensorCfg

import trimesh

logger = logging.getLogger(__name__)


class VisuoTactileSensor(SensorBase):
    r"""A tactile sensor for both camera-based and force field tactile sensing.

    This sensor provides:
    1. Camera-based tactile sensing: depth images from tactile surface
    2. Force field tactile sensing: Penalty-based normal and shear forces using SDF queries

    The sensor can be configured to use either or both sensing modalities.

    **Computation Pipeline:**
        Camera-based sensing computes depth differences from a nominal (no-contact) baseline and
        processes them through the tac-sl GelSight renderer to produce realistic tactile images.

        Force field sensing queries Signed Distance Fields (SDF) to compute penetration depths,
        then applies penalty-based spring-damper models
        (:math:`F_n = k_n \cdot \text{depth}`, :math:`F_t = \min(k_t \cdot \|v_t\|, \mu \cdot F_n)`)
        to compute normal and shear forces at discrete tactile points.

    **Example Usage:**
        Run ``isaaclab example tactile-sensor`` for a complete working example.

    **Current Limitations:**
        - SDF collision meshes must be pre-computed and objects specified before simulation starts
        - Force field computation requires specific rigid body and mesh configurations
        - No support for dynamic addition/removal of interacting objects during runtime

    Configuration Requirements:
        The following requirements must be satisfied for proper sensor operation:

        **Camera Tactile Imaging**
            If ``enable_camera_tactile=True``, a valid ``camera_cfg``
            (:class:`~isaaclab.sensors.CameraCfg`) must be
            provided with appropriate camera parameters.

        **Force Field Computation**
            If ``enable_force_field=True``, the following parameters are required:

            * ``contact_object_prim_path_expr`` - Prim path expression to find the contact object prim

        **SDF Computation**
            When force field computation is enabled, penalty-based normal and shear forces are
            computed using Signed Distance Field (SDF) queries. To achieve GPU acceleration:

            * Interacting objects should have pre-computed SDF collision meshes
            * An SDFView must be defined during initialization, therefore interacting objects
              should be specified before simulation.

    """

    cfg: VisuoTactileSensorCfg
    """The configuration parameters."""

    def __init__(self, cfg: VisuoTactileSensorCfg, sim: SimulationContext):
        """Initializes the tactile sensor object.

        Args:
            cfg: The configuration parameters.
            sim: The simulation the sensor belongs to.
        """

        # Create empty variables for storing output data
        self._data: VisuoTactileSensorData = VisuoTactileSensorData()

        # Camera-based tactile sensing
        self._camera_sensor: Camera | None = None
        self._nominal_tactile: dict | None = None

        # Force field tactile sensing
        self._tactile_pos_local: torch.Tensor | None = None
        self._tactile_quat_local: torch.Tensor | None = None
        self._sdf_object: Any | None = None

        # COMs for velocity correction
        self._elastomer_com_b: torch.Tensor | None = None
        self._contact_object_com_b: torch.Tensor | None = None

        # Physics views
        self._physx = None
        self._elastomer_body_view = None
        self._contact_object_body_view = None

        # Visualization
        self._tactile_visualizer: VisualizationMarkers | None = None

        # Tactile points count
        self.num_tactile_points: int = 0

        # Now call parent class constructor
        super().__init__(cfg, sim)

    def __del__(self):
        """Release the tactile camera and its renderer resources."""
        if self._camera_sensor is not None:
            self._camera_sensor.__del__()

    def __str__(self) -> str:
        """Returns: A string containing information about the instance."""
        return (
            f"Tactile sensor @ '{self.cfg.prim_path}': \n"
            f"\trender config     : {self.cfg.render_cfg.base_data_path}/{self.cfg.render_cfg.sensor_data_dir_name}\n"
            f"\tupdate period (s) : {self.cfg.update_period}\n"
            f"\tcamera enabled    : {self.cfg.enable_camera_tactile}\n"
            f"\tforce field enabled: {self.cfg.enable_force_field}\n"
            f"\tnum instances     : {self.num_instances}\n"
        )

    """
    Properties
    """

    @property
    def num_instances(self) -> int:
        return self._num_envs

    @property
    def data(self) -> VisuoTactileSensorData:
        # Update sensors if needed
        self._update_outdated_buffers()
        # Return the data
        return self._data

    """
    Operations
    """

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None):
        """Resets the sensor internals."""
        # reset the timestamps
        env_mask = self._resolve_indices_and_mask(env_ids, env_mask)
        super().reset(env_mask=env_mask)
        self._invalidate_buffers(env_mask)
        self._all_envs_due = env_mask is self._ALL_ENV_MASK

        # Reset camera sensor if enabled
        if self._camera_sensor:
            self._camera_sensor.reset(env_mask=env_mask)

    def update(self, dt: float, force_recompute: bool = False) -> None:
        """Advance the camera and tactile clocks together, including steps between samples."""
        if not self.is_initialized:
            return
        if self._camera_sensor is not None:
            self._camera_sensor.update(dt)
        # A single step spanning the sampling period makes every row due, even after a partial reset.
        if dt > 0.0:
            self._all_envs_due = dt >= self.cfg.update_period
        super().update(dt, force_recompute=force_recompute)

    """
    Implementation
    """

    def _initialize_impl(self):
        """Initializes the sensor-related handles and internal buffers."""
        super()._initialize_impl()
        self._invalidate_buffers(self._ALL_ENV_MASK)
        self._all_envs_due = True

        if self._backend_manager.backend_name != "ovphysx":
            raise RuntimeError(
                "VisuoTactileSensor queries the contact object's signed distance field, which only OVPhysX provides;"
                f" set the simulation physics to OvPhysxCfg (got '{self._backend_manager.backend_name}')."
            )

        # Initialize camera-based tactile sensing
        if self.cfg.enable_camera_tactile:
            self._initialize_camera_tactile()

        # Initialize force field tactile sensing
        if self.cfg.enable_force_field:
            self._initialize_force_field()

        # Initialize visualization
        if self.cfg.debug_vis:
            self._initialize_visualization()

    def get_initial_render(self) -> dict | None:
        """Get the initial tactile sensor render for baseline comparison.

        This method captures the initial state of the tactile sensor when no contact
        is occurring. This baseline is used for computing relative changes during
        tactile interactions.

        .. warning::
            It is the user's responsibility to ensure that the sensor is in a "no contact" state
            when this method is called. If the sensor is in contact with an object, the baseline
            will be incorrect, leading to erroneous tactile readings.

        Returns:
            dict | None: Dictionary containing initial render data with sensor output keys
                        and corresponding tensor values. Returns None if camera tactile
                        sensing is disabled.

        Raises:
            RuntimeError: If camera sensor is not initialized or initial render fails.
        """
        if not self.cfg.enable_camera_tactile:
            return None

        self._camera_sensor.update(dt=0.0)

        # get the initial render
        initial_render = self._camera_sensor.data.output
        if initial_render is None:
            raise RuntimeError("Initial render is None")

        # Store the initial nominal tactile data
        self._nominal_tactile = dict()
        for key, value in initial_render.items():
            self._nominal_tactile[key] = value.clone()

        return self._nominal_tactile

    def _initialize_camera_tactile(self):
        """Initialize camera-based tactile sensing."""
        if self.cfg.camera_cfg is None:
            raise ValueError("Camera configuration is None. Please provide a valid camera configuration.")
        # check image size is consistent with the render config
        if (
            self.cfg.camera_cfg.height != self.cfg.render_cfg.image_height
            or self.cfg.camera_cfg.width != self.cfg.render_cfg.image_width
        ):
            raise ValueError(
                "Camera configuration image size is not consistent with the render config. Camera size:"
                f" {self.cfg.camera_cfg.height}x{self.cfg.camera_cfg.width}, Render config:"
                f" {self.cfg.render_cfg.image_height}x{self.cfg.render_cfg.image_width}"
            )
        # check data types
        if not all(data_type in ["distance_to_image_plane", "depth"] for data_type in self.cfg.camera_cfg.data_types):
            raise ValueError(
                f"Camera configuration data types are not supported. Data types: {self.cfg.camera_cfg.data_types}"
            )
        if self.cfg.camera_cfg.update_period != self.cfg.update_period:
            logger.warning(
                f"Camera configuration update period ({self.cfg.camera_cfg.update_period}) is not equal to sensor"
                f" update period ({self.cfg.update_period}), changing camera update period to match sensor update"
                " period"
            )
            self.cfg.camera_cfg.update_period = self.cfg.update_period

        # gelsightRender
        self._tactile_rgb_render = GelsightRender(self.cfg.render_cfg, device=self.device)

        # Create camera sensor
        self._camera_sensor = Camera(self.cfg.camera_cfg, self._sim)

        # Initialize camera
        if not self._camera_sensor.is_initialized:
            self._camera_sensor._initialize_impl()
            self._camera_sensor._is_initialized = True

        # Initialize camera buffers
        self._data.tactile_rgb_image = torch.zeros(
            (self._num_envs, self.cfg.camera_cfg.height, self.cfg.camera_cfg.width, 3), device=self._device
        )
        self._data.tactile_depth_image = torch.zeros(
            (self._num_envs, self.cfg.camera_cfg.height, self.cfg.camera_cfg.width, 1), device=self._device
        )

        logger.info("Camera-based tactile sensing initialized.")

    def _initialize_force_field(self):
        """Initialize force field tactile sensing components.

        This method sets up all components required for force field based tactile sensing:

        1. Creates PhysX views for elastomer and contact object rigid bodies
        2. Generates tactile sensing points on the elastomer surface using mesh geometry
        3. Initializes SDF (Signed Distance Field) for collision detection
        4. Creates data buffers for storing force field measurements

        The tactile points are generated by ray-casting onto the elastomer mesh surface
        to create a grid of sensing points that will be used for force computation.

        """

        # Generate tactile points on elastomer surface
        self._generate_tactile_points(
            num_divs=list(self.cfg.tactile_array_size),
            margin=self.cfg.tactile_margin,
            visualize=self.cfg.trimesh_vis_tactile_points,
        )

        self._create_physx_views()

        # Initialize force field data buffers
        self._initialize_force_field_buffers()
        logger.info("Force field tactile sensing initialized.")

    def _create_physx_views(self) -> None:
        """Bind native body views and the contact mesh's SDF for the full batch."""
        from isaaclab_ov.sim.views import OvPhysxView

        self._physx = self._backend_manager.get_physx_instance()
        # Resolve the elastomer's destination expression (multi-env glob form for PhysX views).
        # The sensor's parent is the elastomer body.
        elastomer_expr = "/".join(sim_utils.split_path_expr(self.cfg.prim_path)[:-1])
        elastomer_dest_expr = sim_utils.resolve_matching_prims_from_source(elastomer_expr)[0][1]
        elastomer_pattern = sim_utils.path_expr_to_glob(elastomer_dest_expr)
        self._elastomer_body_view = OvPhysxView(self._physx, elastomer_pattern, self._device)
        self._elastomer_com_b = wp.to_torch(self._elastomer_body_view.get_attribute("rigid_body_com_pose"))[:, :3].to(
            self._device
        )

        if self.cfg.contact_object_prim_path_expr is None:
            return

        mesh, mesh_expr = sim_utils.resolve_matching_prims_from_source(
            self.cfg.contact_object_prim_path_expr,
            predicate=lambda prim: prim.HasAPI(UsdPhysics.MeshCollisionAPI)
            and UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "sdf",
            expected_num_matches=1,
        )[0]

        # Discover geometry in the authored source, then bind the corresponding native copies.
        body, body_expr = mesh, mesh_expr
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body, body_expr = body.GetParent(), body_expr.rsplit("/", 1)[0]
        if not body:
            raise RuntimeError(f"No contact object rigid body found for mesh at path: {mesh.GetPath()}")
        self._sdf_pattern = sim_utils.path_expr_to_glob(mesh_expr)
        self._contact_object_body_view = OvPhysxView(self._physx, sim_utils.path_expr_to_glob(body_expr), self._device)
        self._contact_object_com_b = wp.to_torch(self._contact_object_body_view.get_attribute("rigid_body_com_pose"))[
            :, :3
        ].to(self._device)

    def _generate_tactile_points(self, num_divs: list, margin: float, visualize: bool):
        """Generate tactile sensing points from elastomer mesh geometry.

        This method creates a grid of tactile sensing points on the elastomer surface
        by ray-casting onto the mesh geometry. Visual meshes are used for smoother point sampling.

        Args:
            num_divs: Number of divisions [rows, cols] for the tactile grid.
            margin: Margin distance from mesh edges in meters.
            visualize: Whether to show the generated points in trimesh visualization.

        """

        # Resolve the elastomer's source-side env prim and use it as the walk root.
        # The sensor's parent is the elastomer body.
        elastomer_expr = "/".join(sim_utils.split_path_expr(self.cfg.prim_path)[:-1])
        elastomer_prim = sim_utils.resolve_matching_prims_from_source(elastomer_expr)[0][0]
        elastomer_prim_path = elastomer_prim.GetPath().pathString

        def is_visual_mesh(prim) -> bool:
            """Check if a mesh prim has visual properties (visual mesh, not collision mesh)."""
            return prim.IsA(UsdGeom.Mesh) and not prim.HasAPI(UsdPhysics.CollisionAPI)

        elastomer_mesh_prim = sim_utils.get_first_matching_child_prim(elastomer_prim_path, predicate=is_visual_mesh)
        if elastomer_mesh_prim is None:
            raise RuntimeError(f"No visual mesh found under elastomer at path: {elastomer_prim_path}")

        logger.info(f"Generating tactile points from USD mesh: {elastomer_mesh_prim.GetPath().pathString}")

        mesh = create_trimesh_from_geom_mesh(elastomer_mesh_prim)
        # Sample along the mesh axes so the grid follows a rotated pad. Physics body poses carry no scale, so apply the
        # scale to the mesh and use only the rigid transform to reach the body frame.
        mesh_to_world = UsdGeom.Xformable(elastomer_mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        body_to_world = UsdGeom.Xformable(elastomer_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        rigid_mesh_to_world = mesh_to_world.GetOrthonormalized()
        mesh.apply_transform(np.array(mesh_to_world * rigid_mesh_to_world.GetInverse()).T)
        mesh_to_body = np.array(rigid_mesh_to_world * body_to_world.GetOrthonormalized().GetInverse())
        mesh_bounds = mesh.bounds

        # Generate grid on elastomer
        elastomer_dims = np.diff(mesh_bounds, axis=0).squeeze()
        slim_axis = np.argmin(elastomer_dims)  # Determine flat axis of elastomer

        # Determine tip direction using dome geometry
        # For dome-shaped elastomers, the center of mass is shifted toward the dome (contact) side
        mesh_center_of_mass = mesh.center_mass[slim_axis]
        bounding_box_center = (mesh_bounds[0, slim_axis] + mesh_bounds[1, slim_axis]) / 2.0

        tip_direction_sign = 1.0 if mesh_center_of_mass > bounding_box_center else -1.0

        # Determine gap between adjacent tactile points
        axis_idxs = list(range(3))
        axis_idxs.remove(int(slim_axis))  # Remove slim idx
        div_sz = (elastomer_dims[axis_idxs] - margin * 2.0) / (np.array(num_divs) + 1)
        tactile_points_dx = min(div_sz)

        # Sample points on the flat plane
        planar_grid_points = []
        center = (mesh_bounds[0] + mesh_bounds[1]) / 2.0
        idx = 0
        for axis_i in range(3):
            if axis_i == slim_axis:
                # On the slim axis, place a point far away so ray is pointing at the elastomer tip
                planar_grid_points.append([tip_direction_sign])
            else:
                axis_grid_points = np.linspace(
                    center[axis_i] - tactile_points_dx * (num_divs[idx] + 1.0) / 2.0,
                    center[axis_i] + tactile_points_dx * (num_divs[idx] + 1.0) / 2.0,
                    num_divs[idx] + 2,
                )
                planar_grid_points.append(axis_grid_points[1:-1])  # Leave out the extreme corners
                idx += 1

        grid_corners = itertools.product(planar_grid_points[0], planar_grid_points[1], planar_grid_points[2])
        grid_corners = np.array(list(grid_corners))

        # Project ray in positive y direction on the mesh
        mesh_data = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
        ray_dir = np.array([0, 0, 0])
        ray_dir[slim_axis] = -tip_direction_sign  # Ray points towards elastomer (opposite of tip direction)

        # Handle the ray intersection result
        index_tri, index_ray, locations = mesh_data.intersects_id(
            grid_corners, np.tile([ray_dir], (grid_corners.shape[0], 1)), return_locations=True, multiple_hits=False
        )

        if visualize:
            query_pointcloud = trimesh.PointCloud(locations, colors=(0.0, 0.0, 1.0))
            trimesh.Scene([mesh, query_pointcloud]).show()

        # Sort and store tactile points in the frame of the elastomer. USD matrices transform row vectors.
        tactile_points = locations[index_ray.argsort()] @ mesh_to_body[:3, :3] + mesh_to_body[3, :3]
        self._tactile_pos_local = torch.tensor(tactile_points, dtype=torch.float32, device=self._device)
        self.num_tactile_points = self._tactile_pos_local.shape[0]
        if self.num_tactile_points != self.cfg.tactile_array_size[0] * self.cfg.tactile_array_size[1]:
            raise RuntimeError(
                f"Number of tactile points does not match expected: {self.num_tactile_points} !="
                f" {self.cfg.tactile_array_size[0] * self.cfg.tactile_array_size[1]}"
            )

        # Point +Z into the pad so compression is positive. Keep the reversed first grid axis.
        axes = mesh_to_body[:3, :3].astype(np.float32)
        normal = -tip_direction_sign * axes[slim_axis]
        tangent = -axes[axis_idxs[0]]
        frame = np.column_stack((tangent, np.cross(normal, tangent), normal))
        rotation = math_utils.quat_from_matrix(torch.from_numpy(frame))
        self._tactile_quat_local = rotation.to(self._device).expand(self.num_tactile_points, -1)

        logger.info(f"Generated {len(tactile_points)} tactile points from USD mesh using ray casting")

    def _initialize_force_field_buffers(self):
        """Initialize data buffers for force field sensing."""
        num_pts = self.num_tactile_points

        self._elastomer_pose = wp.empty(self._num_envs, dtype=wp.transformf, device=self._device)
        if self._contact_object_body_view is not None:
            self._contact_pose = wp.empty_like(self._elastomer_pose)
            self._elastomer_velocity = wp.empty(self._num_envs, dtype=wp.spatial_vectorf, device=self._device)
            self._contact_velocity = wp.empty_like(self._elastomer_velocity)
            self._sdf_samples = wp.empty((self._num_envs, num_pts, 4), dtype=wp.float32, device=self._device)

        # Initialize force field data tensors
        self._data.tactile_points_pos_w = torch.zeros((self._num_envs, num_pts, 3), device=self._device)
        self._data.tactile_points_quat_w = torch.zeros((self._num_envs, num_pts, 4), device=self._device)
        self._data.penetration_depth = torch.zeros((self._num_envs, num_pts), device=self._device)
        self._data.tactile_normal_force = torch.zeros((self._num_envs, num_pts), device=self._device)
        self._data.tactile_shear_force = torch.zeros((self._num_envs, num_pts, 2), device=self._device)
        if self.cfg.visualize_sdf_closest_pts and self._contact_object_body_view is not None:
            self._debug_closest_points_world = torch.zeros_like(self._data.tactile_points_pos_w)
        # Pre-compute expanded tactile point tensors to avoid repeated unsqueeze/expand operations
        self._tactile_pos_expanded = self._tactile_pos_local.unsqueeze(0).expand(self._num_envs, -1, -1)
        self._tactile_quat_expanded = self._tactile_quat_local.unsqueeze(0).expand(self._num_envs, -1, -1)

    def _initialize_visualization(self):
        """Initialize visualization markers for tactile points."""
        if self.cfg.visualizer_cfg:
            self._visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)

    def _update_buffers_impl(self, env_mask: wp.array | None = None):
        """Fills the buffers of the sensor data.

        This method updates both camera-based and force field tactile sensing data
        for the specified environments.
        """
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        mask = wp.to_torch(env_mask)
        # Avoid a CUDA scalar read on every frame. Only an uncertain selection needs a host
        # decision to skip the full-batch camera render and SDF query when no sample is due.
        all_due = env_mask is self._ALL_ENV_MASK or (env_mask is self._is_outdated and self._all_envs_due)
        if not all_due and not mask.any():
            return

        # Update camera-based tactile data
        if self.cfg.enable_camera_tactile:
            self._update_camera_tactile(mask)

        # Update force field tactile data
        if self.cfg.enable_force_field:
            self._update_force_field(mask)

    def _update_camera_tactile(self, mask: torch.Tensor):
        """Update camera-based tactile sensing data.

        This method updates the camera sensor and processes the depth information
        to compute tactile measurements. It computes the difference from the nominal
        (no-contact) state and renders it using the GelSight tactile renderer.

        Args:
            mask: Boolean mask of environments to update.
        """
        if self._nominal_tactile is None:
            raise RuntimeError("Nominal tactile is not set. Please call get_initial_render() first.")

        # Get camera data
        camera_data = self._camera_sensor.data

        # Check for either distance_to_image_plane or depth (they are equivalent)
        depth_key = None
        if "distance_to_image_plane" in camera_data.output:
            depth_key = "distance_to_image_plane"
        elif "depth" in camera_data.output:
            depth_key = "depth"

        if depth_key:
            depth = camera_data.output[depth_key]
            diff = self._nominal_tactile[depth_key] - depth
            rgb = self._tactile_rgb_render.render(diff.squeeze(-1))
            image_mask = mask[:, None, None, None]
            torch.where(image_mask, depth, self._data.tactile_depth_image, out=self._data.tactile_depth_image)
            torch.where(image_mask, rgb, self._data.tactile_rgb_image, out=self._data.tactile_rgb_image)

    #########################################################################################
    # Force field tactile sensing
    #########################################################################################

    def _update_force_field(self, mask: torch.Tensor):
        """Update force field tactile sensing data.

        This method computes penalty-based tactile forces using Signed Distance Field (SDF)
        queries. It transforms tactile points to contact object local coordinates, queries the SDF of the
        contact object for collision detection, and computes normal and shear forces based on
        penetration depth and relative velocities.

        Args:
            mask: Boolean mask of environments to update.

        Note:
            Requires both elastomer and contact object body views to be initialized. Returns
            early if tactile points or body views are not available.
        """
        self._backend_manager.update_kinematics()
        # Step 1: Get elastomer pose and precompute pose components
        self._elastomer_body_view.read_into("rigid_body_pose", self._elastomer_pose)
        elastomer_pos_w, elastomer_quat_w = wp.to_torch(self._elastomer_pose).split([3, 4], dim=-1)

        # Transform tactile points to world coordinates, used for visualization
        self._transform_tactile_points_to_world(elastomer_pos_w, elastomer_quat_w, mask)

        # Early return if contact object body view is not available
        # this could happen if the contact object is not specified when tactile_points are required for visualization
        if self._contact_object_body_view is None:
            return

        # Step 2: Transform tactile points to contact object local frame for SDF queries
        self._contact_object_body_view.read_into("rigid_body_pose", self._contact_pose)
        contact_object_pos_w, contact_object_quat_w = wp.to_torch(self._contact_pose).split([3, 4], dim=-1)

        world_tactile_points = self._data.tactile_points_pos_w
        points_contact_object_local, contact_object_quat_inv = self._transform_points_to_contact_object_local(
            world_tactile_points, contact_object_pos_w, contact_object_quat_w
        )

        # Step 3: Query SDF for collision detection
        self._physx.evaluate_sdf_shapes(
            wp.from_torch(points_contact_object_local), self._sdf_samples, pattern=self._sdf_pattern
        )
        sdf_values_and_gradients = wp.to_torch(self._sdf_samples)
        sdf_values = sdf_values_and_gradients[..., -1]  # Last component is SDF value
        sdf_gradients = sdf_values_and_gradients[..., :-1]  # First 3 components are gradients

        # Step 4: Compute tactile forces from SDF data
        self._compute_tactile_forces_from_sdf(
            points_contact_object_local,
            sdf_values,
            sdf_gradients,
            contact_object_pos_w,
            contact_object_quat_w,
            elastomer_quat_w,
            mask,
        )

    def _transform_tactile_points_to_world(self, pos_w: torch.Tensor, quat_w: torch.Tensor, mask: torch.Tensor):
        """Transform tactile points from local to world coordinates.

        Args:
            pos_w: Elastomer positions in world frame. Shape: (num_envs, 3)
            quat_w: Elastomer quaternions in world frame. Shape: (num_envs, 4)
            mask: Boolean mask of environments to update.
        """
        num_pts = self.num_tactile_points

        quat_expanded = quat_w.unsqueeze(1).expand(-1, num_pts, -1)
        pos_expanded = pos_w.unsqueeze(1).expand(-1, num_pts, -1)

        # Apply transformation
        tactile_pos_w = math_utils.quat_apply(quat_expanded, self._tactile_pos_expanded) + pos_expanded
        tactile_quat_w = math_utils.quat_mul(quat_expanded, self._tactile_quat_expanded)

        torch.where(
            mask[:, None, None], tactile_pos_w, self._data.tactile_points_pos_w, out=self._data.tactile_points_pos_w
        )
        torch.where(
            mask[:, None, None], tactile_quat_w, self._data.tactile_points_quat_w, out=self._data.tactile_points_quat_w
        )

    def _transform_points_to_contact_object_local(
        self, world_points: torch.Tensor, contact_object_pos_w: torch.Tensor, contact_object_quat_w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optimized version: Transform world coordinates to contact object local frame.

        Args:
            world_points: Points in world coordinates. Shape: (num_envs, num_points, 3)
            contact_object_pos_w: Contact object positions in world frame. Shape: (num_envs, 3)
            contact_object_quat_w: Contact object quaternions in world frame. Shape: (num_envs, 4)

        Returns:
            Points in contact object local coordinates and inverse quaternions
        """
        # Get inverse transformation (per environment)
        # xyzw quaternion convention
        contact_object_quat_inv = quat_inv(contact_object_quat_w)
        contact_object_pos_inv = -quat_apply(contact_object_quat_inv, contact_object_pos_w)
        num_pts = self.num_tactile_points

        contact_object_quat_expanded = contact_object_quat_inv.unsqueeze(1).expand(-1, num_pts, 4)
        contact_object_pos_expanded = contact_object_pos_inv.unsqueeze(1).expand(-1, num_pts, 3)

        # Apply transformation: rotate then translate
        points_sdf = quat_apply(contact_object_quat_expanded, world_points) + contact_object_pos_expanded

        return points_sdf, contact_object_quat_inv

    def _get_tactile_points_velocities(
        self, linvel_world: torch.Tensor, angvel_world: torch.Tensor, quat_world: torch.Tensor
    ) -> torch.Tensor:
        """Optimized version: Compute tactile point velocities from precomputed velocities.

        Args:
            linvel_world: Elastomer linear velocities. Shape: (num_envs, 3)
            angvel_world: Elastomer angular velocities. Shape: (num_envs, 3)
            quat_world: Elastomer quaternions. Shape: (num_envs, 4)

        Returns:
            Tactile point velocities in world frame. Shape: (num_envs, num_points, 3)
        """
        num_pts = self.num_tactile_points

        # Pre-expand all required tensors once
        quat_expanded = quat_world.unsqueeze(1).expand(-1, num_pts, 4)
        tactile_pos_expanded = self._tactile_pos_expanded

        # Transform local positions to world frame relative vectors
        tactile_pos_world_relative = math_utils.quat_apply(quat_expanded, tactile_pos_expanded)

        # Compute velocity due to angular motion: ω × r
        angvel_expanded = angvel_world.unsqueeze(1).expand(-1, num_pts, 3)
        angular_velocity_contribution = torch.cross(angvel_expanded, tactile_pos_world_relative, dim=-1)

        # Add linear velocity contribution
        linvel_expanded = linvel_world.unsqueeze(1).expand(-1, num_pts, 3)
        tactile_velocity_world = angular_velocity_contribution + linvel_expanded

        return tactile_velocity_world

    def _compute_tactile_forces_from_sdf(
        self,
        points_contact_object_local: torch.Tensor,
        sdf_values: torch.Tensor,
        sdf_gradients: torch.Tensor,
        contact_object_pos_w: torch.Tensor,
        contact_object_quat_w: torch.Tensor,
        elastomer_quat_w: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        """Compute contact forces for the SDF batch and publish only the selected rows.

        Args:
            points_contact_object_local: Points in contact object local frame
            sdf_values: SDF values (negative means penetration)
            sdf_gradients: SDF gradients (surface normals)
            contact_object_pos_w: Contact object positions in world frame
            contact_object_quat_w: Contact object quaternions in world frame
            elastomer_quat_w: Elastomer quaternions
            mask: Boolean mask of environments to update.

        """
        # SDF queries return the full batch. Keep the mask on device and avoid writing
        # through advanced indexing, which would update a copy of the selected rows.
        num_pts = self.num_tactile_points
        depth = torch.clamp(-sdf_values, min=0.0)

        # Get contact object and elastomer velocities (com velocities)
        self._contact_object_body_view.read_into("rigid_body_velocity", self._contact_velocity)
        contact_object_velocities = wp.to_torch(self._contact_velocity)
        contact_object_linvel_w_com = contact_object_velocities[:, :3]
        contact_object_angvel_w = contact_object_velocities[:, 3:]

        self._elastomer_body_view.read_into("rigid_body_velocity", self._elastomer_velocity)
        elastomer_velocities = wp.to_torch(self._elastomer_velocity)
        elastomer_linvel_w_com = elastomer_velocities[:, :3]
        elastomer_angvel_w = elastomer_velocities[:, 3:]

        # Contact object adjustment
        contact_object_com_w_offset = math_utils.quat_apply(contact_object_quat_w, self._contact_object_com_b)
        contact_object_linvel_w = contact_object_linvel_w_com - torch.cross(
            contact_object_angvel_w, contact_object_com_w_offset, dim=-1
        )
        # v_origin = v_com - w x (com_world_offset) where com_world_offset = quat_apply(quat, com_b)
        elastomer_com_w_offset = math_utils.quat_apply(elastomer_quat_w, self._elastomer_com_b)
        elastomer_linvel_w = elastomer_linvel_w_com - torch.cross(elastomer_angvel_w, elastomer_com_w_offset, dim=-1)

        # Normalize gradients to get surface normals in local frame
        normals_local = torch.nn.functional.normalize(sdf_gradients, dim=-1)

        # Transform normals to world frame (rotate by contact object orientation) - use precomputed quaternions
        contact_object_quat_expanded = contact_object_quat_w.unsqueeze(1).expand(-1, num_pts, 4)

        # Apply quaternion transformation
        normals_world = math_utils.quat_apply(contact_object_quat_expanded, normals_local)

        # Compute normal contact force: F_n = k_n * depth
        fc_norm = self.cfg.normal_contact_stiffness * depth
        fc_world = fc_norm.unsqueeze(-1) * normals_world

        # Get tactile point velocities using precomputed velocities
        tactile_velocity_world = self._get_tactile_points_velocities(
            elastomer_linvel_w, elastomer_angvel_w, elastomer_quat_w
        )

        closest_points_sdf = points_contact_object_local + depth.unsqueeze(-1) * normals_local

        if self.cfg.visualize_sdf_closest_pts:
            debug_closest_points_sdf = points_contact_object_local - sdf_values.unsqueeze(-1) * normals_local
            closest_points_w = math_utils.quat_apply(
                contact_object_quat_expanded, debug_closest_points_sdf
            ) + contact_object_pos_w.unsqueeze(1).expand(-1, num_pts, 3)

            torch.where(
                mask[:, None, None],
                closest_points_w,
                self._debug_closest_points_world,
                out=self._debug_closest_points_world,
            )

        contact_object_linvel_expanded = contact_object_linvel_w.unsqueeze(1).expand(-1, num_pts, 3)
        contact_object_angvel_expanded = contact_object_angvel_w.unsqueeze(1).expand(-1, num_pts, 3)
        closest_points_vel_world = (
            torch.linalg.cross(
                contact_object_angvel_expanded,
                math_utils.quat_apply(contact_object_quat_expanded, closest_points_sdf),
            )
            + contact_object_linvel_expanded
        )

        # Compute relative velocity at contact points
        relative_velocity_world = tactile_velocity_world - closest_points_vel_world

        # Compute tangential velocity (perpendicular to normal)
        vt_world = relative_velocity_world - normals_world * torch.sum(
            normals_world * relative_velocity_world, dim=-1, keepdim=True
        )
        vt_norm = torch.linalg.norm(vt_world, dim=-1)

        # Compute friction force: F_t = min(k_t * |v_t|, mu * F_n)
        ft_static_norm = self.cfg.tangential_stiffness * vt_norm
        ft_dynamic_norm = self.cfg.friction_coefficient * fc_norm
        ft_norm = torch.minimum(ft_static_norm, ft_dynamic_norm)

        # Apply friction force opposite to tangential velocity
        ft_world = -ft_norm.unsqueeze(-1) * vt_world / (vt_norm.unsqueeze(-1).clamp(min=1e-9))

        # Total tactile force in world frame
        tactile_force_world = fc_world + ft_world

        # Transform forces to tactile frame
        tactile_force_tactile = math_utils.quat_apply_inverse(self._data.tactile_points_quat_w, tactile_force_world)

        torch.where(mask[:, None], depth, self._data.penetration_depth, out=self._data.penetration_depth)
        torch.where(
            mask[:, None],
            tactile_force_tactile[..., 2],
            self._data.tactile_normal_force,
            out=self._data.tactile_normal_force,
        )
        torch.where(
            mask[:, None, None],
            tactile_force_tactile[..., :2],
            self._data.tactile_shear_force,
            out=self._data.tactile_shear_force,
        )

    #########################################################################################
    # Debug visualization
    #########################################################################################

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set debug visualization into visualization objects."""
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            # create markers if necessary for the first time
            if self._tactile_visualizer is None:
                self._tactile_visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            # set their visibility to true
            self._tactile_visualizer.set_visibility(True)
        else:
            if self._tactile_visualizer:
                self._tactile_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        """Callback for debug visualization of tactile sensor data.

        This method is called during each simulation step when debug visualization is enabled.
        It visualizes tactile sensing points as 3D markers in the simulation viewport to help
        with debugging and understanding sensor behavior.

        The method handles two visualization modes:

        1. **Standard mode**: Visualizes ``tactile_points_pos_w`` - the world positions of
            tactile sensing points on the sensor surface
        2. **SDF debug mode**: When ``cfg.visualize_sdf_closest_pts`` is True, visualizes
            ``_debug_closest_points_world`` - the closest surface points computed during
            SDF-based force calculations
        """
        # Safety check - return if not properly initialized
        if not hasattr(self, "_tactile_visualizer") or self._tactile_visualizer is None:
            return
        if self._is_initialized:
            self._update_outdated_buffers()
        vis_points = None

        if self.cfg.visualize_sdf_closest_pts and hasattr(self, "_debug_closest_points_world"):
            vis_points = self._debug_closest_points_world
        else:
            vis_points = self._data.tactile_points_pos_w

        if vis_points is None or vis_points.numel() == 0:
            return

        viz_points = vis_points.view(-1, 3)  # Shape: (num_envs * num_points, 3)

        indices = torch.zeros(viz_points.shape[0], dtype=torch.long, device=self._device)

        marker_scales = torch.ones(viz_points.shape[0], 3, device=self._device)

        # Visualize tactile points
        self._tactile_visualizer.visualize(translations=viz_points, marker_indices=indices, scales=marker_scales)
