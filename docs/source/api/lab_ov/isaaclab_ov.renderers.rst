isaaclab\_ov.renderers
======================

.. automodule:: isaaclab_ov.renderers

Additional Public Classes
-------------------------

The following classes are part of the public :mod:`isaaclab_ov.renderers` API.

.. currentmodule:: isaaclab_ov.renderers

.. autosummary::
   :nosignatures:

   OVRTXRenderer
   OVRTXBaseRendererCfg
   OVRTXRendererCfg
   OVRTXBackendCfg
   OVRTXLidarCfg

.. autoclass:: OVRTXRenderer
   :show-inheritance:

.. autoclass:: OVRTXBaseRendererCfg
   :show-inheritance:

.. autoclass:: OVRTXRendererCfg
   :show-inheritance:

.. autoclass:: OVRTXBackendCfg
   :show-inheritance:

.. autoclass:: OVRTXLidarCfg
   :show-inheritance:

Camera settings
---------------

.. autoclass:: RtxRenderSettingsCfg
   :members:

.. _ovrtx-sensor-poses:

Updating camera and lidar poses
-------------------------------

Direct renderer callers use ``update_sensor_pose`` for both cameras and lidars. Pass the
``data_path`` registered with ``create_render_data`` and one world pose per sensor instance.
For lidars, order the rows as returned by ``renderer.get_lidar_prim_paths(data_path)``.
Cloning can reorder or expand the paths in ``SensorRenderSpec.prim_paths``.
Positions are in meters and quaternions use ``(x, y, z, w)`` order.

.. code-block:: python

   renderer.update_sensor_pose(data_path, positions, orientations)

For cameras, supply the Isaac Lab orientation (+X forward, +Z up). OVRTX converts it to
the OpenGL camera convention (-Z forward, +Y up). For lidars, supply the mount's world
orientation so the scan rays follow its authored axes. To migrate from ``update_lidar``,
keep the same positional arguments. If you passed the path by keyword, rename
``data_path=`` to ``render_data=``.

Simulation-owned stages
-----------------------

The simulation owns these detached stages and releases them after their consumers close. Each stage's
configuration selects the populated USD domains, and :class:`~isaaclab_ov.cloner.OvstageReplicateContext`
prepares its copies. OVRTX cameras and RTX visualizers use the renderer's stage in the rendering domain.
:ref:`Clone routing <ov-clone-routing>` selects stage ownership and environment overrides before
backend initialization. OVPhysX retains a separate physics stage and native replication path by default.

.. autoclass:: isaaclab_ov.stage.OvstageBackendCfg
   :show-inheritance:

.. autoclass:: isaaclab_ov.stage.OvstageBackend
   :members: populate, query, commit, reset, close
