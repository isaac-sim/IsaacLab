.. Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
.. All rights reserved.
..
.. SPDX-License-Identifier: BSD-3-Clause

.. _physics-backends-physx:
.. _physx-backend:
.. _physx-native-access:

Isaac Sim PhysX removal
=======================

The Kit-based ``isaaclab_isaacsim`` backend has been removed from main.
Use :doc:`ovphysx` for standalone PhysX or :doc:`newton` for Newton solvers.
``physics=physx`` now selects a task's standalone OvPhysX configuration.
Check the task's ``--help`` output for supported presets.

USD PhysX authoring schemas and material configurations remain available under
``isaaclab_ov.sim.schemas`` and ``isaaclab_ov.sim.spawners.materials``.
The ``isaaclab_isaacsim`` package and ``isaacsim_physx`` selector no longer exist.
See :ref:`kit-removal-migration` for other removed features and replacements.
