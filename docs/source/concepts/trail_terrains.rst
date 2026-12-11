.. _trail_terrains:

Trail Terrains
==============

.. currentmodule:: isaaclab_contrib.terrains

Trail terrains are procedurally generated mountain-bike trails for the :class:`~isaaclab.terrains.TerrainGenerator`.
Each terrain leads from a start platform to a goal platform along a trail holding repeated features, such as
roots, jumps, skinnies, or curves. The terrain is one mesh whose vertex colors label its semantic regions.

.. figure:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/contrib/trails/concept.jpeg
   :align: center
   :figwidth: 95%
   :alt: Stages of trail terrain generation

   A cross-section is swept along a path through the features, between the two platforms. The floor beside the
   trail is stretched to the terrain border, decorations are placed beside the trail, and the semantic regions are
   colored.

Trail terrains were contributed by the Robotics and AI Institute.


Configuration
-------------

:class:`TrailTerrainCfg` is a sub-terrain configuration, so trails mix freely with other sub-terrains of a
:class:`~isaaclab.terrains.TerrainGeneratorCfg`. Its :attr:`~TrailTerrainCfg.features` are laid along the trail, each
drawn by its :attr:`~TrailFeatureCfg.proportion`; the others shape the trail itself:

- :attr:`~TrailTerrainCfg.walls` join the trail to the floor, with randomly drawn shapes and directions.
- :attr:`~TrailTerrainCfg.roll` banks the trail about its heading.
- :attr:`~TrailTerrainCfg.deformations` displace the whole terrain with sinusoids, ripples, a slope, and noise.
- :attr:`~TrailTerrainCfg.decorations` place trees, roots, and rocks beside the trail. They are off by default.

The start and goal platforms are level and :attr:`~TrailTerrainCfg.platform_width` wide. Each terrain is a solid block
standing on level ground at :attr:`~TrailTerrainCfg.ground_height`. Neighboring terrains meet edge to edge, or, with
a :attr:`~TrailTerrainCfg.border_width`, on that ground.

Roll and deformation terms are named; set one to ``None`` to disable it.

Every numeric parameter is a constant, a ``(low, high)`` range drawn uniformly, or a :class:`Curriculum` that
interpolates from an easy value at difficulty 0 to a hard value at difficulty 1. Either end of a curriculum may itself
be a range.

.. code-block:: python

   from isaaclab.terrains import TerrainGeneratorCfg
   from isaaclab_contrib.terrains import Curriculum, TrailRootsCfg, TrailSlalomCfg, TrailTerrainCfg, TrailWavesCfg

   TERRAINS_CFG = TerrainGeneratorCfg(
       size=(46.0, 24.0),
       num_rows=10,
       num_cols=20,
       curriculum=True,
       sub_terrains={
           "roots": TrailTerrainCfg(
               width=Curriculum(2.0, (0.5, 1.0)),
               features={"roots": TrailRootsCfg(
                   length=(0.18, 0.25),
                   spacing=(0.4, 3.0),
                   height=Curriculum(0.01, (0.03, 0.1)),
                   amplitude_x=Curriculum(0.0, (0.0, 0.2)),
                   amplitude_z=Curriculum(0.0, (0.0, 0.03)),
                   period=(0.3, 1.5),
               )},
           ),
           "mixed": TrailTerrainCfg(
               width=Curriculum(2.0, (1.2, 2.0)),
               features={
                   "waves": TrailWavesCfg(length=(3.0, 3.5), height=Curriculum(0.0, (0.3, 0.6))),
                   "slalom": TrailSlalomCfg(length=0.8, radius=0.3, height=1.0, offset=0.8, proportion=0.5),
               },
           ),
       },
   )

``isaaclab_contrib.terrains.config.TRAIL_TERRAINS_CFG`` lays out 17 presets of these features, one per column, with the
difficulty increasing along the rows.

.. figure:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/contrib/trails/presets.jpeg
   :align: center
   :figwidth: 95%
   :alt: Trail features

   Stairs, pump-track waves, jumps, drops, rocks, curves, skinnies, roots, and ramps.

The features are :class:`TrailWavesCfg`, :class:`TrailJumpsCfg`, :class:`TrailStonesCfg`, :class:`TrailRootsCfg`,
:class:`TrailRampsCfg`, :class:`TrailParallelRampsCfg`, :class:`TrailSineCurvesCfg`, :class:`TrailDropsCfg`,
:class:`TrailWingsCfg`, :class:`TrailSkinnyCfg`, :class:`TrailLoopsCfg`, :class:`TrailStairsCfg`, and
:class:`TrailSlalomCfg`. To add a feature, subclass :class:`TrailFeatureCfg` with a function that returns a
:class:`TrailSegment`: a ground path, a mesh placed on the trail, or heights added to the trail surface.

.. figure:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/contrib/trails/curriculum.jpeg
   :align: center
   :figwidth: 95%
   :alt: Trail terrain curriculum

   Trail terrains laid out by the terrain generator, with difficulty increasing along each column.


Semantics
---------

:attr:`~TrailTerrainCfg.colors` colors the trail, the floor, and the start and goal platforms,
:attr:`TrailFeatureCfg.color` the features, and :attr:`TrailDecorationsCfg.color` the decorations. The defaults are for
display: the start shares the trail's brown, the goal is gravel, the trail fades into the floor across a
:attr:`~TrailColorsCfg.verge`, and decorations keep their asset colors. Colors vary smoothly over a few meters. To decode
regions from the mesh, for example with a color-sensitive ray caster, give each region a distinct uniform color and set
the verge to zero. To render the vertex colors with RTX, set ``visual_material=TrailMaterialCfg()`` in the
:class:`~isaaclab.terrains.TerrainImporterCfg`, a matte material that reads them; the Newton viewer draws each mesh in
a single color.

Robots spawn on the start platform, and the trail leads along +x to the goal platform. With
:attr:`~TrailTerrainCfg.downhill`, the default, the terrain is turned so that its slope descends towards the goal,
and features built to climb, such as stairs and wings, descend.


Decorations
-----------

Decorations are loaded from ``decorations.glb``, or ``decorations_detailed.glb`` for rendering, in
:attr:`TrailDecorationsCfg.asset_dir`. Each file holds one mesh per decoration, named ``<category>/<name>``, with the
categories ``evergreen``, ``summer``, ``winter``, ``roots``, and ``rocks``.


Example Task
------------

``IsaacContrib-Velocity-Trail-AnymalD-MDP2`` is an :ref:`MDP2 <mdp2>` task in which ANYmal D
tracks velocity commands along ``isaaclab_contrib.terrains.config.TRAIL_TERRAINS_CFG``, from the start towards the goal
platform. Commands of 0.7 to 1.0 m/s reach the goal within the 45 s episodes, which end there. The policy sees a
height scan from a Newton ray caster, and a terrain curriculum moves robots that reach the goal to harder trails. Like all MDP2 tasks, it runs on Newton:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Velocity-Trail-AnymalD-MDP2 physics=newton_mjwarp
