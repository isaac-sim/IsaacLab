.. _concepts_sensors_tactile:

.. currentmodule:: isaaclab_newton

Hydroelastic Tactile Sensor
===========================

Imagine writing with a pen or eating with cutlery. To grasp and manipulate objects reliably, your
fingertips undergo millimeter-scale elastic deformation across the contact patches they form with
the world.

In simulation, most contact-rich manipulation relies on **point-contact physics**, where
robot-object interaction is modeled as a discrete set of contact points. While fast, point contacts
do not simulate physical elastomer deformation or the non-uniform pressure distribution across a
continuous contact patch, and merely rendering geometric penetration on top of point-contact
dynamics does not capture how a compliant fingertip deforms under load. At the other extreme,
Finite Element Methods (FEM) model soft deformation with high fidelity, but remain difficult to
scale to thousands of parallel GPU environments.

**Hydroelastic contact** [Elandt2019]_ bridges this gap by approximating contact through a
spatio-temporally continuous pressure field, defining a compliant contact surface at the pressure
equilibrium between two contacting bodies. It serves simultaneously as a **compliant contact
surface** for dynamics and a **high-resolution tactile sensor**.

Hydroelastic tactile sensing opens up a wide range of contact-rich robotics applications, and we
present the Sharpa Wave fingertip setup in this guide as a starting point. We encourage the
community to explore new sensors, robots, and tasks, and welcome contributions adding new examples
(see :doc:`/source/refs/contributing`). For a full technical reference and sim-to-real transfer
results on the Sharpa Wave hand, see [Yin2026]_.

In Isaac Lab, :class:`~sensors.TactileSensor` wraps :class:`newton.sensors.SensorTactile` in the
Newton physics backend to report per-taxel normal deformation [m]. This guide covers:

1. :ref:`Overview <tactile-overview>`: How hydroelastic contact and :class:`~sensors.TactileSensor`
   work under the hood.
2. :ref:`Interactive Demo <tactile-interactive-demo>`: A 5-ring tactile wheel demo to explore
   tactile sensing across diverse tasks and test key tuning knobs live.
3. :ref:`RL Training Walkthrough <tactile-rl-walkthrough>`: Training a contact-rich manipulation
   policy with hydroelastic physics and tactile images on a single RTX 5090 (~1.4 h), highlighting
   the advantage over point contact.
4. :ref:`Sensor Tuning <tactile-sensor-tuning>`: How to vary tactile image clarity and compliance.
5. :ref:`Performance Metrics <tactile-performance-metrics>`: Single-GPU VRAM and speed costs of
   hydroelastic physics and tactile readout.

.. note::

   :class:`~isaaclab_newton.sensors.TactileSensor` requires the **Newton** physics backend with
   SDF-based hydroelastic contacts enabled. For camera-based visuo-tactile sensing (TacSL) on the
   PhysX backend, see :doc:`/source/experimental-features/visuo_tactile_sensor`.

.. _tactile-overview:

1. Overview
-----------

What is hydroelastic contact?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Hydroelastic contact** models each colliding shape as a volume with an internal pressure field
proportional to its signed distance field (SDF):

.. math::

   p_i(\mathbf{x}) = -k_{h,i}\,\phi_i(\mathbf{x}),

where :math:`\phi_i(\mathbf{x}) < 0` is the signed depth inside shape :math:`i` and
:math:`k_{h,i}` [Pa/m] is its hydroelastic stiffness (pressure gradient). When two shapes
interpenetrate, they meet along a continuous **equilibrium pressure surface** where
:math:`p_A(\mathbf{x}) = p_B(\mathbf{x})`, over which distributed normal and frictional forces are
integrated. For further background and full implementation details, see:

1. **Original formulation**: Elandt et al. [Elandt2019]_.
2. **GPU-accelerated SDF formulation**: Röstel et al. [Rostel2026]_.
3. **Full Newton documentation**: the `Newton hydroelastic contacts documentation
   <https://newton-physics.github.io/newton/latest/concepts/collisions.html#hydroelastic-contacts>`_
   and `hydroelastic tuning guide
   <https://newton-physics.github.io/newton/latest/concepts/hydroelastic_tuning.html>`_.

Why use hydroelastic contact to render tactile images?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because Newton already evaluates the pressure-equilibrium contact surface inside the physics
pipeline, :class:`~sensors.TactileSensor` reads out tactile deformation maps directly from the same
hydroelastic field without a secondary optical renderer, ray-traced gel camera, or soft-body FEM
mesh. This physically couples dynamics and sensing so that the tactile image reflects the exact
pressure surface and relative compliance driving the contact forces.

How ``TactileSensor`` computes deformation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../../_static/overview/sensors/tactile_sensor_diagram.png
   :align: center
   :figwidth: 90%
   :alt: Two-panel diagram showing per-taxel inward normal displacement to the hydroelastic pressure equilibrium surface and the resulting 2D tactile deformation map

   Each taxel marches inward along its surface normal to the hydroelastic equilibrium surface to
   measure normal deformation :math:`d` (left), which projects onto a 2D tactile deformation
   map (right).

On each update, :class:`~sensors.TactileSensor` evaluates a user-defined array of surface taxels
(``taxel_points`` and outward ``taxel_normals`` in the sensing shape's local frame) by marching
inward along each normal to measure the normal deformation [m] to the equilibrium surface,
returning per-taxel validity flags via :class:`newton.sensors.SensorTactile.Status`. When
``grid_shape`` and ``grid_mask`` are configured, valid taxels are projected into a 2D ``(H, W)``
image with optional ``pool_size x pool_size`` max-pooling for downstream policies.

.. _tactile-interactive-demo:

2. Interactive Demo
-------------------

We provide an interactive 5-ring **tactile wheel** demo (``tactile-applications``) on a Flexiv
Rizon 4s arm and Sharpa Wave hand to explore tactile sensing across diverse tasks. The demo lets
you move the index fingertip between rings, press softly or firmly across different patterns, spin
the wheel, and dynamically change key tuning knobs live (object SDF resolution and
:math:`k_h` stiffness ratio).

.. raw:: html

   <video autoplay loop muted playsinline controls preload="metadata"
          aria-label="Interactive 5-ring hydroelastic tactile wheel demo with Flexiv Rizon 4s and Sharpa Wave"
          style="width:100%; max-width:960px; display:block; margin:1.25em auto; border-radius:6px;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/sensors/tactile_applications_demo.mp4" type="video/mp4">
   </video>

.. list-table::
   :header-rows: 1
   :widths: 10 24 66

   * - Ring
     - Application
     - Embossed / sculpted geometry sensed on the 240x240 pad
   * - **0**
     - Pattern decoding
     - Raised upright ``ISAAC LAB 3`` embossed text for tactile optical-character reading
       (inspired by [Schneider2026]_).
   * - **1**
     - Holes & gaps
     - Negative-relief inspection features: staggered blind pits, axial keyway slots, and
       circumferential grooves.
   * - **2**
     - Precision assembly
     - Miniature fastener drive heads (hex, Phillips, Torx, slotted), 10/12/14-tooth spur gears,
       PCB traces/vias, QFP IC packages, and micro-pin headers.
   * - **3**
     - Surface textures
     - Directional and isotropic micro-textures: diamond knurl, one-way sawtooth ratchet, and
       helical screw thread.
   * - **4**
     - Human-Robot Interaction
     - Human pulse measurement (inspired by [Almheiri2026]_) and a synthetic fingerprint.

Run the demo
~~~~~~~~~~~~

.. code-block:: bash

   # Interactive mode (Newton GL viewer + live 240x240 tactile panel and tuning sliders)
   uv run isaaclab demo tactile-applications

   # Hands-free showcase sweeping all five rings automatically
   uv run isaaclab demo tactile-applications --auto_demo

   # Jump straight to a specific ring and press depth [mm]
   uv run isaaclab demo tactile-applications --ring 4 --press_mm 2.8

   # Reproduce the 40.5 s side-by-side showcase MP4 (viewport, tactile map, Inferno depth colorbar)
   uv run --extra video isaaclab demo tactile-applications --video --video_path tactile_applications_demo.mp4

With the Newton GL window focused, use ``1``–``5`` (or ``left``/``right``) to move the index finger
between rings, ``up``/``down`` to lift or press deeper, ``s`` to spin/stop the active ring (``a``
for all rings), and ``r`` to reset the press depth.

Wiring ``TactileSensor`` into a scene
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both the sensor pad and the touched objects need precomputed signed distance fields (SDFs) (via
``mesh.build_sdf(...)`` or :class:`~isaaclab_newton.sim.schemas.NewtonSDFCollisionCfg`),
``is_hydroelastic=True``, a hydroelastic stiffness ``kh``, and **zero contact margin**
(``margin=0.0``). Enable Newton's collision pipeline with
:class:`~isaaclab_newton.physics.HydroelasticSDFCfg` on :class:`~isaaclab_newton.physics.NewtonCfg`:

.. code-block:: python

   from isaaclab.sim import SimulationCfg
   from isaaclab_newton.physics import (
       HydroelasticSDFCfg,
       MJWarpSolverCfg,
       NewtonCfg,
       NewtonCollisionPipelineCfg,
   )
   from isaaclab_newton.sensors import TactileSensor, TactileSensorCfg

   sim_cfg = SimulationCfg(
       dt=1.0 / 120.0,
       physics=NewtonCfg(
           solver_cfg=MJWarpSolverCfg(
               solver="newton",
               integrator="implicitfast",
               nconmax=256,
               njmax=1024,
           ),
           num_substeps=4,
           use_mujoco_contacts=False,
           collision_cfg=NewtonCollisionPipelineCfg(
               broad_phase="explicit",
               reduce_contacts=True,
               sdf_hydroelastic_config=HydroelasticSDFCfg(
                   reduce_contacts=True,
                   buffer_fraction=0.10,
                   contact_buffer_fraction=0.10,
                   mc_edge_clamp_min=0.0,
               ),
           ),
       ),
   )

   index_tactile_cfg = TactileSensorCfg(
       prim_path="{ENV_REGEX_NS}/Robot/right_index_elastomer/index_pad",
       filter_shape_prim_expr=["{ENV_REGEX_NS}/Wheel/ring_.*"],
       taxel_points=finger_points,      # np.ndarray, shape (T, 3), local frame [m]
       taxel_normals=finger_normals,    # np.ndarray, shape (T, 3), unit outward normals
       reference_search=0.002,          # undeformed surface search range [m]
       grid_shape=(240, 240),           # optional 2D sensor grid
       grid_mask=finger_mask,           # bool mask (240, 240) with T True entries
       pool_size=1,                     # 1 -> 240x240 raw map; 4 -> 60x60 max-pooled map
       update_period=0.0,
   )

For the full configuration options and output buffers (``deformation``, ``deformation_map``,
``valid_map``, and ``status``), see :class:`~sensors.TactileSensorCfg` and
:class:`~sensors.TactileSensorData`.

.. _tactile-rl-walkthrough:

3. RL Training Walkthrough
--------------------------

To show hydroelastic tactile sensing inside a contact-rich reinforcement learning loop, Isaac Lab
includes a **Nut Threading** task (``IsaacContrib-Nut-Threading-Sharpa``) where a Flexiv Rizon 4s
arm and Sharpa Wave hand thread an M8 nut onto a matching bolt. Each episode randomizes the nut
shape (hex ``M8``, square ``M8S``, or wing ``M8W``), bolt position, starting thread depth,
friction, and cross-thread nut tilt (ramping from 1 deg up to 20 deg over a 20M-step curriculum),
and trains on a single RTX 5090 in ~1.4 h.

By default, the task trains a tactile policy using dual 60x60 thumb and index deformation maps
alongside proprioception and noisy fastener poses (with a privileged critic). To measure the value
of tactile feedback, you can run the matched ``presets=no_tactile`` baseline without tactile
observations, or run ``presets=privileged`` to see the state-oracle upper bound where the actor
also receives exact nut and bolt poses.

To contrast hydroelastic contact with standard point-contact physics, you can add ``presets=point``
to switch the fingertips and fasteners to SDF point contact. Presets combine with commas (for
example ``presets=no_tactile,point`` or ``presets=privileged,point``) so you can compare both
contact models across every observation setup.

Launch training
~~~~~~~~~~~~~~~

Single-GPU training works out of the box; choose ``--num_envs`` to match your GPU VRAM tier
(see :ref:`Section 5 <tactile-performance-metrics>`):

.. code-block:: bash

   # Single GPU (8-12 GiB VRAM): tactile CNN + hydroelastic contact (~6 GiB training VRAM)
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa --num_envs 512

   # Single GPU (12-16 GiB VRAM): tactile CNN + hydroelastic contact (~10-11 GiB training VRAM)
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa --num_envs 1024

   # Single GPU (24-48 GiB VRAM, default): ~18-19 GiB training VRAM (~1.4 h on 1x RTX 5090)
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa --num_envs 2048

   # No-tactile baseline and privileged state upper bound (hydroelastic contact)
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa presets=no_tactile --num_envs 2048
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa presets=privileged --num_envs 2048

   # Point-contact ablations (composable with any observation modality)
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa presets=point --num_envs 2048
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa presets=no_tactile,point --num_envs 2048
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa presets=privileged,point --num_envs 2048

For faster wall-clock convergence, scale horizontally across multiple GPUs with
``train_multigpu.py`` (for example, 4x GPUs at 1,024 envs/GPU = 4,096 total environments):

.. code-block:: bash

   uv run python scripts/reinforcement_learning/train_multigpu.py \
       --rl_library rsl_rl --nproc_per_node 4 \
       --task IsaacContrib-Nut-Threading-Sharpa \
       --num_envs 1024

Trained policy rollout and learning curves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <video autoplay loop muted playsinline controls preload="metadata"
          aria-label="2x2 policy rollout comparison for nut threading across hydroelastic vs point contact and tactile vs no-tactile"
          style="width:100%; max-width:960px; display:block; margin:1.25em auto; border-radius:6px;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/sensors/nut_threading_fast_2x2_comparison.mp4" type="video/mp4">
   </video>

.. figure:: ../../_static/overview/sensors/nut_threading_fast_eval_curves.png
   :align: center
   :figwidth: 100%
   :alt: Evaluation curves comparing hydroelastic tactile, point-contact tactile, hydroelastic no-tactile, and point-contact no-tactile policies on M8 hex, square, and wing nut threading

   Single-GPU deterministic evaluation curves (2,048 environments, mean ± 1 SD across 3 seeds)
   comparing hydroelastic vs. point contact with and without tactile observations on M8 hex,
   square, and wing nuts (±20° initial tilt). Combining hydroelastic contact with tactile
   deformation maps reaches 2.14 ± 0.05 turns / 10 s (2.1× over hydroelastic no-tactile and
   5.5× over point-contact tactile).

.. _tactile-sensor-tuning:

4. Sensor Tuning
----------------

Two physical parameters dominate the clarity and compliance of hydroelastic tactile images:

* **Object SDF resolution** (``sdf_max_resolution``): Controls how finely the touched object's
  3D signed distance field is sampled. Keep the voxel pitch smaller than the finest surface feature
  you want to resolve (roughly one-third of the feature width). Higher resolution captures finer
  detail at the cost of longer startup baking and more contact-detection work at runtime, though
  the SDF grid itself is shared across environments.
* **Hydroelastic stiffness ratio** (``kh_ratio`` = :math:`k_{h,\mathrm{obj}} / k_{h,\mathrm{pad}}`):
  Controls how contact indentation splits between the sensor pad and the object. At ``0.2:1`` (a
  soft object pressing against a stiffer pad), most of the deformation occurs in the object (~17%
  in the pad), giving a faint tactile signal. At ``1:1`` both deform equally. At ``10:1`` and above
  (a stiff part pressing into a soft elastomer pad), over 90% of the indentation goes into the pad,
  giving strong tactile contrast.

You can test both parameters live on any of the five rings in the tactile wheel demo
(``uv run isaaclab demo tactile-applications``) using the **Hydroelastic tuning (live)** sliders in
the sidebar.

.. figure:: ../../_static/overview/sensors/tactile_tuning_letter_a.png
   :align: center
   :figwidth: 100%
   :alt: 2x4 grid showing the effect of SDF resolution (32 to 192) and kh_ratio (0.2:1 to 50:1) on an embossed letter A

   Sweeping object ``SDF resolution`` (top, at ``kh_ratio = 50:1``) and stiffness ratio
   ``kh_ratio`` (bottom, at ``SDF resolution = 192``) on the embossed letter ``A`` from Ring 0 of
   the tactile wheel demo.

.. _tactile-performance-metrics:

5. Performance Metrics
----------------------

On a single **NVIDIA GeForce RTX 5090 (31 GiB)** running the default Nut Threading task (2
fingertips, 3 nut shapes, 30 Hz RL control), hydroelastic physics matches point-contact speed while
using roughly twice the GPU memory (~2.8 MiB extra per environment for Newton's contact buffers).
Adding tactile image readout scales directly with the number of taxels you query: a direct 60x60
grid adds less than 10% step time, while oversampling at 240x240 and max-pooling down to 60x60
roughly halves throughput. Higher object SDF resolution also adds contact-detection work per
step, even though the precomputed 3D SDF grids themselves are shared once across all environments.

.. list-table::
   :header-rows: 1
   :widths: 36 15 15 15 19

   * - Configuration (2 fingertips)
     - 512 envs
     - 1,024 envs
     - 2,048 envs
     - Speed @ 2,048 envs
   * - Point contact
     - 1.30 GiB
     - 2.57 GiB
     - 5.12 GiB
     - 26.8k RL steps/s
   * - Hydroelastic physics
     - 2.70 GiB
     - 5.37 GiB
     - 10.72 GiB
     - 27.8k RL steps/s
   * - + Tactile (60x60)
     - 3.10 GiB
     - 6.14 GiB
     - 12.25 GiB
     - 25.3k RL steps/s
   * - + Tactile (240x240 → 60x60, default)
     - 3.80 GiB
     - 7.54 GiB
     - 15.04 GiB
     - 13.6k RL steps/s

Full PPO training adds roughly 2–3 GiB for the CNN policy and rollout buffers (~18–19 GiB total at
2,048 environments, finishing 1,800 iterations in ~1.4 hours on one RTX 5090).

Practical ways to keep VRAM and step time low:

* **Only enable hydroelastic contact on the fingers you need**: Every hydroelastic body adds
  per-environment contact memory. For pinch tasks like Nut Threading, enabling hydroelastic pads on
  just the thumb and index finger (instead of all five fingers) cuts hydroelastic VRAM by more than
  half.
* **Use a lower-resolution taxel grid for control tasks**: Unless you are doing fine tactile
  perception (such as reading small textures or lettering), querying a direct 60x60 taxel grid
  (``pool_size=1``) is usually plenty for manipulation RL and avoids the cost of sampling 240x240
  taxels and pooling them down. Match ``update_period`` to your RL control step so the sensor does
  not run on every physics substep.
* **Trim pre-allocated contact buffers** (``buffer_fraction``): Newton pre-allocates worst-case GPU
  scratch buffers for hydroelastic contacts up front. Lowering ``HydroelasticSDFCfg.buffer_fraction``
  from the default ``1.0`` to ``0.08``–``0.25`` saves gigabytes of unused VRAM in sparse scenes
  (and Newton emits a bounds-safe warning if you ever set it too low).
* **Filter pairs that never need to touch**: Call ``builder.add_shape_collision_filter_pair(...)``
  for pairs that never collide (such as pad-to-pad or parked objects) to avoid unnecessary contact
  buffers.

References
----------

.. [Elandt2019] Elandt, R., Drumwright, E., Sherman, M., & Ruina, A. (2019). A pressure field model
   for fast, robust approximation of net contact force and moment between nominally rigid objects.
   *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 8238–8245.
.. [Rostel2026] Röstel, L., Liu, Y., Yin, J., Zamora Mora, M. A., Macklin, M., Reist, P., &
   Widmer, T. (2026). GPU-Accelerated Hydroelastic Contact via Signed Distance Fields. *IEEE ICRA
   Workshop on Generalizable Contact-Rich Robotics: Control and Representation (CR2)*.
.. [Yin2026] Yin et al. (2026). Hydroelastic tactile sensing with the Sharpa Wave hand.
   *(TODO: add full citation and link.)*
.. [Schneider2026] Schneider, T., Duret, G., de Farias, C., Calandra, R., Chen, L., & Peters, J.
   (2026). Tactile MNIST: Benchmarking Active Tactile Perception. *Advances in Neural Information
   Processing Systems (NeurIPS)*.
.. [Almheiri2026] Almheiri, R., Wang, Y., Tomo, T. P., Miyake, T., Gormuzov, S., & Sugano, S.
   (2026). Integrating a 3-Axis Tactile Sensor Array on AIREC Robot for Human-like Radial Pulse
   Measuring. *IEEE/SICE International Symposium on System Integration (SII)*, 293–299.
   https://doi.org/10.1109/SII64115.2026.11404568
