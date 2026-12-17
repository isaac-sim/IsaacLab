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
   policy with hydroelastic physics and tactile images on a single RTX 5090 (~1.3 h), comparing
   hydroelastic tactile sensing against no-tactile and privileged-state baselines.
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
integrated. Try dragging or rocking the fingertip below to compare discrete point contact against
a continuous hydroelastic pressure surface:

.. raw:: html

   <div class="hydro-viewer" data-hydroelastic-viewer data-preset="corner"></div>

For further background and full implementation details, see:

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

We provide an interactive 5-ring **tactile wheel** demo (``tactile-wheel``) on a Flexiv
Rizon 4s arm and Sharpa Wave hand to explore tactile sensing across diverse tasks. The demo lets
you move the index fingertip between rings, press softly or firmly across different patterns, spin
the wheel, and adjust key tuning knobs (object SDF resolution via ``--sdf_res`` and live
:math:`k_h` stiffness ratio in the sidebar).

.. raw:: html

   <video autoplay loop muted playsinline controls preload="metadata"
          aria-label="Interactive 5-ring hydroelastic tactile wheel demo with Flexiv Rizon 4s and Sharpa Wave"
          style="width:100%; max-width:960px; display:block; margin:1.25em auto; border-radius:6px;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/ec36840a5d7f632248c38ce55cf85fac6f399751/sensors/tactile_applications_demo.mp4" type="video/mp4">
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

   # Interactive mode (Newton GL viewer + live 240x240 tactile panel and live k_h slider)
   uv run isaaclab demo tactile-wheel

   # Hands-free showcase sweeping all five rings automatically
   uv run isaaclab demo tactile-wheel --auto_demo

   # Jump straight to a specific ring and press depth [mm]
   uv run isaaclab demo tactile-wheel --ring 4 --press_mm 2.8

   # Compare coarser wheel SDF resolution at startup (default: 192)
   uv run isaaclab demo tactile-wheel --sdf_res 64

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
   from isaaclab_newton.sensors import TactileSensorCfg

   sim_cfg = SimulationCfg(
       dt=1.0 / 120.0,
       physics=NewtonCfg(
           solver_cfg=MJWarpSolverCfg(
               solver="newton",
               integrator="implicitfast",
               use_mujoco_contacts=False,
               nconmax=256,
               njmax=1024,
           ),
           num_substeps=4,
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

   # Readings evaluate lazily when .data is accessed on the scene sensor:
   # deform_map = scene["tactile_index"].data.deformation_map.torch  # (N, S, H, W)

For the full configuration options and output buffers (``deformation``, ``deformation_map``,
``valid_map``, and ``status``), see :class:`~sensors.TactileSensorCfg` and
:class:`~sensors.TactileSensorData`.

.. _tactile-rl-walkthrough:

3. RL Training Walkthrough
--------------------------

To demonstrate hydroelastic tactile sensing inside a contact-rich reinforcement learning loop,
Isaac Lab includes a multi-fastener **Nut Threading** task (``IsaacContrib-Nut-Threading-Sharpa``)
where a Flexiv Rizon 4s arm and Sharpa Wave hand thread metric nuts onto matching bolts. Each
episode selects from **nine metric fastener variants** across three diameters (``M6``, ``M8``,
``M10``) and three geometries (hex, square, and wing: ``M6/M8/M10``, ``M6S/M8S/M10S``,
``M6W/M8W/M10W``), while randomizing bolt pose, initial thread depth, contact friction, and
cross-thread nut tilt (ramping from 1 deg up to 20 deg over a 30M-step curriculum). Training uses
**RSL-RL** PPO (``default_agent = "rsl_rl"``) for 50M environment steps (3,052 iterations at
1,024 environments) and finishes in **~1.26 h on a single RTX 5090**.

By default (``presets=tactile``), the actor is an RSL-RL ``CNNModel`` (a 4-layer convolutional
encoder fused with a LayerNorm ELU MLP) that receives stacked dual 60x60 thumb and index
deformation maps (max-pooled from 240x240, ``obs_stack = 4``) alongside proprioception, noisy
fastener poses, and tactile patch summary features, paired with an asymmetric privileged LayerNorm
MLP critic. To quantify the value of tactile feedback, compare against ``presets=no_tactile``
(the matched asymmetric MLP baseline without tactile observations) and ``presets=privileged``
(the state-oracle upper bound where the actor also receives exact nut and bolt poses).

Launch training
~~~~~~~~~~~~~~~

Single-GPU training works out of the box with RSL-RL; pick ``--num_envs`` to match your GPU
VRAM budget (see :ref:`Section 5 <tactile-performance-metrics>` for full breakdowns):

.. code-block:: bash

   # Single GPU (8 GiB VRAM): tactile CNN + hydroelastic contact (~5.1 GiB training VRAM, ~2.7 h)
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa --num_envs 256

   # Single GPU (12-16 GiB VRAM): tactile CNN + hydroelastic contact (~10.1 GiB training VRAM, ~1.8 h)
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa --num_envs 512

   # Single GPU (24-32 GiB VRAM, default): ~20.1 GiB training VRAM (~1.26 h on 1x RTX 5090)
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa --num_envs 1024

   # No-tactile baseline and privileged state upper bound
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa presets=no_tactile --num_envs 1024
   uv run isaaclab train --task IsaacContrib-Nut-Threading-Sharpa presets=privileged --num_envs 1024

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
          aria-label="Policy rollout comparison for nut threading across privileged state, no tactile, and hydroelastic tactile policies on M6 hex, M8 square, and M10 wing nuts"
          style="width:100%; max-width:960px; display:block; margin:1.25em auto; border-radius:6px;">
     <source src="https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/ec36840a5d7f632248c38ce55cf85fac6f399751/sensors/nut_threading_3col_comparison.mp4" type="video/mp4">
   </video>

.. figure:: ../../_static/overview/sensors/nut_threading_eval_curves.png
   :align: center
   :figwidth: 100%
   :alt: Five-seed learning curves and final 50M performance comparing hydroelastic tactile, privileged state, and no-tactile policies on nine metric nuts

   Single-GPU RSL-RL training curves (1,024 environments, mean ± 1 SD across 5 seeds) across all
   nine metric nut variants (``M6``–``M10W``, cross-thread tilt curriculum ramping to ±20° at 30M
   steps). At 50M steps, hydroelastic tactile sensing reaches **2.60 ± 0.46 turns / 10 s** (6.7×
   over the no-tactile baseline at 0.39 ± 0.14 turns) and matches the privileged state oracle
   (2.32 ± 0.57 turns).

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

You can test both parameters on any of the five rings in the tactile wheel demo
(``uv run isaaclab demo tactile-wheel``): adjust ``k_h ratio`` live from the **Hydroelastic tuning
(live)** slider in the sidebar, and pass ``--sdf_res`` (for example ``--sdf_res 64``) at launch to
compare coarser or finer wheel SDF grids.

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

All numbers below were measured on a single **NVIDIA GeForce RTX 5090 (31.3 GiB)** running the
default 9-nut ``IsaacContrib-Nut-Threading-Sharpa`` scene (30 Hz RL control / 16 physics substeps
at 480 Hz, RSL-RL PPO).

Simulation throughput
~~~~~~~~~~~~~~~~~~~~~

Hydroelastic contact runs at essentially the same speed as point contact (~25k RL steps/s at 1,024
environments; 30.2k at 1,536 environments), because hydroelastic contact reduction feeds MJWarp a
compact set of contacts. Adding a direct 60x60 tactile sensor keeps throughput nearly unchanged
(23.6k steps/s at 1,024 envs), whereas oversampling at 240x240 and pooling down to 60x60 reduces
simulation throughput to 20.0k steps/s.

.. figure:: ../../_static/overview/sensors/tactile_bench_throughput.png
   :align: center
   :figwidth: 92%
   :alt: Simulation throughput scaling from 64 to 4,096 parallel environments across point contact, 2-finger and 5-finger hydroelastic, and tactile sensor resolutions

   Simulation throughput scales smoothly with environment count; 2-finger hydroelastic physics
   matches point contact across the entire range that fits in VRAM.

GPU memory scaling
~~~~~~~~~~~~~~~~~~

The main tradeoff of hydroelastic contact is GPU memory rather than speed. VRAM scales linearly
with both environment count and the number of hydroelastic fingertips (~4.3 MiB/env for point
contact, ~14.3 MiB/env for 2-finger hydroelastic, and ~28.4 MiB/env for 5-finger hydroelastic). On
this 9-nut scene, 2-finger hydroelastic scales up to 1,536 environments on a 32 GiB GPU (23.2 GiB
without tactile; 26.6 GiB with default 240→60 tactile) before hitting memory limits at 2,048
environments. Default tactile PPO training fits comfortably on smaller GPUs as well: 256
environments uses 5.1 GiB (~2.7 h on an 8 GiB GPU) and 512 environments uses 10.1 GiB (~1.8 h on a
12–16 GiB GPU).

.. figure:: ../../_static/overview/sensors/tactile_bench_vram_scaling.png
   :align: center
   :figwidth: 92%
   :alt: Linear GPU VRAM scaling and out-of-memory limits on a 32 GiB RTX 5090 across point contact, 2-finger hydroelastic, tactile sensor resolutions, and 5-finger hydroelastic

   GPU memory scales linearly with parallel environments until hitting the 31.3 GiB usable VRAM
   ceiling (5-finger hydroelastic OOMs at 1,024 envs; 2-finger hydroelastic OOMs at 2,048 envs).

Where GPU memory goes
~~~~~~~~~~~~~~~~~~~~~

At 1,024 environments, full default tactile PPO training uses **20.1 GiB** (11.0k training
steps/s, ~1.26 h for 50M steps, spending 88% of wall-clock time in simulation rollouts and 12% in
PPO updates). Over half of training VRAM comes from pre-allocated hydroelastic contact buffers
(+10.3 GiB), while direct 60x60 tactile sensing adds only +0.8 GiB (+2.2 GiB when oversampling at
240x240) plus +3.2 GiB for the PPO CNN and image rollout buffers.

.. figure:: ../../_static/overview/sensors/tactile_bench_vram_breakdown.png
   :align: center
   :figwidth: 92%
   :alt: Stacked bar breakdown of training GPU VRAM at 1,024 environments comparing point contact, hydroelastic without tactile, direct 60x60 tactile, and 240-to-60 tactile

   Training GPU VRAM breakdown at 1,024 environments: pre-allocated hydroelastic SDF contact
   buffers account for the main memory jump over point contact (+10.3 GiB).

Where step time goes
~~~~~~~~~~~~~~~~~~~~

Physics (16 substeps of collision detection and MJWarp solving) accounts for over 85% of a single
RL step, and 2-finger hydroelastic (42.8 ms) runs slightly faster than point contact (45.3 ms) at
1,024 environments. Evaluating the tactile sensor once per RL step adds only **+0.8 ms** for a
direct 60x60 grid, compared to **+9.9 ms** when querying 240x240 taxels and pooling to 60x60.

.. figure:: ../../_static/overview/sensors/tactile_bench_step_time.png
   :align: center
   :figwidth: 92%
   :alt: Stacked bar breakdown of single RL step latency at 1,024 environments across collision detection, MJWarp solver, tactile readout, and environment overhead

   Single RL step latency breakdown at 1,024 environments (16 physics substeps at 480 Hz): physics
   dominates step time, and direct 60x60 tactile readout adds less than 1 ms.

Practical ways to keep VRAM and step time low
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Only enable hydroelastic contact on the fingers you need**: Using hydroelastic pads on two
  fingers instead of all five cuts hydroelastic VRAM in half and doubles the maximum environment
  count.
* **Use a direct 60x60 taxel grid for manipulation RL**: Unless your task needs fine texture
  detail, ``pool_size=1`` at 60x60 cuts tactile readout latency by ~12x (0.8 ms vs. 9.9 ms) and
  saves 1.4 GiB at 1,024 envs. Match ``update_period`` to your RL step so the sensor does not run
  on every physics substep.
* **Trim pre-allocated contact buffers** (``buffer_fraction``): Lowering
  ``HydroelasticSDFCfg.buffer_fraction`` from the default ``1.0`` to ``0.08``–``0.25`` saves
  gigabytes of unused scratch memory in sparse scenes (Newton emits a warning if set too low).
* **Filter non-colliding pairs**: Call ``builder.add_shape_collision_filter_pair(...)`` for pairs
  that never touch (such as pad-to-pad or parked objects) to avoid unnecessary contact buffers.

References
----------

.. [Elandt2019] Elandt, R., Drumwright, E., Sherman, M., & Ruina, A. (2019). A pressure field model
   for fast, robust approximation of net contact force and moment between nominally rigid objects.
   *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 8238–8245.
.. [Rostel2026] Röstel, L., Liu, Y., Yin, J., Zamora Mora, M. A., Macklin, M., Reist, P., &
   Widmer, T. (2026). GPU-Accelerated Hydroelastic Contact via Signed Distance Fields. *IEEE ICRA
   Workshop on Generalizable Contact-Rich Robotics: Control and Representation (CR2)*.
.. [Yin2026] Yin, J., Su, L., Lee, J., Blauch, N., Yin, P., Rana, A., Mady, S., Bhardwaj, M.,
   Ratliff, N., Van Wyk, K., Wu, Y., Qi, Y., Gao, J., Zhou, Y., Zamora, M., Widmer, T., Heiden, E.,
   Amevor, C., Du, J., Reutskyy, V., Denzler, A., Carius, J., Zhang, O., Miller, E., Guo, K.,
   Zhang, K., State, G., Macklin, M., & Handa, A. (2026). Scaling Touch for Robot Dexterity through
   Simulation. https://tactilesim.github.io/
.. [Schneider2026] Schneider, T., Duret, G., de Farias, C., Calandra, R., Chen, L., & Peters, J.
   (2026). Tactile MNIST: Benchmarking Active Tactile Perception. *Advances in Neural Information
   Processing Systems (NeurIPS)*. https://arxiv.org/abs/2506.06361
.. [Almheiri2026] Almheiri, R., Wang, Y., Tomo, T. P., Miyake, T., Gormuzov, S., & Sugano, S.
   (2026). Integrating a 3-Axis Tactile Sensor Array on AIREC Robot for Human-like Radial Pulse
   Measuring. *IEEE/SICE International Symposium on System Integration (SII)*, 293–299.
   https://doi.org/10.1109/SII64115.2026.11404568
