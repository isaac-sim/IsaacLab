.. _concepts_sensors_foveated_camera:

.. currentmodule:: isaaclab_fovi

Foveated Camera
===============

A :class:`~sensors.FoveatedCamera` samples densely at its fixation and sparsely in the periphery.
The `fovi <https://nblauch.github.io/fovi>`__ library places the viewing rays. Moving the gaze rotates them
relative to the physical camera's mount. The ``foveated-camera`` example lets you explore the scene below by moving
the camera and steering its gaze; the bracketed options render the retina with OVRTX, whose first frame can take
several minutes with a cold shader cache:

.. code-block:: bash

   uv run --extra fovi [--extra ovrtx] isaaclab example foveated-camera [renderer=ovrtx]

The Newton viewer shows the camera's image, the foveated camera's cortical view (see `Sampling`_), covered at launch by
a window that shows the fisheye on a curved viewing sphere beside that view: the green lens boundary follows the camera
mount, and the blue gaze circle and sampling grid show the retina's coverage. Use WASD or the arrow keys to move the
camera and Q/E to lower or raise it. Drag with the left mouse button, or press I/K and J/L, to steer the gaze. Below
the side panel's Camera Source selector, gaze sliders follow the gaze and set it, a checkbox draws an eyeball at the
camera, turned with its gaze, in the perspective view, and on Newton a foveation slider steps the CMF constant, through
other stops with ``--cmf_a_values 0.2,2,20`` plus the camera's own. H shows or hides the viewer controls. Every
foveated camera has these controls in the Newton viewer; the eyeball is its debug visualization, which
``debug_vis=True`` turns on from the start. The eyeball's asset, ``IsaacLab/Foveated/active_camera_eyeball.usda``, comes
from the Nucleus server; where it is not available, a warning says so and the eyeball checkboxes are greyed out. Pass
``--target power_drill`` to start fixating the drill.

.. figure:: ../_static/overview/sensors/foveated_camera_overview.jpg
   :alt: A retina behind a 180-degree fisheye lens on the viewing sphere, and its rendered images at two fixations.

   A foveated retina behind a 180° fisheye lens, path-traced with OVRTX. Each pair shows the retina's rays on the
   viewing sphere, faded outside the retina's field, and the rendered image. Fixating the drill puts part of the
   retina outside the camera's view, and those samples render black.

Sampling
--------

The retina places its samples by visual angle, with a density that falls off from the fixation as the cortical
magnification function (CMF) of human vision does. At eccentricity :math:`r` from the fixation, in degrees,

.. math::

   M(r) = \frac{1}{r + a}, \qquad w(r) = \int_0^r M(t)\,dt = \log\left(1 + \frac{r}{a}\right),

where :math:`a` is :attr:`~sensors.FoveatedCameraCfg.cmf_a_deg`, :math:`M` is the cortical distance per degree of
visual angle, and :math:`w` is the cortical distance from the fixation. Samples spaced evenly in :math:`w` are dense
near the fixation and sparse far from it.

The default ``foveated_style="warped_cartesian_as_grid"`` warps an :math:`N \times N` lattice, with :math:`N` =
:attr:`~sensors.FoveatedCameraCfg.foveated_res`, so that its radius :math:`\rho \in [0, 1]` is proportional to
:math:`w`. A lattice point at radius :math:`\rho` samples the eccentricity

.. math::

   r(\rho) = a\left[\left(1 + \frac{r_{\max}}{a}\right)^{\rho} - 1\right],

where :math:`r_{\max}` is half the retina's field of view, and the camera publishes the lattice as an upright
``(num_envs, N, N, channels)`` image: the foveated camera's cortical view, laid out by cortical distance rather than
by angle.

``foveated_style="isotropic"`` instead places rings evenly in :math:`w`, and gives each ring as many samples as keep
neighbours about equally far apart in every direction:

.. math::

   n_k = \left\lceil \frac{2\pi \rho_k}{\Delta r_k} \right\rceil,

where :math:`\rho_k` is ring :math:`k`'s radius on the viewing sphere and :math:`\Delta r_k` its distance to the
neighbouring rings. The camera publishes at most :math:`N^2` samples, ``(num_envs, num_samples, 1, channels)``.
These samples lie on an isotropic manifold in 3D, the viewing sphere, rather than on a 2D image grid, so networks
process them with kNN convolution, as in `fovi <https://nblauch.github.io/fovi>`__. The isotropic mode is supported
on Newton Warp and OptiX, but not yet recommended on the RTX renderers, whose lens textures and post-processing
need a 2D grid.

The viewer shows both styles for an equidistant fisheye or a pinhole camera.

.. raw:: html

   <div class="fovi-viewer" data-fovi-sampling-viewer></div>

Camera and gaze
---------------

Declare a :class:`~sensors.FoveatedCameraCfg` directly on the scene. For example, a 32 × 32 RGB retina and a
pooled variant can share the same camera setup.

.. code-block:: python

   from isaaclab.sim import PinholeCameraCfg
   from isaaclab_fovi.sensors import FoveatedCameraCfg

   camera = FoveatedCameraCfg(
       prim_path="{ENV_REGEX_NS}/Camera",
       spawn=PinholeCameraCfg(),
       foveated_res=32,
   )
   pooled_camera = camera.replace(pool_enabled=True)

Newton Warp and OptiX render the retinal rays directly. OVRTX uses lens lookup textures.

The retinal field of view defaults to the angle across the short side of the physical image. The camera
uses ideal pinhole optics or supported OpenCV distortion from ``spawn``. Supply
:attr:`~sensors.FoveatedCameraCfg.camera_model` for explicit calibration or an existing camera prim.
Use :attr:`~sensors.FoveatedCameraCfg.retinal_window_fraction` to shrink this window and
:attr:`~sensors.FoveatedCameraCfg.image_rotation_deg` to compensate for mount roll.

Call ``camera.set_gaze_angles(angles)`` with shape ``(num_envs, 2)`` in tilt, pan order and in degrees.
Positive tilt looks up and positive pan looks left. While a foveated camera is a Newton viewer window's camera
source, tilt and pan sliders for it appear below the Camera Source selector, in the Camera Sensor section; they
follow its gaze and set it in every environment, and a gaze action overrides them each step. A foveation slider
beside them switches the CMF constant among :attr:`~sensors.ViewerGazeControls.cmf_a_values`, which can be assigned
to change the stops, with :meth:`~sensors.FoveatedCamera.set_cmf_a`, which re-samples the retina in place. That
works on Newton for styles whose sample count does not depend on the constant, the warped-Cartesian and ``_fixn``
isotropic ones; OVRTX reads its lens textures once, so there the slider shows the constant as fixed.
:meth:`~sensors.FoveatedCamera.get_world_poses` reports the mount pose. Enable
:attr:`~sensors.FoveatedCameraCfg.mask_to_sensor_fov` to zero rays that fall outside the physical image as the gaze
moves.

Pooling
-------

Enable :attr:`~sensors.FoveatedCameraCfg.pool_enabled` to render a denser set of rays and pool their values
into the published retina. Grid styles pool windows, while sample sets pool nearest neighbours.
The neighbour metric applies to nearest-neighbour pooling, and Gaussian sigma applies to Gaussian pooling.
The sensor mask excludes rays outside the physical image from the reduction. Segmentation selects the
modal label in its original dtype.

.. raw:: html

   <div class="fovi-viewer" data-fovi-pooling-viewer data-fov="90" data-cmf-a="2" data-res="16"></div>

Active gaze Cartpole
--------------------

``IsaacContrib-Cartpole-Camera-Fovi`` uses a 32 × 32 retina and two bounded gaze actions. A pole-tip teacher
supervises the gaze-action means during training. The gaze dimensions use fixed exploration noise.
Select ``presets=depth`` for depth images.

.. code-block:: bash

   uv run --extra fovi --extra rsl-rl isaaclab train --rl_library rsl_rl --task IsaacContrib-Cartpole-Camera-Fovi

For other manager-based tasks, use :class:`~mdp.GazeActionCfg` to move gaze, :func:`~mdp.gaze_state` to
observe it, and :class:`~mdp.gaze_teacher_labels` for optional supervision.

.. _concepts_sensors_foveated_camera_microduck:

Active vision on a walking robot
--------------------------------

Two tasks put a foveated camera on the head of the MicroDuck and tell the robot which of 16 household objects to
reach. Its policy sees no positions: it gets the object's kind as a one-hot instruction, its proprioception, and the
retina's image as the patch tokens of a frozen foveated DINOv3.

* ``IsaacContrib-Search-MicroDuck-Fovi``: all 16 objects stand scattered over a kitchen floor, and the target may
  start anywhere, including behind the robot.
* ``IsaacContrib-Pursuit-MicroDuck-Fovi``: 2 to 16 objects slide back and forth along parallel lanes at up to
  0.6 m/s, so the robot has to keep the target in view while it closes in.

An episode ends when the robot reaches an object, the right one or a wrong one, falls, walks off the kitchen's open
floor, or runs out of its 30 s. The objects have no colliders: reaching one means standing against its bounding box. Both
tasks share one environment, scene, policy and set of rewards, and differ in where their objects stand and whether
they move:

* The policy has five actions at 10 Hz: a velocity command (forward, sideways, turn) and a gaze step (tilt, pan).
  The published walking policy of ``IsaacContrib-Velocity-Flat-MicroDuck`` turns the velocity command into joint
  targets at 50 Hz and is not trained further.
* The gaze is in ``"hybrid"`` mode (see `Gaze modes`_): the retina turns at once, and the head follows through the
  walking policy's head-pose command, so the robot stays balanced while it looks around. No reward mentions the gaze.
* :class:`~mdp.fovi_dinov3_tokens` encodes the 128 × 128 retina inside the environment with the first five blocks
  of a foveated DINOv3 ViT-S+, which gives an 8 × 8 map of 384-dimensional tokens. The encoder comes from the
  ``fovi`` extra and its weights from Hugging Face on first use.
* The policy reads the token map with a cross-attention query chosen by the instruction, and keeps a GRU memory
  of what it has seen.
* The starts of episodes are drawn by how often the policy currently solves them, about half the time by
  preference, so training moves from near, visible targets to far, hidden or fast ones without a schedule.

.. code-block:: bash

   uv run --extra fovi --extra rsl-rl isaaclab train --rl_library rsl_rl --task IsaacContrib-Search-MicroDuck-Fovi
   uv run --extra fovi --extra rsl-rl isaaclab train --rl_library rsl_rl --task IsaacContrib-Pursuit-MicroDuck-Fovi

Both tasks train 4096 environments by default and pay for closing on the target as well as for reaching it. Add
``presets=sparse`` to pay only at an episode's end.

Both tasks run on Newton's MJWarp solver with the Newton Warp renderer, the backends the walking policy was trained
with.

Gaze modes
----------

:attr:`~mdp.GazeActionCfg.mode` sets what the gaze actions turn, two (tilt, pan) actions in every mode but dual gaze:

* ``"software"`` (the default): the retina, relative to the camera's optical axis. The camera itself may move, for
  example on a robot's head, with ``mount="tracked"``.
* ``"physical"``: the joints of a rig that carries the camera. Each action steps the joint targets.
* ``"hybrid"``: the retina at once, while the rig turns the camera after it by at most
  :attr:`~mdp.GazeRigCfg.max_step_deg` per step. The fixation holds in the world as the head takes over, so the
  camera ends up pointing where it looks.
* ``"dual"`` (experimental): four actions that move the rig's joints and then the retina independently.

The rig modes need a :class:`~mdp.GazeRigCfg`, which names the articulation and its pan and tilt joints,
``mount="tracked"``, and a camera without image roll. :data:`~assets.PAN_TILT_CFG` is a two-joint
pan-tilt mount:

.. code-block:: python

   from isaaclab.sim import PinholeCameraCfg
   from isaaclab_fovi.assets import PAN_TILT_CAMERA_OFFSET, PAN_TILT_CFG
   from isaaclab_fovi.mdp import GazeActionCfg, GazeRigCfg
   from isaaclab_fovi.sensors import FoveatedCameraCfg

   rig = PAN_TILT_CFG
   eye = FoveatedCameraCfg(
       prim_path="{ENV_REGEX_NS}/PanTilt/base/pan_link/tilt_link/Eye",
       offset=PAN_TILT_CAMERA_OFFSET,
       spawn=PinholeCameraCfg(),
   )
   gaze = GazeActionCfg(asset_name="eye", mode="hybrid", mount="tracked", rig=GazeRigCfg(asset_name="rig"))

With a rig, :func:`~mdp.gaze_state` reports the fixation's direction from the rig's zero pose: the head's turn
composed with the software gaze.

.. figure:: ../_static/overview/sensors/foveated_camera_gaze_modes.jpg
   :alt: Pan angles over time for the four gaze modes, with the camera's images before, during and after.

   Each mode on the pan-tilt mount with Newton's MJWarp solver: the policy pans 4.5° left three times. In hybrid gaze
   the fixation jumps at once and holds while the head takes over from the retina.

.. _concepts_sensors_foveated_camera_binocular:

Binocular gaze
--------------

:class:`~mdp.BinocularGazeActionCfg` moves two foveated cameras on one body with three actions: the version, their
shared line of sight (tilt, pan), and the vergence, the angle between their lines of sight. Each eye turns from the
version by half the vergence toward the other, in the plane of the version and the baseline, so with any vergence
above zero the lines of sight meet; at zero they are parallel. The version moves as a single camera's gaze does in
``"software"``, ``"physical"`` or ``"hybrid"`` mode; the vergence always turns the retinas. The eyes need one body
to carry them, parallel optical axes and the same retina. :data:`~assets.PAN_TILT_STEREO_OFFSETS`
places two eyes 6.5 cm apart on the pan-tilt mount:

.. code-block:: python

   from isaaclab_fovi.assets import PAN_TILT_STEREO_OFFSETS
   from isaaclab_fovi.mdp import BinocularGazeActionCfg

   link = "{ENV_REGEX_NS}/PanTilt/base/pan_link/tilt_link"
   left_eye = eye.replace(prim_path=f"{link}/LeftEye", offset=PAN_TILT_STEREO_OFFSETS[0])
   right_eye = eye.replace(prim_path=f"{link}/RightEye", offset=PAN_TILT_STEREO_OFFSETS[1])
   gaze = BinocularGazeActionCfg(
       asset_name="left_eye", right_asset_name="right_eye", mode="hybrid", rig=GazeRigCfg(asset_name="rig")
   )

:func:`~mdp.binocular_gaze_state` observes the version, the vergence and their velocities, and
:class:`~mdp.binocular_gaze_teacher_labels` labels the actions that fixate a point with both eyes. Without an action
term, :func:`~mdp.binocular_gaze_angles` turns a version and a vergence into each eye's gaze, as the action does.

With ``--stereo``, the ``foveated-camera`` example looks at the scene above through two eyes on the head of a Galbot G1
from Nucleus, in hybrid binocular gaze: the teacher's labels move both retinas onto the fixation the controls set, and
the robot's neck turns after the version. Only the neck moves; every other joint holds a standing pose. The eyes start
free, 6.5 cm apart in front of the robot's face, each drawn as an eyeball. Its viewer opens on a perspective view that draws each eye's line of sight and the point where they meet,
and a window shows both eyes' cortical views. The side panel's sliders set the version and the vergence, a button
glides the fixation onto the next object, and checkboxes hide or show that overlay and the eyeballs; I/J/K/L, or a drag
in the eyes' window, turn the version, and U/O converge and diverge the eyes. A slider moves the eyes apart, from 2 to
30 cm, which changes their disparity while they keep the fixation. On Newton, a foveation slider steps both eyes' CMF
constant.

The "Galbot G1 lenses" checkbox moves the eyes onto the robot's two lenses, 6 cm apart, where they have no eyeballs and
no separation slider; clearing it frees them again:

.. code-block:: bash

   uv run --extra fovi isaaclab example foveated-camera --stereo --target banana

.. figure:: ../_static/overview/sensors/foveated_camera_binocular.jpg
   :alt: Left and right eye images at four fixations, with the version, head pan and vergence over time.

   Two eyes on the pan-tilt mount in hybrid gaze, stepped by the teacher's labels between four objects. The fixated
   object sits in both foveas, the version jumps to each object while the head turns after it, and the vergence
   follows the object's distance, from 1° at 3.6 m to 10° at 0.4 m.
