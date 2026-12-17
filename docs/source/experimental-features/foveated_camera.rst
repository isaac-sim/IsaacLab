.. _concepts_sensors_foveated_camera:

.. currentmodule:: isaaclab_fovi

Foveated Camera
===============

A :class:`~sensors.FoveatedCamera` is a biologically inspired camera sensor that samples densely at the center of gaze, and more sparsely into the periphery,
similar to a human retina.
This enables high effective resolution at low cost, with active control of the high-resolution gaze center (also called the fixation).
The `fovi <https://nblauch.github.io/fovi>`__ library places the viewing rays, and reformats them into a uniform **sensor manifold**,
or **cortical** representation, modeled after the **cortical magnification** seen in primary visual cortex (V1).

Run the ``foveated-camera`` example with the default
Newton Warp renderer to explore the scene by moving the camera and steering its gaze.

.. code-block:: bash

   uv run --extra fovi isaaclab example foveated-camera

To render the retina with the path-traced OVRTX backend, use the command below. The first frame can take several minutes
with a cold shader cache.

.. code-block:: bash

   uv run --extra fovi --extra ovrtx isaaclab example foveated-camera renderer=ovrtx

.. figure:: ../_static/overview/sensors/foveated_camera_overview.jpg
   :alt: A retina behind a 180-degree fisheye lens on the viewing sphere, and its rendered images at two fixations.

   A foveated retina behind a 180° fisheye lens, path-traced with OVRTX. Each pair shows the retina's rays on the
   viewing sphere, faded outside the retina's field, and the rendered image. Fixating the drill puts part of the
   retina outside the camera's view, and those samples render black.

Declare a :class:`~sensors.FoveatedCameraCfg` directly on the scene:

.. code-block:: python

   from isaaclab.sim import PinholeCameraCfg
   from isaaclab_fovi.sensors import FoveatedCameraCfg

   camera = FoveatedCameraCfg(
       prim_path="{ENV_REGEX_NS}/Camera",
       spawn=PinholeCameraCfg(),
       foveated_res=128,
       cmf_a_deg=0.591,
       foveated_style='warped_cartesian_as_grid',
       pool_enabled=False,
       mask_to_sensor_fov=True,
   )

Newton Warp and OptiX render the retinal rays directly. Isaac RTX and OVRTX use lens lookup textures.

The camera can
use ideal pinhole optics or supported OpenCV distortion from ``spawn``. Supply
:attr:`~sensors.FoveatedCameraCfg.camera_model` for explicit calibration or an existing camera prim.
The retinal window spans the image's short side by default. :attr:`~sensors.FoveatedCameraCfg.retinal_window_reference_side`
selects the long side, :attr:`~sensors.FoveatedCameraCfg.retinal_window_fraction` shrinks the window, and
:attr:`~sensors.FoveatedCameraCfg.image_rotation_deg` undoes a rolled mount.

Steer the gaze with ``camera.set_gaze_angles(angles)``, where ``angles`` has shape ``(num_envs, 2)`` and holds tilt
and pan in degrees from the camera's optical axis. Positive tilt looks up and positive pan looks left.
:meth:`~sensors.FoveatedCamera.set_cmf_a` changes the CMF constant while the camera runs, on Newton for retinas whose
sample count does not depend on it (the warped-Cartesian and ``_fixn`` isotropic styles);
:attr:`~sensors.FoveatedCamera.supports_runtime_cmf_a` says whether a camera can.

To simulate foveated sampling from a fixed camera, set :attr:`~sensors.FoveatedCameraCfg.mask_to_sensor_fov` to ``True``
to zero rays that fall outside the physical sensor's FoV as the gaze
moves, mimicking how out-of-bounds sampling from a uniform image maps pixels to zero.


Sampling
--------

The retina places its samples by visual angle, with a density that falls off from the fixation, according to an idealized cortical
magnification function (CMF). At eccentricity :math:`r` from the fixation, in degrees,

.. math::

   M(r) = \frac{1}{r + a}, \qquad w(r) = \int_0^r M(t)\,dt = \log\left(1 + \frac{r}{a}\right),

where :math:`a` is :attr:`~sensors.FoveatedCameraCfg.cmf_a_deg`, :math:`M` is the cortical distance per degree of
visual angle, and :math:`w` is the cortical distance from the fixation. Samples spaced evenly in :math:`w` are dense
near the gaze center and sparse far from it.

The default ``foveated_style="warped_cartesian_as_grid"`` warps an :math:`N \times N` lattice, with :math:`N` =
:attr:`~sensors.FoveatedCameraCfg.foveated_res`, so that its radius :math:`\rho \in [0, 1]` is proportional to
:math:`w`. The camera publishes the lattice as an upright
``(num_envs, N, N, channels)`` image: the foveated camera's cortical view, where convolutional processing can be performed.

``foveated_style="isotropic"`` yields locally isotropic samples that lie evenly on `fovi <https://nblauch.github.io/fovi>`__'s 3D cortical manifold,
rather than on a 2D image grid, which can be processed with `kNN convolution <https://nblauch.github.io/fovi>`__.
The camera publishes at most :math:`N^2` samples, ``(num_envs, num_samples, 1, channels)``.
The isotropic mode is supported on Newton Warp and OptiX, but is not yet
recommended on the RTX renderers, whose lens textures and post-processing need a 2D grid.

The viewer below shows both styles for an equidistant fisheye or a pinhole camera: the retina's rays on the viewing sphere,
where its samples land in the camera image, and the manifold the samples lie on, the warped grid's flat
:math:`N \times N` lattice or, for isotropic samples, the 3D cortical manifold, which turns like the viewing sphere.

.. raw:: html

   <div class="fovi-viewer" data-fovi-sampling-viewer></div>

Foveated anti-aliasing
----------------------

Foveated rendering results in aliasing that gets worse in the periphery as sampling gets sparser.
Enable anti-aliasing by setting :attr:`~sensors.FoveatedCameraCfg.pool_enabled` to ``True`` to render a denser set of rays and pool their values
into the published retina. This trades performance for quality.

Grid styles pool square windows of the denser lattice. Isotropic samples pool their
:attr:`~sensors.FoveatedCameraCfg.pool_k` nearest photoreceptors, measured along the cortical manifold by default or in
the visual field with :attr:`~sensors.FoveatedCameraCfg.pool_sample_cortex`. :attr:`~sensors.FoveatedCameraCfg.pool_mode`
sets the reduction (average, Gaussian-weighted or max), and segmentation takes each neighbourhood's most common label.

The viewer below shows which photoreceptors feed each pooled sample, on the published 2D grid or, for isotropic
samples, on the 3D cortical manifold.

.. raw:: html

   <div class="fovi-viewer" data-fovi-pooling-viewer data-fov="90" data-cmf-a="2" data-res="16"></div>

Gaze modes
----------

:class:`~mdp.GazeActionCfg` is the action term that steers a foveated camera's gaze in a manager-based task. Its
:attr:`~mdp.GazeActionCfg.mode` sets what the gaze actions turn, two (tilt, pan) actions in every mode but dual gaze:

* ``"software"`` (the default): moves the retina, relative to the camera's optical axis. The camera itself may move, for
  example on a robot's head, with ``mount="tracked"``. This is akin to moving a software sampling grid on a camera
  that is either fixed or not specifically controlled as gaze (e.g. a wrist camera).
* ``"physical"``: moves the joints of a rig that carries the camera. Each action steps the joint targets. The sampling grid
  stays fixed relative to the camera's optical axis.
* ``"hybrid"``: moves the retina quickly, while the rig turns the camera after it by at most
  :attr:`~mdp.GazeRigCfg.max_step_deg` per step. The fixation holds in the world as the head takes over, so the
  camera ends up pointing where it looks.
* ``"dual"`` (experimental): four actions that move the rig's joints and then the retina independently.

When sim-to-real transfer is desired, setting :attr:`~sensors.FoveatedCameraCfg.mask_to_sensor_fov` to ``True`` is
recommended, particularly for ``"software"``, ``"hybrid"``, and ``"dual"``.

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

Stereo vision can be explored in the ``foveated-camera`` example by adding ``--stereo``. The
scene is viewed through two eyes on the head of a Galbot G1. The command below renders the eyes with OVRTX and pooling:

.. code-block:: bash

   uv run --extra fovi --extra ovrtx isaaclab example foveated-camera --stereo --target banana renderer=ovrtx --viz newton env.scene.eye.pool_enabled=True

.. figure:: ../_static/overview/sensors/foveated_camera_galbot_stereo.jpg
   :alt: The Galbot G1 with an eyeball in front of each lens, both lines of sight meeting on the banana, and both eyes'
         cortical views with the banana in the fovea.


Training example
----------------

``IsaacContrib-Cartpole-Camera-Fovi`` uses a 32 × 32 retina and two bounded gaze actions. A pole-tip teacher
supervises the gaze-action means during training. The gaze dimensions use fixed exploration noise.
Select ``presets=depth`` for depth images.

.. code-block:: bash

   uv run --extra fovi --extra rsl-rl isaaclab train --rl_library rsl_rl --task IsaacContrib-Cartpole-Camera-Fovi

This example is intentionally simple.
To extend manager-based tasks, use :class:`~mdp.GazeActionCfg` to move gaze, :func:`~mdp.gaze_state` to
observe it, and :class:`~mdp.gaze_teacher_labels` for optional supervision.
