:orphan:

.. _ovxr-teleoperation:
.. _kitless-xr:

Teleoperating with an XR Headset (OVXR)
=======================================

.. currentmodule:: isaaclab

OVXR streams an Isaac Lab scene to an XR headset without Isaac Sim. OVRTX renders the scene from
an OVStage, and `Isaac Capture <https://github.com/NVIDIA/IsaacCapture>`__ provides tracking,
retargeting, and the CloudXR stream. Use it for live teleoperation, demonstration recording, and
MCAP replay with OvPhysX or Newton physics.

OVXR is the default XR workflow. It supports Linux x86-64 and ``--num_envs 1`` only. The Kit XR workflow
(``--xr``) is deprecated; see :ref:`ovxr-teleoperation-migrate-from-kit`.

.. tip::

   No headset? Start with :ref:`keyboard-teleoperation`.


.. _ovxr-teleoperation-prerequisites:

Prerequisites
-------------

You need:

* A workstation that meets the :ref:`CloudXR prerequisites <cloudxr-teleoperation-prerequisites>`
  and is prepared as described in :ref:`install-isaac-teleop` (system libraries, CPU governor, and
  firewall ports).
* A supported XR client: a headset or the CloudXR.js browser client set up as described in
  :ref:`connect-xr-device`, including the certificate step. The
  `Isaac Capture Quick Start <https://nvidia.github.io/IsaacCapture/main/teleop/quick_start.html#connect-an-xr-headset>`__
  also covers the desktop IWER client.
* The `CloudXR license <https://github.com/NVIDIA/IsaacCapture/blob/main/deps/cloudxr/CLOUDXR_LICENSE>`__
  accepted. The first start asks for it interactively; set ``ISAACLAB_CXR_ACCEPT_EULA=1`` to accept it
  for a run without a terminal (see :ref:`isaac-teleop-cloudxr-profiles`).


.. _ovxr-teleoperation-install:

Install OVXR
------------

The ``ovxr`` extra adds the OVXR session, camera panels, and desktop mirror to the Isaac Capture
release pinned by the ``teleop`` extra, plus compatible OVRTX, OVStage, and OVPhysX packages. It
includes the ``teleop`` and ``ov`` extras and can be installed alongside ``isaacsim`` and ``viser``.

From the Isaac Lab repository root:

#. Install the ``ovxr`` selection with Python 3.12:

   .. code-block:: bash

      uv sync --python 3.12 --locked --extra ovxr

#. Verify that Isaac Capture and OVXR import:

   .. code-block:: bash

      uv run --no-sync python -c 'from isaaccapture.ovxr_session_manager import OvxrSession; import importlib.metadata as m; print(m.version("isaaccapture"), m.version("ovxr"))'

Stop running applications before changing the dependency selection, and do not modify the lockfile
or the repository's dependency overrides.


.. _ovxr-teleoperation-live:

Run Bimanual Teleoperation
--------------------------

This example teleoperates the Unitree G1 humanoid with two motion controllers: the grip poses drive
the arms, the trigger and squeeze buttons close the TriHand fingers, the left thumbstick drives
the base, and the right thumbstick turns and sets hip height.

#. Start the session:

   .. code-block:: bash

      uv run --extra ovxr isaaclab teleop run \
          --task IsaacContrib-PickPlace-Locomanipulation-G1-Abs \
          --device cpu physics=ovphysx --ovxr

   ``--ovxr`` starts CloudXR with the ``cloudxrjs`` profile for Meta Quest 3, Pico 4 Ultra, and
   browser clients. Apple Vision Pro tracks hands rather than controllers: use the hand-tracking
   task ``IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs`` and add ``--cloudxr_env avp``.

#. Wait for the renderer to attach. The first start compiles shaders, and other rendering
   processes on the same GPU slow attachment, so it can take several minutes. A cold start prints:

   .. code-block:: text

      [INFO]: Starting the OVXR renderer. A first start compiles shaders and a busy GPU slows it; either can take several minutes and cannot be interrupted. Connect a client only after the renderer reports it is ready.
      [INFO]: Preparing the OVXR Stage...
      [INFO]: Still preparing the OVXR renderer (30 s).
      ...
      [_service] CloudXR runtime process started ...
      [INFO]: OVXR renderer ready after 424 s. An XR client can connect once the CloudXR WSS proxy is listening.
      [wss] WSS proxy listening on port 48322

   Nothing else is printed between progress lines while shaders compile; the progress lines show
   that the process is alive. A later start with a warm cache is ready in seconds and prints no
   progress lines. If attachment fails or the application shuts down during startup, no ready line
   appears. Connect once ``WSS proxy listening`` appears. Ctrl+C takes effect only after attachment
   completes.

#. Connect your headset as described in :ref:`connect-xr-device`.

#. Press **Play** in the client to start teleoperating, and **Reset** to reset the environment.
   Pause and resume are available only on clients that expose them.

If startup fails with ``A CloudXR runtime is already serving ~/.cloudxr/run``, see
:ref:`cloudxr-teleoperation-troubleshooting`.

For the desktop IWER client, select **VR** and set **Reference Space** to **local-floor** under
**Teleoperator adjustment** before connecting. Between trials, end the previous XR session and
reload the client page before reconnecting, then recheck both settings. If the main view is blank
or below the scene while the camera panel works, check this client origin before changing the
renderer.

Other tasks
~~~~~~~~~~~

Replace the task in the command above with any of these:

.. list-table::
   :header-rows: 1
   :widths: 46 18 36

   * - Task
     - Input
     - Physics selectors
   * - ``IsaacContrib-PickPlace-Locomanipulation-G1-Abs``
     - Controllers
     - ``ovphysx``, ``newton_mjwarp``
   * - ``IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs``
     - Controllers
     - ``ovphysx``, ``newton_mjwarp``
   * - ``IsaacContrib-PickPlace-GR1T2-Abs``
     - Hand tracking
     - ``ovphysx``, ``newton_mjwarp``
   * - ``IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs``
     - Hand tracking
     - ``ovphysx``, ``newton_mjwarp``
   * - ``IsaacContrib-Stack-Cube-SO101-IK-Abs-v0``
     - Right controller
     - ``ovphysx``

Use ``--device cuda:0 physics=newton_mjwarp`` for Newton. See
:ref:`isaac-teleop-env-control-reference` for each task's controls.

The SO-101 IK task uses a right-controller grip clutch: squeeze the grip to drive the arm, release it
to stop, and squeeze again to continue from the current pose. The trigger closes the gripper. The
task resets to a fixed nominal pose.

Session options
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Option
     - Effect
   * - ``--ovxr_session_mode {ar,vr}``
     - OpenXR session mode. Defaults to ``ar``; ``vr`` gives an opaque background.
   * - ``--ovxr_step_hz HZ``
     - Control rate. Defaults to the environment step rate, ``1 / (sim.dt * decimation)``, so
       simulation time targets real time and recordings keep the operator's pace. ``0`` leaves
       control unthrottled. Does not change physics ``dt`` or decimation.
   * - ``--ovxr_desktop_mirror``
     - Open a local mirror window. Off by default. See :ref:`ovxr-teleoperation-camera-panels`.
   * - ``--enable_debug_visualization``
     - Show hand-joint markers and controller aim axes in the headset and mirror views. They are
       excluded from sensor images.
   * - ``--cloudxr_env``
     - CloudXR profile: ``cloudxrjs`` (default), ``avp``, or a custom ``.env`` file. See
       :ref:`isaac-teleop-cloudxr-profiles`.
   * - ``--ovrtx_active_cuda_gpus``
     - Rendering GPUs. See :ref:`ovxr-teleoperation-split-gpus`.

A host that cannot keep up with the control rate runs slower than real time; slow steps are not
caught up. The first run of a task also compiles RTX shaders and Newton or Warp kernels, so it
starts more slowly than later runs.


.. _ovxr-teleoperation-record:

Record Demonstrations
---------------------

.. code-block:: bash

   uv run --extra ovxr isaaclab teleop record \
       --task IsaacContrib-PickPlace-Locomanipulation-G1-Abs \
       --device cpu physics=ovphysx --ovxr \
       --dataset_file ./datasets/g1_locomanip.hdf5 --num_demos 5

``record --ovxr`` writes HDF5 demonstrations through the same OVXR session as live teleoperation
and takes the same session, camera-panel, and desktop-mirror options; ``--ovxr_step_hz`` replaces
``--step_hz``. Recording starts with the client's **Play** control. Resets between attempts keep
the simulator instead of rebuilding it. Instructions are logged because no Kit window opens.

Recording keeps the task's cameras, so the demonstrations include their observations, for example
for VLA training. Record on a CUDA device to keep them:

.. code-block:: bash

   uv run --extra ovxr isaaclab teleop record \
       --task IsaacContrib-PickPlace-GR1T2-Abs \
       --device cuda:0 physics=ovphysx renderer=ovrtx --ovxr \
       --dataset_file ./datasets/gr1t2_pick_place.hdf5 --num_demos 5

Camera recording has these limits:

* OVRTX cameras, which GR1T2 and G1 use by default, need a CUDA simulation device. With
  ``--device cpu`` the session removes them, logs a warning naming them, and records without them.
* OVRTX cameras also need the session to render on the simulation GPU alone. When
  ``--ovrtx_active_cuda_gpus`` selects other GPUs, the session removes them the same way.
* Rendering the cameras every step slows recording. When the demonstrations do not need camera
  data, record with ``--device cpu`` or ``--disable_external_cameras``.
* A camera selected with ``--ovxr_camera_feed`` renders as a headset panel and is not recorded.

Add ``--mcap_record_path`` to also capture the session's tracker and control input for MCAP replay.
Replay the HDF5 file with ``isaaclab teleop replay`` and the same ``physics=`` selector. Replay keeps
the task's cameras, and GR1T2 and G1 render their ``robot_pov_cam`` with OVRTX, which needs a CUDA
simulation device. Also select ``renderer=ovrtx`` for these cameras on this release. Replay these
tasks with ``--device cuda:0``, even when they were recorded with ``--device cpu``:

.. code-block:: bash

   uv run --extra ovxr isaaclab teleop replay \
       --task IsaacContrib-PickPlace-GR1T2-Abs \
       --device cuda:0 physics=ovphysx renderer=ovrtx \
       --dataset_file ./datasets/gr1t2_pick_place.hdf5 --viz newton

Physics on ``cuda:0`` does not reproduce physics on ``cpu`` exactly, so a contact-rich demonstration
recorded on the CPU can fail on replay.

To generate more demonstrations and train a policy from them, see
:ref:`teleoperation-imitation-learning`.


.. _ovxr-teleoperation-mcap-replay:

Replay an MCAP Capture
----------------------

.. code-block:: bash

   uv run --extra ovxr python scripts/environments/teleoperation/teleop_replay_agent.py \
       --task IsaacContrib-PickPlace-GR1T2-Abs \
       --device cpu physics=ovphysx --ovxr \
       --replay_file /absolute/path/to/session.mcap

MCAP supplies tracker and control input; the connected headset supplies the view. Playback waits
for recorded START messages, including after a recorded RESET; reset does not rewind recorded
input. A recorded STOP, task success or failure, or ``--max_replay_duration_s`` ends the run.

Without ``--ovxr``, the replay runs headless, which suits automated success checks. Each step
consumes exactly one recorded frame, so the replay runs as fast as the simulator allows. A task that
sets ``target_frame_prim_path``, such as ``IsaacContrib-Stack-Cube-SO101-IK-Abs-v0``, cannot replay
headless without Kit; use ``--ovxr``.

Other replay options:

* ``--require_hand_replay_data`` ends the run at the end of the capture's hand data and reports
  success when the applied actions changed. This checks that a capture plays back in full without
  relying on the task's success condition. Captures without a two-hand frame are rejected.
* ``--start_on_replay`` starts automatically at startup and after RESET, for older captures that
  were started locally without recorded START messages.


.. _ovxr-teleoperation-camera-panels:

Show Camera Panels and the Desktop Mirror
-----------------------------------------

Select up to three task cameras to show as head-locked panels in the headset:

.. code-block:: bash

   uv run --extra ovxr isaaclab teleop run --ovxr \
       --task IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs \
       --device cpu physics=ovphysx presets=rgb \
       --ovxr_camera_feed robot_pov_cam left_wrist_cam right_wrist_cam

* Panel cameras must be enabled in the task's ``xr_camera_feeds``; panels use the size, gap, and
  distance of its ``xr_camera_feed_layout``. See :ref:`isaac-teleop-xr-camera-feedback`.
* GR1T2 and G1 tasks provide ``robot_pov_cam``. Fixed-base G1 adds ``left_wrist_cam`` and
  ``right_wrist_cam`` with ``presets=rgb``. SO-101 declares no panel camera; use the desktop mirror.
* ``--ovxr_camera_feed_fps`` limits panel updates. The selection is fixed when the session starts.
* Panels use the headset renderer and do not need a desktop display. They show no label; a feed's
  ``label`` and DLSS settings apply to Kit panels only.
* Selected cameras feed the panels only. Their policy image observations are removed, even with
  ``presets=rgb``, so OVXR does not render each camera twice.

The desktop mirror shows completed eye or camera images on the workstation:

* Enable it with ``--ovxr_desktop_mirror``; limit its rate with ``--ovxr_desktop_mirror_fps``.
* It needs a GPU-backed desktop session with Vulkan. OVUI's default Vulkan backend needs no
  ``OMNIUI_BACKEND`` setting; remove conflicting backend settings before OVUI initializes.
* It opens after the first submitted XR image, and closing it stops the application.
* Eye images exclude the OpenXR camera panels; select a camera product in the mirror to inspect a
  feed. The mirror lists each camera by its sensor name.

Headset rendering still uses the GPU and works with ``DISPLAY`` unset when the mirror is disabled.


.. _ovxr-teleoperation-split-gpus:

Split Physics and Rendering Across GPUs
---------------------------------------

For GPU-intensive physics, select the physics device with ``--device`` and the rendering GPUs with
``--ovrtx_active_cuda_gpus``. The option is available in ``isaaclab teleop run`` and ``record``,
not in MCAP replay.

#. Check that PCIe peer copies return correct values in both directions on this host, with the
   application's ``CUDA_VISIBLE_DEVICES`` selection:

   .. code-block:: bash

      uv run --extra ovxr python -m isaaclab_teleop.tools.check_cuda_peer --devices cuda:0 cuda:1

   The check copies test patterns both ways through the renderer's geometry-publication path and
   exits nonzero on a transfer error or a value mismatch. It covers only those copies, not
   rendering, physics, or performance. If it fails, keep physics, rendering, and the compositor on
   one GPU; see NVIDIA's
   `bare-metal Linux IOMMU limitation for PCIe peer copies <https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#host-iommu-hardware-pci-access-control-services-and-vms>`__.

#. Start the session with physics and rendering on different GPUs:

   .. code-block:: bash

      uv run --extra ovxr isaaclab teleop run --ovxr \
          --task IsaacContrib-PickPlace-GR1T2-Abs \
          physics=newton_mjwarp --device cuda:1 \
          --ovrtx_active_cuda_gpus 0

#. Align CloudXR's ``NV_CXR_GPU_INDEX_CUDA`` with the rendering GPU, and check the physical GPU
   identities in the runtime logs. ``CUDA_VISIBLE_DEVICES`` can remap CUDA ordinals.

By default, GPU physics and rendering use the same CUDA device. The rendering GPU selection is fixed
for the process, so start a new process to change it. For how the renderer copies data between
GPUs, see the `OVXR adapter notes <https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_teleop/docs/OVXR_ADAPTER.md>`__.


.. _ovxr-teleoperation-migrate-from-kit:

Migrate from Kit XR
-------------------

Kit XR (``--xr`` with Isaac Sim) is deprecated. Most of the teleoperation and
imitation-learning workflow has an OVXR equivalent. Install the ``ovxr`` extra instead of
``isaacsim`` (add ``mimic`` for the imitation-learning scripts), then:

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Step
     - Kit XR (deprecated)
     - OVXR
   * - Teleoperate
     - ``isaaclab teleop run --xr``
     - ``isaaclab teleop run --ovxr``
   * - Record demonstrations
     - ``isaaclab teleop record --xr``
     - ``isaaclab teleop record --ovxr``
   * - Replay demonstrations
     - ``isaaclab teleop replay``
     - Same command; add ``renderer=ovrtx`` and ``--device cuda:0`` for an RTX camera.
   * - Replay an MCAP capture
     - ``teleop_replay_agent.py``
     - ``teleop_replay_agent.py --ovxr``
   * - Annotate, generate (Mimic)
     - ``annotate_demos.py``, ``generate_dataset.py``
     - Same commands with ``physics=...``.
   * - Train, play (robomimic)
     - ``train.py``, ``play.py``
     - Same commands; ``play.py`` takes ``physics=...``.

``--ovxr`` and ``--xr`` select separate XR runtimes and are mutually exclusive. Isaac Sim PhysX
(``physics=isaacsim_physx``) requires Kit and therefore ``--xr``.

These tasks do not support OVXR yet and still need Kit XR: ``IsaacContrib-Stack-Cube-Franka-IK-Abs``,
``IsaacContrib-NutPour-GR1T2-Pink-IK-Abs``, ``IsaacContrib-ExhaustPipe-GR1T2-Pink-IK-Abs``,
``IsaacContrib-PickPlace-G1-InspireFTP-Abs``, ``IsaacContrib-Stack-Cube-SO101-Joint-Teleop-v0`` with a
headset, and the G1 locomanipulation SDG task. Run them with Isaac Sim installed and ``--xr``, as in
:ref:`run-isaac-lab-with-the-cloudxr-runtime`.

Differences to plan for:

* OVXR records camera observations on a CUDA device; with ``--device cpu`` it removes OVRTX
  cameras and records without them. Live teleoperation runs without cameras. Task cameras that
  render through Isaac Sim RTX need ``renderer=ovrtx`` when a script keeps them.
* OVXR camera panels are head-locked and unlabelled; Kit Scene UI panel options, such as DLSS
  settings and scene partitioning, do not apply.
* There is no local window by default; add ``--ovxr_desktop_mirror`` for one.
* To restart an OVXR session, start the command again.
