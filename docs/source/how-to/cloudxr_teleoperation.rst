:orphan:

.. _cloudxr-teleoperation:

Setting up CloudXR and XR Devices
=================================

.. currentmodule:: isaaclab

Isaac Capture streams Isaac Lab to XR headsets through `NVIDIA CloudXR`_. This guide prepares the
workstation and network, connects a headset, and adds Manus gloves or Haptikos exoskeletons. To run
a session, see :ref:`ovxr-teleoperation`. For upstream setup instructions, see the
`Isaac Capture Quick Start
<https://nvidia.github.io/IsaacCapture/main/getting_started/quick_start.html>`_.


.. _cloudxr-teleoperation-prerequisites:

Prerequisites
-------------

You need:

* Isaac Lab installed with the ``ovxr`` extra (see :ref:`ovxr-teleoperation-install`).
* An Ubuntu 24.04 workstation with an x86_64 CPU and an NVIDIA GPU. For 45 FPS with
  120 Hz physics, use an AMD Ryzen Threadripper 7960X or faster CPU, an RTX PRO 6000 or RTX 5090 or
  faster GPU, and 64 GB RAM. For drivers, see the `Technical Requirements
  <https://docs.omniverse.nvidia.com/materials-and-rendering/latest/common/technical-requirements.html>`_.
  NVIDIA driver 595.58.03 and CUDA 12.8 are recommended.
* A Wi-Fi 6 router, preferably dedicated to the headset. The headset and workstation must be
  IP-reachable from one another; many institutional wireless networks block device-to-device
  traffic. See the `CloudXR Network Setup`_ guide.

XR teleoperation is supported on Linux x86_64 only. It is not supported on Windows, aarch64, or DGX
Spark.


.. _teleop-workstation-capability-check:

Workstation Capability Check
----------------------------

When a teleop session starts, Isaac Lab measures the workstation against the requirements below. It
prints any unmet requirement to the terminal and shows it as a dismissible banner in the headset.
The check is advisory and never blocks a session.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Requirement
     - Threshold
   * - CPU single-thread
     - At least 80% of the reference CPU (AMD Ryzen Threadripper 7960X)
   * - CPU governor
     - ``performance``, unless the single-thread score already meets its threshold
   * - CPU boost clock
     - 4.0 GHz
   * - CPU physical cores
     - 8
   * - GPU memory
     - 24 GB
   * - GPU architecture
     - Compute capability 8.9 (Ada) or newer
   * - NVIDIA driver
     - 580 or newer
   * - System memory
     - 60 GiB (a nominal 64 GB machine)
   * - CPU architecture
     - ``x86_64``

CPU single-thread throughput is weighted most heavily because Pink IK and CPU-side physics are
single-thread bound: a machine with fewer, faster cores teleoperates better than one with many slow
cores. Probes that are unavailable, such as ``cpufreq`` inside a container, are reported as skipped.
On a multi-GPU workstation, the GPU checks measure the device selected with ``--device``.

To qualify a machine before setting up a session:

.. code-block:: bash

   uv run --extra teleop python -c "from isaaclab_teleop import check_system_requirements; print(check_system_requirements().format_table())"


.. _install-isaac-teleop:
.. _install-isaac-capture:

Prepare the Workstation
-----------------------

#. Install the system libraries that the CloudXR runtime needs:

   .. code-block:: bash

      sudo apt-get update && sudo apt-get install -y libvulkan1 libbsd0

#. Set the CPU frequency governor to ``performance``:

   .. code-block:: bash

      # cpupower ships in linux-tools; install it if the command is not found
      sudo apt-get install -y linux-tools-common linux-tools-$(uname -r)

      sudo cpupower frequency-set -g performance

   Ubuntu defaults to ``powersave``, which increases Pink IK solve latency and lowers the
   achievable frame rate. Check the setting with
   ``cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor``. It does not survive a reboot;
   make it persistent with a systemd unit or your distribution's ``cpupower`` service.

#. Allow CloudXR traffic through the firewall. The ports depend on the client.

   **Web clients** (Meta Quest 3, Pico 4 Ultra, and browsers using CloudXR.js through the WSS proxy):

   .. code-block:: bash

      sudo ufw allow 49100/tcp   # Signaling (WebRTC)
      sudo ufw allow 47998/udp   # Media stream
      sudo ufw allow 48322/tcp   # WSS proxy (HTTPS)

   **Apple native clients** (CloudXR Framework):

   .. code-block:: bash

      # Signaling (use one based on connection mode)
      sudo ufw allow 48010/tcp   # Standard mode
      sudo ufw allow 48322/tcp   # Secure mode
      # Video
      sudo ufw allow 47998/udp
      sudo ufw allow 48005/udp
      sudo ufw allow 48008/udp
      sudo ufw allow 48012/udp
      # Input
      sudo ufw allow 47999/udp
      # Audio
      sudo ufw allow 48000/udp
      sudo ufw allow 48002/udp

   For full network requirements and Windows firewall instructions, see
   `CloudXR Network Setup <https://docs.nvidia.com/cloudxr-sdk/latest/requirement/network_setup.html#firewall-configuration>`__.

The ``teleop`` extra installs Isaac Capture with its CloudXR runtime; installing the
``isaaclab_teleop`` package on its own does not. For building Isaac Capture from source or plugin
development, see the `Isaac Capture GitHub <https://github.com/NVIDIA/IsaacCapture>`_.


.. _connect-xr-device:

Connect an XR Device
--------------------

Isaac Capture supports several XR headsets. You need only one; choose the tab that matches your
hardware.

.. tab-set::

   .. tab-item:: Meta Quest 3 / Pico 4 Ultra
      :selected:

      .. _connect-quest-pico:

      Meta Quest 3 and Pico 4 Ultra connect through the
      `CloudXR.js <https://docs.nvidia.com/cloudxr-sdk/latest/usr_guide/cloudxr_js/index.html>`_
      WebXR client. The built-in tasks default to the ``cloudxrjs-cloudxr.env`` profile
      (``auto-webrtc``), which is correct for these devices. Pico 4 Ultra requires Pico OS 15.4.4U
      or later and HTTPS mode.

      #. Make sure a teleoperation session is running on the workstation, such as the one in
         :ref:`ovxr-teleoperation-live`. The CloudXR runtime and WSS proxy start with the session.

      #. Open the browser on your headset and navigate to the hosted CloudXR.js client:
         `<https://nvidia.github.io/IsaacCapture/client/release-1.7.x/>`_.

         The client URL is versioned: ``release-1.7.x`` matches the ``isaaccapture`` version pinned
         by the ``teleop`` extra in the root ``pyproject.toml``. You can also open the client in a
         desktop browser to test it before using a headset.

      #. Enter the IP address of your Isaac Lab workstation in the **Server IP** field.

      #. Accept the WSS proxy's self-signed certificate. Click the
         **Click https://<ip>:48322/ to accept cert** link on the page.

         .. image:: ../_static/setup/cloudxr_accept_cert.jpg
            :alt: CloudXR.js certificate acceptance link
            :align: center
            :width: 400

         A new tab opens with a **"Your connection is not private"** warning. Click **Advanced**,
         then click **Proceed to <ip> (unsafe)**.

         .. image:: ../_static/setup/cloudxr_accept_cert_not_private.jpg
            :alt: Browser privacy warning for self-signed certificate
            :align: center
            :width: 500

         The browser shows a **"Certificate Accepted"** page. Close this tab and return to the
         CloudXR.js client page.

         .. image:: ../_static/setup/cloudxr_accept_cert_accepted.jpg
            :alt: Certificate accepted confirmation page
            :align: center
            :width: 400

      #. Click **Connect** to begin teleoperation.

      For advanced configuration and troubleshooting, see the
      `CloudXR.js User Guide <https://docs.nvidia.com/cloudxr-sdk/latest/usr_guide/cloudxr_js/index.html>`_.

   .. tab-item:: Apple Vision Pro

      .. _use-apple-vision-pro:

      Apple Vision Pro connects through the native `Isaac XR Teleop Sample Client`_ app. It tracks
      hands rather than motion controllers, so pair it with a hand-tracking task. It also requires
      the ``auto-native`` device profile; pass the ``avp`` shorthand when starting the session:

      .. code-block:: bash

         uv run --extra ovxr isaaclab teleop run \
             --task IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs \
             --device cpu physics=ovphysx --ovxr \
             --cloudxr_env avp

      See :ref:`isaac-teleop-cloudxr-profiles` for the shipped profiles.

      .. _build-apple-vision-pro:

      .. rubric:: Build and Install the Client App

      You need:

      * Apple Vision Pro with visionOS 26, Apple M3 Pro chip (11-core CPU), 16 GB unified memory
      * An Apple Silicon Mac with macOS Sequoia 15.6+ and Xcode 26.0

      On your Mac:

      #. Clone the `Isaac XR Teleop Sample Client`_ repository:

         .. code-block:: bash

            git clone git@github.com:isaac-sim/isaac-xr-teleop-sample-client-apple.git

      #. Check out the version that matches your Isaac Lab version:

         +-------------------+---------------------+
         | Isaac Lab Version | Client App Version  |
         +-------------------+---------------------+
         | 3.0               | v3.0.0              |
         +-------------------+---------------------+
         | 2.3               | v2.3.0              |
         +-------------------+---------------------+

         .. code-block:: bash

            git checkout <client_app_version>

      #. Follow the README in the repository to build and install the app on your Apple Vision
         Pro.

      .. _teleoperate-apple-vision-pro:

      .. rubric:: Teleoperate with Apple Vision Pro

      #. Start the session on your workstation with the command above and wait for CloudXR to
         start.

      #. Check connectivity from your Mac before wearing the headset:

         .. code:: bash

            nc -vz <isaac-lab-ip> 48010

         The command reports ``Connection to <ip> port 48010 [tcp/*] succeeded!``.

      #. Open the Isaac XR Teleop Sample Client on the Apple Vision Pro.

         .. figure:: ../_static/setup/cloudxr_avp_connect_ui.jpg
            :align: center
            :figwidth: 50%
            :alt: Apple Vision Pro connect UI

      #. Enter the IP address of your Isaac Lab workstation and click **Connect**. After a brief
         period, the simulation appears in the headset with teleoperation controls.

         .. figure:: ../_static/setup/cloudxr_avp_teleop_ui.jpg
            :align: center
            :figwidth: 50%
            :alt: Apple Vision Pro teleop UI

      #. Click **Play** to begin teleoperating. Use **Play**, **Stop**, and **Reset** to control
         the session. For bimanual tasks, visionOS Voice Control enables hands-free control:
         turn on **Settings** > **Accessibility** > **Voice Control**, enable **<item name>**
         under **Commands** > **Basic Navigation**, then say "Play", "Stop", or "Reset".

      #. Teleoperate the robot by moving your hands.

         .. figure:: https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/imitation_learning/teleop/cloudxr_bimanual_teleop.gif
            :align: center
            :alt: Bimanual dexterous teleoperation with CloudXR

         If the IK solver fails, an error message appears in the headset. Click **Reset** to
         return the robot to its original pose and continue.

         .. figure:: ../_static/setup/cloudxr_avp_ik_error.jpg
            :align: center
            :figwidth: 80%
            :alt: IK error message in XR device

      #. Click **Disconnect** when finished.


.. _manus-vive-handtracking:

Manus Gloves
------------

Manus gloves provide high-fidelity finger tracking through the Manus SDK, which helps when optical
hand tracking is occluded or not precise enough. Glove data flows through the same hand-tracking
API as headset optical tracking, so pair the gloves with a hand-tracking task such as
``IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs``; the same retargeters work with both.

Prerequisites
~~~~~~~~~~~~~

* **Manus gloves and dongle with a Manus SDK license.**

* **The** ``manus_hand_plugin`` **plugin, built from Isaac Capture source.** The plugin streams glove
  data alongside the simulation. It is not shipped with Isaac Lab or the ``isaaccapture`` package; it
  exists only after you build the `Isaac Capture <https://github.com/NVIDIA/IsaacCapture>`_
  repository. If ``install/plugins/manus/manus_hand_plugin`` does not exist in your Isaac Capture
  checkout, this step is not complete.

  #. Clone Isaac Capture and check out the release branch that matches the ``isaaccapture`` version
     pinned by Isaac Lab's ``teleop`` extra, so the plugin's wire format matches:

     .. code-block:: bash

        git clone https://github.com/NVIDIA/IsaacCapture.git
        cd IsaacCapture
        git checkout release/1.7.x

  #. Install the build tools and ``uv`` listed in the Isaac Capture `build prerequisites`_.

  #. On the host machine, outside any container, grant access to the Manus dongle. udev rules are
     processed by ``systemd-udevd``, which does not run inside Docker:

     .. code-block:: bash

        cd src/plugins/manus
        ./install_udev_rules.sh
        # then unplug and replug the Manus dongle

  #. Download the Manus SDK and its dependencies, then build and install the plugin and its
     diagnostic tool:

     .. code-block:: bash

        cd /path/to/IsaacCapture/src/plugins/manus
        ./install_manus.sh

  #. Verify the build and glove tracking with the diagnostic tool, which opens a
     **MANUS Data Visualizer** window. Only one process can hold the Manus SDK connection, so stop
     the tool before starting the plugin:

     .. code-block:: bash

        cd /path/to/IsaacCapture
        ./install/bin/manus_hand_tracker_printer

  See the `Manus plugin documentation`_ for manual installation, the data-path reference, and
  troubleshooting.

* **A Meta Quest 3 or Pico 4 Ultra controller per hand** for wrist positioning. Clip each controller
  into the Universal Mount on the back of the glove's wrist strap, so the controller's grip pose
  places the wrist while the glove tracks the fingers. See
  `Wrist Positioning -- Controllers vs Optical Hand Tracking`_.

  .. list-table::
     :widths: 50 50

     * - .. figure:: ../_static/setup/manus_controller_mount_left.jpg
            :align: center
            :width: 90%
            :alt: Meta Quest 3 controller mounted on the left MANUS glove's Universal Mount

            Left glove
       - .. figure:: ../_static/setup/manus_controller_mount_right.jpg
            :align: center
            :width: 90%
            :alt: Meta Quest 3 controller mounted on the right MANUS glove's Universal Mount

            Right glove

Run with Manus gloves
~~~~~~~~~~~~~~~~~~~~~

#. Create a CloudXR profile with push devices enabled. The shipped profiles disable them for
   headset optical hand tracking:

   .. code-block:: bash

      cp $(uv run --extra ovxr python -c \
          "from isaaclab_teleop import CLOUDXR_JS_ENV; print(CLOUDXR_JS_ENV)") ~/manus.env
      sed -i 's/NV_CXR_ENABLE_PUSH_DEVICES=0/NV_CXR_ENABLE_PUSH_DEVICES=1/' ~/manus.env

#. Start the session with that profile:

   .. code-block:: bash

      uv run --extra ovxr isaaclab teleop run \
          --task IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs \
          --device cpu physics=ovphysx --ovxr \
          --cloudxr_env ~/manus.env

#. After the CloudXR runtime starts, start the plugin in a separate terminal. Sourcing the
   environment file that the runtime writes points the OpenXR loader at CloudXR:

   .. code-block:: bash

      cd /path/to/IsaacCapture
      source ~/.cloudxr/run/cloudxr.env
      ./install/plugins/manus/manus_hand_plugin

   The plugin enables hand injection, flex-sensor push, and haptic read by default. Select data
   paths with ``--datasets=``, for example ``--datasets=human`` for the skeleton only; see the
   `Manus plugin documentation`_.

#. Put on the gloves and headset, connect the headset as described in :ref:`connect-xr-device`, and
   press **Play**. The gloves need no separate pairing: their tracking replaces the headset's hand
   tracking on the same OpenXR path.

See :ref:`isaac-teleop-cloudxr-profiles` for more on custom profiles.


.. _haptikos-quest-handtracking:

Haptikos Exoskeletons with Quest
--------------------------------

The `Haptikos plugin <https://github.com/NVIDIA/IsaacCapture/tree/release/1.7.x/src/plugins/haptikos>`_
combines controller wrist poses with exoskeleton finger tracking from the Haptikos Core App and
pushes hand joints into the OpenXR runtime. Isaac Lab receives them through Isaac Capture's standard
hand-tracking input, so no Haptikos-specific Isaac Lab device is needed. The plugin supports Linux
and has been tested with Meta Quest headsets.

Build the plugin
~~~~~~~~~~~~~~~~

The plugin is built from Isaac Capture source. Check out the release branch that matches Isaac
Lab's ``isaaccapture`` pin, obtain the `Haptikos Robotics API <https://github.com/Haptikostech/HaptikosAPI>`_,
and copy its ``HaptikosCpp_API_Shared`` directory into ``src/plugins/haptikos``; the C++ API is
required even without haptic feedback. See the
`plugin's setup instructions <https://github.com/NVIDIA/IsaacCapture/tree/release/1.7.x/src/plugins/haptikos>`_
for account and licensing requirements. Install the build tools and ``uv`` listed in the Isaac
Capture `build prerequisites`_ first.

.. code-block:: bash

   git clone https://github.com/NVIDIA/IsaacCapture.git
   cd IsaacCapture
   git checkout release/1.7.x
   # Copy HaptikosCpp_API_Shared to src/plugins/haptikos before building.
   cmake -S . -B build -DENABLE_CLANG_FORMAT_CHECK=OFF
   cmake --build build --target haptikos_hands_plugin --parallel 4

Run with Haptikos exoskeletons
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#. Attach a controller to each exoskeleton with the included mount, and calibrate the exoskeleton
   forward direction against the headset. Keep the Haptikos Core App, exoskeletons, and controllers
   active.

#. Create a CloudXR profile with push devices enabled and start the session with it:

   .. code-block:: bash

      cp $(uv run --extra ovxr python -c \
          "from isaaclab_teleop import CLOUDXR_JS_ENV; print(CLOUDXR_JS_ENV)") ~/haptikos.env
      sed -i 's/NV_CXR_ENABLE_PUSH_DEVICES=0/NV_CXR_ENABLE_PUSH_DEVICES=1/' ~/haptikos.env

      uv run --extra ovxr isaaclab teleop run \
          --task IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs \
          --device cpu physics=ovphysx --ovxr \
          --cloudxr_env ~/haptikos.env

#. After the CloudXR runtime starts, start the plugin in a separate terminal:

   .. code-block:: bash

      cd /path/to/IsaacCapture
      source ~/.cloudxr/run/cloudxr.env
      ./build/src/plugins/haptikos/haptikos_hands_plugin

#. Connect the Quest as described in :ref:`the Quest/Pico connection steps <connect-quest-pico>`, then
   start teleoperation from the headset.


.. _cloudxr-teleoperation-troubleshooting:

Troubleshooting
---------------

``A CloudXR runtime is already serving ~/.cloudxr/run``
   Another teleoperation session is still running, or a CloudXR service is, such as one started
   with ``python -m isaaccapture.cloudxr.service start``. Isaac Lab stops the runtime a session
   starts when that session ends, and leaves a service that was already running alone. Close the
   other session or stop the service, then start again:

   .. code-block:: bash

      uv run --no-sync python -m isaaccapture.cloudxr.service stop

``ERROR_STREAMSDK_PORT_UNAVAILABLE`` or port 49100 already in use
   Another CloudXR runtime holds the WebRTC signaling port. Identify the process, confirm it is safe
   to stop, and try a graceful ``kill`` before ``kill -9``:

   .. code-block:: bash

      ss -tlnp | grep 49100  # or: lsof -i :49100
      kill $(lsof -ti tcp:49100)       # SIGTERM first
      kill -9 $(lsof -ti tcp:49100)    # only if it is still running

   Alternatively, set a different port with the ``NV_CXR_SERVER_PORT`` environment variable.

The headset browser shows **"This site can't be reached"** on the certificate page
   Port 48322 is not open on the workstation firewall; see :ref:`install-isaac-teleop`.

See :ref:`isaac-teleop-known-issues` for OpenXR runtime messages.


.. _run-isaac-lab-with-the-cloudxr-runtime:

Run with Kit XR (Deprecated)
----------------------------

.. warning::

   Kit XR (``--xr`` with Isaac Sim) is deprecated. Use :ref:`OVXR <ovxr-teleoperation>`; see
   :ref:`ovxr-teleoperation-migrate-from-kit`.

Kit XR renders the stereo view through Isaac Sim. It needs the ``isaacsim`` extra and the Isaac Sim
PhysX backend:

.. code-block:: bash

   uv run --extra teleop,isaacsim isaaclab teleop run \
       --task IsaacContrib-PickPlace-Locomanipulation-G1-Abs \
       --visualizer kit --xr physics=isaacsim_physx

On the first launch, Isaac Sim asks you to accept the NVIDIA Omniverse License Agreement in the
terminal; type ``Yes`` and press **Enter**. If the script seems to hang, check the terminal for this
prompt.

Then in the Isaac Sim UI:

#. In the **XR** panel, set **Selected Output Plugin** to **OpenXR** and **OpenXR Runtime** to
   **System OpenXR Runtime**.

   .. figure:: ../_static/setup/cloudxr_ar_panel.jpg
      :align: center
      :figwidth: 50%
      :alt: Isaac Sim UI: XR Panel

#. Click **Start XR**. The viewport status bar shows "Waiting for connection" until a headset
   connects and playback begins.

   .. figure:: ../_static/setup/cloudxr_viewport.jpg
      :align: center
      :figwidth: 100%
      :alt: Isaac Lab viewport showing "Waiting for connection" status after clicking Start XR

#. Connect your headset as described in :ref:`connect-xr-device`.

To run without a local window, omit ``--visualizer``. The XR session then starts automatically and
streams as soon as a CloudXR client connects.

Run with Docker
~~~~~~~~~~~~~~~

Kit XR teleoperation runs in a single Isaac Lab container; do not use the multi-container Docker
Compose setup from Isaac Lab 2.x. The CloudXR runtime starts automatically with the teleop script.

The container uses host networking, so the host firewall governs whether headsets can reach it.
Apply the firewall rules from :ref:`install-isaac-teleop` on the host before starting the container.

Isaac Lab Docker images run as a non-root user (uid/gid 1000). If XR teleoperation fails with
``PermissionError: [Errno 13] Permission denied: '/root/.local/share/ov/data/exts'``, make the
container's persistent storage writable by that user:

* **Docker Compose volumes:** recreate them with
  ``docker compose --file docker-compose.yaml --profile base --env-file .env.base down --volumes``,
  or keep cached data with
  ``docker run --rm -v docker_isaac-data:/data alpine chown -R 1000:1000 /data``. See
  :ref:`deployment-docker`.
* **Bind mounts:** create the host directories and ``sudo chown -R 1000:1000`` them first.

Then run the teleop script in the container, for example to record demonstrations:

.. code-block:: bash

   uv run --extra teleop,isaacsim isaaclab teleop record \
       --task IsaacContrib-PickPlace-Locomanipulation-G1-Abs \
       --num_demos 5 --dataset_file ./datasets/dataset.hdf5 \
       --xr --visualizer kit physics=isaacsim_physx

In the Isaac Sim UI, set the XR panel to **System OpenXR Runtime** and click **Start XR**, or omit
``--visualizer kit`` to start the session automatically.

.. admonition:: Next Steps

   * **Run an XR session**: :ref:`ovxr-teleoperation`
   * **Devices, retargeting, and control schemes**: :ref:`isaac-teleop-feature`
   * **Teleoperation for imitation learning**: :ref:`teleoperation-imitation-learning`
   * **API reference**: :ref:`isaaclab_teleop-api`


..
  References
.. _`NVIDIA CloudXR`: https://developer.nvidia.com/cloudxr-sdk
.. _`Isaac XR Teleop Sample Client`: https://github.com/isaac-sim/isaac-xr-teleop-sample-client-apple
.. _`CloudXR Network Setup`: https://docs.nvidia.com/cloudxr-sdk/latest/requirement/network_setup.html
.. _`build prerequisites`: https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#one-time-setup
.. _`Manus plugin documentation`: https://nvidia.github.io/IsaacCapture/main/device/manus.html
.. _`Wrist Positioning -- Controllers vs Optical Hand Tracking`: https://nvidia.github.io/IsaacCapture/main/device/manus.html#wrist-positioning-controllers-vs-optical-hand-tracking
