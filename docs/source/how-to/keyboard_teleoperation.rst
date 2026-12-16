:orphan:

.. _keyboard-teleoperation:

Teleoperating a Robot Arm with a Keyboard
=========================================

.. currentmodule:: isaaclab

Teleoperate a Franka arm with a keyboard to stack cubes, then record the session as demonstrations.
This is the quickest way to try teleoperation in Isaac Lab: it needs no headset and no Isaac Sim.
The keyboard drives the end effector through relative differential inverse kinematics (IK), and
`Isaac Capture <https://github.com/NVIDIA/IsaacCapture>`__ turns key presses into actions, the
same way it handles XR headsets.

Teleoperation requires Linux. The ``teleop`` extra installs Isaac Capture, and the ``ov`` extra
installs the default OvPhysX physics.


.. _keyboard-teleoperation-run:

Run the Session
---------------

#. Start the cube-stacking task with keyboard input and the Newton viewer:

   .. code-block:: bash

      uv run --extra teleop,ov isaaclab teleop run \
          --task IsaacContrib-Stack-Cube-Franka-IK-Rel \
          --teleop_device keyboard --visualizer newton

   The terminal lists the session controls and the selected device's motion and gripper controls.

#. Click the viewer window so it receives key presses.

#. Move the end effector with the keys below and press ``K`` to open or close the gripper. Stack
   the cubes blue (bottom), red (middle), green (top).

#. Press ``R`` to reset the scene. The reset also pauses teleoperation; press ``B`` to resume. To
   stop, close the viewer window or press Ctrl+C in the terminal.

When no CloudXR runtime is serving, a session starts one with a headset-free profile for Isaac
Capture's OpenXR session and stops it when the session ends. If a CloudXR service is already
running, the session uses that one and leaves it running; stop it before you start an
:ref:`OVXR session <ovxr-teleoperation>` (see :ref:`cloudxr-teleoperation-troubleshooting`).

A session started while another one is running uses that session's runtime and ends with it. To
run several sessions at once, start the service first with
``python -m isaaccapture.cloudxr.service start``; each session then leaves it running.


.. _keyboard-teleoperation-controls:

Controls
--------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Function
     - Keys
     - Description
   * - Position X
     - ``W`` / ``S``
     - Move the end effector forward / backward.
   * - Position Y
     - ``A`` / ``D``
     - Move the end effector left / right.
   * - Position Z
     - ``Q`` / ``E``
     - Move the end effector up / down.
   * - Roll
     - ``Z`` / ``X``
     - Rotate about the X axis.
   * - Pitch
     - ``T`` / ``G``
     - Rotate about the Y axis.
   * - Yaw
     - ``C`` / ``V``
     - Rotate about the Z axis.
   * - Gripper
     - ``K``
     - Open / close the gripper or suction cup (disabled in Reach tasks).
   * - Start / resume
     - ``B``
     - Resume teleoperation after a pause.
   * - Pause
     - ``P``
     - Pause without resetting; the robot holds its position.
   * - Reset
     - ``R``
     - Reset the environment and pause; press ``B`` to resume.

The task sets the motion per key press through its ``teleop_devices`` entry (see
:ref:`isaac-teleop-keyboard-config`). ``--sensitivity`` scales only the built-in devices that
tasks without their own entry fall back to.

The keyboard reads keys typed into the focused visualizer window, ignores other applications, and
releases held keys when the window loses focus. It needs no ``input`` group membership.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Visualizer
     - Keyboard input
   * - ``--visualizer newton``
     - Keys typed into the Newton viewer, except keys typed into its UI. While a keyboard session
       runs, the viewer's WASD/QE and arrow-key camera movement is off; the mouse still moves the
       camera.
   * - ``--visualizer kit``
     - Keys typed into the Kit window, including Kit's own UI fields. Requires the ``isaacsim``
       extra.
   * - ``--visualizer viser`` / ``rerun`` / none
     - None. These visualizers cannot provide keyboard input.


.. _keyboard-teleoperation-other-devices:

Use a SpaceMouse or Gamepad
---------------------------

SpaceMouse and gamepad input give smoother, simultaneous multi-axis motion, which makes
demonstrations easier for a policy to imitate. Select the device with ``--teleop_device``:

.. code-block:: bash

   uv run --extra teleop,ov isaaclab teleop run \
       --task IsaacContrib-Stack-Cube-Franka-IK-Rel \
       --teleop_device spacemouse --visualizer newton

Isaac Capture starts a device plugin with the session. The ``B``, ``P``, and ``R`` keys still work
in the focused viewer window, and the SpaceMouse has no resume button of its own. Buttons are
sampled once per frame, so a very quick tap can be missed
when the simulation runs slowly; press again if the gripper or reset does not respond.

.. list-table:: SpaceMouse
   :header-rows: 1
   :widths: 30 20 50

   * - Function
     - Control
     - Description
   * - Translation
     - 6-DOF knob
     - Push, pull, or slide the knob to move the end effector in X/Y/Z.
   * - Rotation
     - 6-DOF knob
     - Tilt or twist the knob to rotate the end effector.
   * - Gripper
     - Left button
     - Open / close the gripper or suction cup (disabled in Reach tasks).
   * - Reset
     - Right button
     - Reset the environment and pause; press ``B`` in the viewer window to resume.

.. list-table:: Gamepad (Reach tasks only)
   :header-rows: 1
   :widths: 30 30 40

   * - Function
     - Control
     - Description
   * - Position X / Y
     - Left stick
     - Move the end effector forward/backward and left/right.
   * - Position Z
     - Right stick up/down
     - Move the end effector up / down.
   * - Roll / pitch
     - D-pad
     - Left/right for roll, up/down for pitch.
   * - Yaw
     - Right stick left/right
     - Rotate about the Z axis.

The gamepad plugin reads the first connected joystick (``/dev/input/jsN``), which the logged-in user
can read without extra permissions. Try it on the Franka reach task:

.. code-block:: bash

   uv run --extra teleop isaaclab teleop run \
       --task Isaac-Reach-Franka --teleop_device gamepad \
       --visualizer newton physics=newton_mjwarp presets=newton_ik

Isaac Lab supports the 3Dconnexion SpaceMouse Compact, SpaceMouse Wireless, SpaceNavigator, and
SpaceNavigator for Notebooks.

.. _keyboard-teleoperation-spacemouse-permissions:

SpaceMouse permissions
~~~~~~~~~~~~~~~~~~~~~~

Isaac Capture reads the SpaceMouse from its HID node (``/dev/hidraw*``), which needs read and write
access. If the SpaceMouse is not detected:

#. Install a udev rule for the 3Dconnexion vendor ID:

   .. code-block:: bash

      sudo groupadd -f plugdev && sudo usermod -aG plugdev "$USER"
      sudo tee /etc/udev/rules.d/99-spacemouse.rules <<'EOF'
      KERNEL=="hidraw*", ATTRS{idVendor}=="256f", TAG+="uaccess", GROUP="plugdev", MODE="0660"
      EOF
      sudo udevadm control --reload-rules && sudo udevadm trigger

   Older models such as the SpaceNavigator for Notebooks use the Logitech vendor ID; replace
   ``256f`` with ``046d`` for those.

#. Unplug and reconnect the SpaceMouse.

#. Log out and back in so the ``plugdev`` membership applies. The rule grants access to the user on
   the local seat and to ``plugdev`` members, which covers SSH sessions.

In a container (:ref:`deployment-docker`), also mount the USB bus and allow its device cgroup:

.. code-block:: yaml

   volumes:
      - /dev/bus/usb:/dev/bus/usb
   device_cgroup_rules:
      - "c 189:* rmw"


.. _keyboard-teleoperation-record:

Record Demonstrations
---------------------

``isaaclab teleop record`` runs the same session and writes each successful attempt to an HDF5
dataset:

.. code-block:: bash

   uv run --extra teleop,ov isaaclab teleop record \
       --task IsaacContrib-Stack-Cube-Franka-IK-Rel \
       --teleop_device keyboard --visualizer newton \
       --dataset_file ./datasets/franka_stack.hdf5 --num_demos 10

After a successful attempt, the scene resets and teleoperation keeps running, so you can start the
next attempt right away. ``R`` discards the current attempt and pauses until you press ``B``.

Replay the dataset to check it:

.. code-block:: bash

   uv run --extra teleop,ov isaaclab teleop replay \
       --task IsaacContrib-Stack-Cube-Franka-IK-Rel --visualizer newton \
       --dataset_file ./datasets/franka_stack.hdf5

Pass the same ``physics=``, ``renderer=``, and ``presets=`` selectors to ``record`` and ``replay``:
the dataset stores the task ID but not the selectors.


.. _keyboard-teleoperation-next-steps:

Next Steps
----------

* Teleoperate a bimanual humanoid with an XR headset: :ref:`ovxr-teleoperation`.
* Generate more demonstrations and train a policy: :ref:`teleoperation-imitation-learning`.
* Other keyboard and SpaceMouse tasks: :ref:`isaac-teleop-keyboard`.
* Add keyboard input to your own task: :ref:`isaac-teleop-keyboard-config`.
