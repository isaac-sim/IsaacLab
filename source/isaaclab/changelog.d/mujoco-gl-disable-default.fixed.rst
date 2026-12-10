* Fixed the Newton GL visualizer failing to start in a Wayland session with ``undefined symbol: glfwGetX11Window``.
  Importing ``mujoco`` loaded the Python ``glfw`` package, which picks a Wayland-only GLFW in that session and made the
  later ``imgui_bundle`` import fail. Isaac Lab uses MuJoCo only for physics, so importing ``isaaclab`` now
  defaults ``MUJOCO_GL`` to ``disable``, matching the Isaac Lab Docker image. An existing ``MUJOCO_GL`` value is kept.
