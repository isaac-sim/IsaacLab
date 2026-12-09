* Fixed the Newton GL visualizer failing to start on systems where a GLFW without X11 support, such as the
  Wayland-only system GLFW on Ubuntu 26.04, is loaded before ``imgui_bundle``. The import of
  ``imgui_bundle.implot`` failed with ``undefined symbol: glfwGetX11Window``. The visualizer now loads the GLFW
  shipped in the ``imgui_bundle`` wheel and retries the import.
