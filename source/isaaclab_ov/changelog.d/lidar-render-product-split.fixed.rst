* Fixed an OVRTX lidar issue where lidars in one render product shared a Vulkan storage buffer that could exceed
  the shader-access range of about 4 GiB by splitting them into smaller groups before the first capture.
