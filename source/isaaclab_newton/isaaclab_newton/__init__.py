# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing the Newton simulation interfaces for IsaacLab core package."""

import importlib.metadata
import warnings

try:
    __version__ = importlib.metadata.version("isaaclab_newton")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

# Newton falls back to untextured shading when it cannot use a USD texture. Isaac Lab assets reach these fallbacks
# routinely and the warnings are not actionable: metallic and roughness texture inputs, colliders that carry their
# visual material without matching UVs, and UDIM textures whose ``<UDIM>`` token Kit's asset resolver percent-encodes.
# Other texture load failures are still reported.
warnings.filterwarnings("ignore", r"(Metallic|Roughness) texture inputs are not yet supported", module=r"newton\.")
warnings.filterwarnings("ignore", r"Mesh .* texture will be ignored", module=r"newton\.")
warnings.filterwarnings("ignore", r"Failed to download texture image: \S*%3CUDIM%3E", module=r"newton\.")
