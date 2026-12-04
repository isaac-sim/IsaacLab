:orphan:

.. Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
.. All rights reserved.
..
.. SPDX-License-Identifier: BSD-3-Clause

.. _manage-asset-downloads:

Manage Asset Downloads
======================

Isaac Lab downloads remote assets through its standalone storage helpers. Use a persistent
download directory to reuse downloaded files, or select a local asset root for offline runs.

Cache remote assets
-------------------

Use :func:`~isaaclab.utils.assets.retrieve_file_path` with ``download_dir`` to keep downloads
in a directory you control. Without this argument, the helper uses the system temporary directory.

.. code-block:: python

   from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

   local_path = retrieve_file_path(
       f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/franka_panda.usda",
       download_dir="./asset_cache",
   )

The helper reuses downloaded files and resolves USD dependencies on each retrieval. A localized
USD file is not a guarantee that every texture, MDL module, or optional composition dependency is
available offline. Validate the scene with the intended renderer before disconnecting the machine.
Use ``force_download=True`` to refresh a cached asset.

Use a local asset root
----------------------

Set ``ISAACSIM_ASSET_ROOT`` before launching Isaac Lab or importing :mod:`isaaclab.utils.assets`.
The directory must contain the versioned asset pack's ``Isaac`` and ``NVIDIA`` directories.

.. tab-set::
   :sync-group: os

   .. tab-item:: :icon:`fa-brands fa-linux` Linux
      :sync: linux

      .. code-block:: bash

         export ISAACSIM_ASSET_ROOT=/path/to/Assets/Isaac/X.Y

   .. tab-item:: :icon:`fa-brands fa-windows` Windows
      :sync: windows

      .. code-block:: batch

         set ISAACSIM_ASSET_ROOT=C:\path\to\Assets\Isaac\X.Y

An explicit root takes precedence over ``ISAACSIM_ASSET_REGION_PROFILE``. Without either setting,
Isaac Lab uses its default US asset root. Asset constants resolve once at module import;
changing the environment afterward does not update them. Kit experience files are no longer used.

For asset-pack download instructions, see the
`Isaac Sim asset documentation <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_faq.html#isaac-sim-setup-assets-content-pack>`__.


.. _installation-asset-region-profiles:

Select an asset region
----------------------

An Asset Region Profile selects a compatible asset root and configures any storage settings required
for that service. Isaac Lab provides these profiles:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Profile
     - Use
   * - ``us``
     - Primary public asset service and explicit switchback profile.
   * - ``china``
     - Regional asset service for users in mainland China.

Set the profile before launching Isaac Lab. Clear ``ISAACSIM_ASSET_ROOT`` first because an explicit
asset-root override takes precedence over the selected profile.

.. tab-set::
   :sync-group: os

   .. tab-item:: :icon:`fa-brands fa-linux` Linux
      :sync: linux

      .. code-block:: bash

         unset ISAACSIM_ASSET_ROOT
         export ISAACSIM_ASSET_REGION_PROFILE=china

   .. tab-item:: :icon:`fa-brands fa-windows` Windows
      :sync: windows

      .. code-block:: batch

         set ISAACSIM_ASSET_ROOT=
         set ISAACSIM_ASSET_REGION_PROFILE=china

Isaac Lab's asset helpers apply the profile automatically and read each profile's object storage
through its CDN. ``configure_asset_region_profile()`` is deprecated and no longer needed.

To return to the primary service, clear ``ISAACSIM_ASSET_ROOT`` and select the ``us`` profile.

The latest published China mirror inventory is the
`6.1 asset availability manifest <https://assets.simready.cn/manifests/isaac/6.1/asset-availability.csv>`__.
The ``isaac_version`` field identifies the asset release. Each ``asset_path`` is the full path to a
file relative to the versioned asset root's ``Isaac`` directory. A ``status`` value of ``available``
reports that the file is mirrored, ``reason_code`` explains other statuses when provided, and
``checked_at`` records when the status last changed. A path with no row is not mirrored. The manifest
does not confirm the availability of paths outside the root's ``Isaac`` directory.

Build paths from profile-resolved constants such as
:attr:`~isaaclab.utils.assets.ISAAC_NUCLEUS_DIR` and
:attr:`~isaaclab.utils.assets.ISAACLAB_NUCLEUS_DIR`. Do not hardcode the profile's storage endpoint or
derive direct object URLs from the manifest. Opening an object-storage URL directly in a browser or
with ``curl`` can return HTTP 403 because it bypasses the profile's CDN routing.
