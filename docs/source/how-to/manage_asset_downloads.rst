:orphan:

.. Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
.. All rights reserved.
..
.. SPDX-License-Identifier: BSD-3-Clause

.. _manage-asset-downloads:

Manage Asset Downloads
======================

Isaac Lab assets are hosted on AWS S3 and are downloaded as a workflow needs them. Use this guide
to point Isaac Lab at a local asset root or select the regional asset service for mainland China.


Use a local asset root
----------------------

Machines that are air-gapped or otherwise unable to reach the AWS S3 buckets can point Isaac Lab at a
local or self-hosted copy of the assets. Set the ``ISAACSIM_ASSET_ROOT`` environment variable before
launching:

.. tab-set::
   :sync-group: os

   .. tab-item:: :icon:`fa-brands fa-linux` Linux
      :sync: linux

      .. code:: bash

         export ISAACSIM_ASSET_ROOT=/path/to/Assets/Isaac/X.Y

   .. tab-item:: :icon:`fa-brands fa-windows` Windows
      :sync: windows

      .. code:: batch

         set ISAACSIM_ASSET_ROOT=C:\path\to\Assets\Isaac\X.Y

The variable must point at the versioned asset root, that is the directory containing ``Isaac`` and
``NVIDIA``. It applies to the Isaac Lab asset paths such as
:attr:`~isaaclab.utils.assets.ISAAC_NUCLEUS_DIR`. Isaac Lab resolves asset paths once, when
:mod:`isaaclab.utils.assets` is imported, so changing the variable at runtime does not move them.

For instructions on downloading the asset pack, see the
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
through its CDN.
``configure_asset_region_profile()`` is deprecated and no longer needed.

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


Downloads fail behind HTTPS inspection
--------------------------------------

The asset client trusts only its bundled certificate authorities, so a proxy or antivirus web shield
that re-signs HTTPS traffic makes downloads fail with
``RuntimeError: Unable to copy file: 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/...'``.
The error names the storage URL, but files come from the profile's CDN. Exclude from inspection only
the hosts your workflow uses: ``dcb18d6mfegct.cloudfront.net`` for the ``us`` profile (the default),
``assets.simready.cn`` for the ``china`` profile, and ``raw.githubusercontent.com`` for
:attr:`~isaaclab.utils.assets.NEWTON_ASSET_DIR`. Alternatively, set ``ISAACSIM_ASSET_ROOT`` and
``NEWTON_ASSET_DIR`` to local copies of the Isaac and Newton assets.
