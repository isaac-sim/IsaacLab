:orphan:

.. Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
.. All rights reserved.
..
.. SPDX-License-Identifier: BSD-3-Clause

.. _manage-asset-downloads:

Manage Asset Downloads
======================

Isaac Lab downloads assets from AWS S3 as needed. If you have a local copy, you can point
Isaac Lab to it before starting a simulation. You can also :ref:`select a regional asset
service <installation-asset-region-profiles>` for mainland China.


Use a local asset root
----------------------

Set ``ISAACSIM_ASSET_ROOT`` to the versioned directory that contains the ``Isaac`` and ``NVIDIA``
folders. Replace ``X.Y`` with your asset version. Set the variable before launching Python because
:mod:`isaaclab.utils.assets` resolves the paths when you first import it.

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

Check the resolved path in the same terminal.

.. code-block:: bash

   uv run python -c "from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR; print(ISAAC_NUCLEUS_DIR)"

The printed path should end in ``Isaac`` under the directory you selected.
A local Nucleus mirror works the same way: point ``ISAACSIM_ASSET_ROOT`` at it.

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

Isaac Lab's asset helpers apply the profile automatically and send requests for each profile's
storage endpoint directly to its CDN. They follow HTTP redirects only when the scheme, host,
and effective port stay the same. For regional assets, this means redirects must stay on the
CDN's origin.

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

If a proxy or antivirus web shield re-signs HTTPS traffic using a certificate authority (CA)
that the asset client does not trust, downloads can fail with
``RuntimeError: Unable to copy file: 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/...'``.
The error names the storage URL, but files come from the profile's CDN.

Before starting Isaac Lab, set ``SSL_CERT_FILE`` to the path of a PEM file containing the CA
certificate used for HTTPS inspection. The asset client trusts this CA in addition to its bundled CAs.

If you cannot provide the CA certificate, exclude only the hosts your workflow uses from inspection:
``dcb18d6mfegct.cloudfront.net`` for the ``us`` profile (the default),
``assets.simready.cn`` for the ``china`` profile, and ``raw.githubusercontent.com`` for
:attr:`~isaaclab.utils.assets.NEWTON_ASSET_DIR`. Alternatively, set ``ISAACSIM_ASSET_ROOT`` and
``NEWTON_ASSET_DIR`` to local copies of the Isaac and Newton assets.
