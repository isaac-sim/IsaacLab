Changelog
---------

.. towncrier release notes start

0.4.1 (2026-12-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`~isaaclab_ppisp.PpispProcessor` to require neutral camera exposure on every renderer, not only
  OVRTX, since Newton renderers now apply the camera's exposure to scene lights.


0.4.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``PpispProcessor`` and ``PpispProcessorCfg``, which apply PPISP as a camera tensor processor. With Isaac
  RTX and OVRTX they require ``CameraCfg.exposure = ExposureCfg(mode="neutral")`` and raise an error otherwise,
  instead of changing the camera's exposure.

Deprecated
^^^^^^^^^^

* Deprecated ``apply_rtx_exposure_overrides``; cameras neutralize their exposure with
  ``CameraCfg.exposure = ExposureCfg(mode="neutral")``.


0.3.2 (2026-10-18)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Applied PPISP camera configuration during sensor construction. RTX exposure overrides were authored
  before scene cloning or native import, and rendering consumed the prepared configuration.
* Removed repeated normalization after USD discovery and reused controller scratch buffers across
  image resolutions with the same batch size. Exposure overrides preserved existing schema list edits.


0.3.1 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.


0.3.0 (2026-06-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added PPISP camera-attribute discovery via :class:`~isaaclab.sensors.camera.CameraISPMode.AUTO_CAMERA` and
  :class:`~isaaclab.sensors.camera.CameraISPMode.AUTO_ANY`, embedded controller-weight parsing, and native
  CUDA controller execution for renderer PPISP output.


0.2.0 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :mod:`isaaclab_ppisp` package: a renderer-backend-agnostic post-render PPISP (Physically Plausible Image Signal Processing) pipeline that converts HDR scene-linear color to LDR RGBA at the end of a render tick.
* Added :class:`~isaaclab_ppisp.PpispPipeline`, :class:`~isaaclab_ppisp.PpispCfg`, the PPISP Warp kernel (:func:`~isaaclab_ppisp.apply_ppisp_to_rgba`), and the USD camera-attribute discovery helpers (:func:`~isaaclab_ppisp.auto_camera_ppisp_cfg`, :func:`~isaaclab_ppisp.auto_any_ppisp_cfg`).
* Backend renderers (:class:`~isaaclab_physx.renderers.IsaacRtxRenderer`, :class:`~isaaclab_ov.renderers.OVRTXRenderer`, :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`) compose :class:`~isaaclab_ppisp.PpispPipeline` internally when :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg` is set.
* Added PPISP camera QA demos for Kit and kit-less OVRTX workflows that render
  USD-authored PPISP scenes and save baseline, PPISP, and difference image
  grids.

Fixed
^^^^^

* Fixed :func:`~isaaclab_ppisp.auto_camera_ppisp_cfg` discovery so generated
  camera prims without PPISP attributes do not mask later PPISP camera
  attributes.


0.1.0 (2026-05-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Initial release of ``isaaclab_ppisp`` providing the post-processing image-signal pipeline used by camera renderers.
