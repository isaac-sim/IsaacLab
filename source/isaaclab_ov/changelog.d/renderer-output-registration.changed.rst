* Submitted OVRTX camera renders asynchronously on both standalone and OVStage paths. Deferred image
  extraction and metadata updates until the first read of ``camera.data.output`` or ``camera.data.info``.
  Use ``camera.data.wait_for_output()`` before reusing a cached view. Enabling ``async_rendering``
  selected the previous capture on both paths.
