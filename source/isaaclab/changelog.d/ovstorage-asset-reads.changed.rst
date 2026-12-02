* Replaced the temporary asset mirror and its revision sidecars with a shared OVStorage byte
  cache with a 10 GiB eviction budget. USD stages hold leases on downloaded and rewritten
  layers so deferred payloads remain available. Existing mirror files are outside this budget.
* Kept process-lifetime paths for callers of :func:`isaaclab.utils.assets.retrieve_file_path`.
  Passing an explicit download directory saves a caller-owned copy that persists after exit.
