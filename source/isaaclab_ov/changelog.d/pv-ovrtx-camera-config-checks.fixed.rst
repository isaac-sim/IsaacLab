* Fixed the messages of the OVRTX render product split to show a camera as ``'/World/envs/env_*/Camera'``
  instead of its configured regular expression ``/World/envs/env_[^/]+/Camera``. All these messages now quote the
  camera the same way.
* Fixed the warning after a successful split search. It claimed that a fixed group size saves GPU memory, because
  the failed tries stay in the scene. The renderer frees the memory of the failed tries a few frames later.
  Therefore, a fixed group size lowers only the peak GPU memory at startup.
