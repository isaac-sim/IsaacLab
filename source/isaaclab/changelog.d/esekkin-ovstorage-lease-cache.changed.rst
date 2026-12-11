* **Breaking:** Changed :func:`~isaaclab.utils.assets.retrieve_file_path` without a ``download_dir`` to return a file
  lent from the asset cache until the process or Kit exits, instead of a copy in the temporary directory that outlived
  the process. Do not modify the returned file; copy it, pass a ``download_dir`` to keep independent copies, or use
  :func:`~isaaclab.utils.assets.lease_file_path` to release the files earlier. Copies that earlier Isaac Lab versions
  left in the temporary directory are no longer used and can be deleted.
* **Breaking:** Changed :func:`~isaaclab.utils.assets.check_file_path`, :func:`~isaaclab.utils.assets.retrieve_file_path`
  and :func:`~isaaclab.utils.assets.read_file` to treat a remote file the reachable server reports missing as missing,
  instead of serving a cached copy of the deleted file. Cached files are still served while the server cannot be
  reached.
* **Breaking:** Changed remote files that the server reports without a strong ETag to be downloaded again in each
  process and to be unavailable while the server cannot be reached, because the asset cache keeps only files with a
  strong ETag. Pass a ``download_dir`` to keep copies of them.
* Changed :func:`~isaaclab.utils.assets.retrieve_file_path` with a ``download_dir`` to keep a saved copy while its
  contents match the server's version, without the ``.isaaclab-cache.json`` file recorded beside it, and to overwrite
  it when ``force_download`` is set.
* Changed USD exports to reference the source of files lent by :func:`~isaaclab.utils.assets.retrieve_file_path`, which
  are removed when the process exits.
