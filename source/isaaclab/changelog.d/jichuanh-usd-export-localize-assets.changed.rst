* Changed :func:`~isaaclab.utils.assets.retrieve_file_path` with ``download_dir`` to copy a remote asset from the
  default cache when the copy there is current, instead of downloading it again.
* Changed :func:`~isaaclab.utils.assets.unmirror_file_path` to also map a temporary rewritten copy of a local USD
  layer back to that layer, instead of returning ``""``.
