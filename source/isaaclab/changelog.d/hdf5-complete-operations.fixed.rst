* Fixed failed HDF5 opens retaining files and preventing handler reuse.
* Fixed failed episode writes leaving partial data and blocking retries. Successful writes, including custom
  IDs, advance the episode count; automatic IDs start there and skip occupied names consistently across reopen.
* Quaternion conversion now preserves dataset attributes, compression settings and storage layout using native HDF5 operations.
  Converted poses own their output storage, leaving externally stored source poses unchanged.
