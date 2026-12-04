* Fixed failed HDF5 opens retaining files and preventing handler reuse.
* Fixed failed episode writes leaving partial data and blocking retries. Successful writes, including custom
  IDs, advance the episode count; automatic IDs start there and skip occupied names consistently across reopen.
* Quaternion conversion now preserves dataset attributes and compression settings while materializing all datasets
  in the output, including external and virtual data. Source files remain unchanged and are not needed to read the output.
  Scale-offset filtering and file-local dimension-scale links are omitted to avoid further value quantization and dangling
  references; axis labels are retained.
