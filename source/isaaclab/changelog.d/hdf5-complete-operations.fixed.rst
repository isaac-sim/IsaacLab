* Fixed failed HDF5 dataset initialization retaining open files and preventing handler reuse.
* Fixed failed episode writes exposing partial data and blocking retries. Episode counts now include custom
  IDs, and automatic appends skip occupied IDs after reopening a dataset.
