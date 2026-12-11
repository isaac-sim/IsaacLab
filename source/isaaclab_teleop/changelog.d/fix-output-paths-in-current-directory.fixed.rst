* Fixed ``record_demos`` raising ``FileNotFoundError`` for a ``--dataset_file`` name without a directory, such as
  ``--dataset_file dataset.hdf5``. The dataset file handler now creates the export directory, so the dataset is
  written to the current working directory.
