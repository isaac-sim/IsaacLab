* Fixed :func:`~isaaclab_mimic.datagen.utils.setup_output_paths` raising ``FileNotFoundError`` for an output file
  name without a directory, such as ``--output_file dataset.hdf5``. The dataset file handler now creates the
  export directory, so the dataset is written to the current working directory.
