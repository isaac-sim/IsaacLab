* Fixed :class:`~isaaclab.utils.datasets.EpisodeData` sample getters raising IndexError for negative indices
  past the first sample instead of returning None.
* Fixed ``scripts/tools/merge_hdf5_datasets.py`` and ``scripts/tools/mp4_to_hdf5.py`` dropping the dataset
  ``format_version``, which made current XYZW datasets load as legacy ones. Merging datasets with different
  versions now raises. Both tools recompute sample totals from stored episodes, and merging empty inputs
  produces a valid dataset that can be reopened and appended to.
