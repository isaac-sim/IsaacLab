* Fixed :class:`~isaaclab.utils.datasets.EpisodeData` sample getters raising IndexError for negative indices
  past the first sample instead of returning None.
* Fixed ``scripts/tools/merge_hdf5_datasets.py`` and ``scripts/tools/mp4_to_hdf5.py`` dropping the dataset
  ``format_version``, which made current XYZW datasets load as legacy ones. Merging datasets with different
  versions now raises; inputs without version metadata require an explicit ordering declaration rather than
  assuming they are legacy. Both tools recompute sample totals from stored actions, including episodes
  without sample-count attributes. Merging empty inputs produces a valid dataset that can be appended to.
