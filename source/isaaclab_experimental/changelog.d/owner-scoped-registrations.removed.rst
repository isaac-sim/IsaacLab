* **Breaking:** Removed the ``__del__`` methods of the deprecated ``ManagerBase``, ``ActionTerm`` and ``CommandTerm``
  in ``isaaclab_experimental.deprecated.managers``: a term's debug-visualization callback ends with the term, and the
  manager registers nothing. Subclasses drop their ``super().__del__()`` calls.
