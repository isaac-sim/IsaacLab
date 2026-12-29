* Fixed Mimic data generation for coordination subtask constraints, where the two end-effectors ran their
  synchronous steps one step apart, or generation stopped with an ``AssertionError``, depending on the order of the
  end-effector names. Coordinated subtasks now end on the same step, as
  :meth:`~isaaclab.envs.SubTaskConstraintConfig.generate_runtime_subtask_constraints` documents.
