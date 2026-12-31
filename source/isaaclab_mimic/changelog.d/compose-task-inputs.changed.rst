* **Breaking:** Replaced task-name lookup and cuRobo config factories with a task's ``motion_planner``.
  Use ``FRANKA_PLANNER`` or ``FRANKA_STACK_PLANNER`` and pass ``env_id`` by keyword when constructing a planner.
* Scoped visualization cleanup to the planner's own Rerun recording.
