* Added :class:`~isaaclab_teleop.AgentSourceCfg` and :class:`~isaaclab_teleop.AgentSource`, which let
  an external agent process read a task's observations and drive its existing action controllers
  through ``TeleopInputCfg`` in non-Kit runtimes. ``wait_for_agent`` selects between waiting for the
  agent at each step boundary and running in real time with policy fallback, and
  ``stop_on_disconnect`` ends playback with the agent that started it.
* Added :class:`~isaaclab_teleop.AgentClient` and its wire format, a length-prefixed JSON header
  followed by raw numeric arrays, so agents in other environments need only NumPy.
* Added support for several sources in one task, for example an agent on one robot and an operator
  on another. Inputs that share a source name it with ``TeleopInputCfg.source_term``, and
  demonstrations record each source under ``metadata/source_active``.
