* Added :func:`~isaaclab_teleop.agent_action`, which returns the action through which an agent in another process
  gives actions of an MDP2 task: an :class:`~isaaclab_experimental.mdp2.ExternalTerm` that serves the agent over a
  local socket, and either waits for its commands or steps on with the latest one.
* Added :class:`~isaaclab_teleop.AgentClient`, the agent's side of that socket, whose module imports only the
  standard library and NumPy. A message is a JSON header followed by raw arrays; nothing is unpickled or evaluated.
  ``scripts/environments/agent_input/franka_reach_mdp2.py`` and ``franka_reach_agent.py`` show both sides on
  ``Isaac-Reach-Franka-MDP2``.
