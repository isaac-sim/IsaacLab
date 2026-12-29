* Fixed the first observation of each episode of :class:`~isaaclab_experimental.envs.MDP2Env` reading the ray caster hits
  of the world's previous episode. Ray casters now cast again in the worlds that reset, before they are observed.
