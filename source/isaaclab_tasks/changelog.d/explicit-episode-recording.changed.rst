* **Breaking:** Removed task dependencies on the environment recorder manager. Dataset capture and export are now owned by the recording workflow.
* **Breaking:** Declared the NIST and DR Legs steps as their environment configurations' ``step_fn`` instead of overriding ``step`` in an environment subclass. Removed ``DrLegsRLEnv``; the DR Legs tasks use :class:`~isaaclab.envs.ManagerBasedRLEnv`.
