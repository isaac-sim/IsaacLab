* Changed the cartpole, ANYmal, G1 and MicroDuck symmetry augmentation to reflections compiled from the data patterns
  of their terms, declared in their agents' :class:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg`. The environments are
  unchanged. The velocity agents share the term patterns and per-robot mirror-name rules in
  :mod:`isaaclab_tasks.core.velocity.config.symmetry_cfg`. The G1 depth student's mirror distillation has its own
  algorithm configuration, which requires the reflection of its paired depth cameras for the RSL-RL runner to compile.
