* Added the ``logger`` format to ``--capture_env_sensors_format``, which sends captured sensor frame grids to the
  RSL-RL run's own logger (TensorBoard, W&B, or Neptune) through the ``"images"`` step info.
* Added one-shot ``"images"`` handling to :class:`~isaaclab_rl.rsl_rl.RslRlVecEnvWrapper`: images an environment
  publishes in ``extras["images"]`` are logged once by RSL-RL and then removed from the environment's extras.
