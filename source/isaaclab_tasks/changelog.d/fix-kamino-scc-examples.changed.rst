* Switched the ``newton_kamino`` presets for Cartpole, Ant, the multi-agent pendulum,
  Fourbar Pole, and DR Legs to split constraint coupling (SCC). Fourbar Pole and
  DR Legs also use SCC when no physics preset is specified. Revalidate policies
  trained with P-ADMM; use the original Isaac Lab and Newton revisions for exact
  reproduction.
* Tuned the Cartpole and Fourbar Pole SCC presets for faster stepping with a
  dense Jacobian and the ``LLTBRCM`` bilateral solver.
* Restored the 3.1 N·m driven-joint effort limit for DR Legs on Kamino. Policies
  trained with uncapped effort should be re-evaluated with the restored limit.
