* Removed the explicit ``bilateral_solver_type="LLTBRCM"`` from the Kamino presets of the Ant, Cartpole, Four-bar Pole,
  DR Legs and velocity tasks, since LLTBRCM is now the Kamino SCC default.
* Changed the Kamino preset of ``Isaac-Pendulum-MARL-Direct`` from LLTB to LLTBRCM, the new Kamino SCC default.
