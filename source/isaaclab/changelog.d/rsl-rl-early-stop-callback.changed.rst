* Changed the RSL-RL benchmark early-stop wrapper to close each success-rate iteration from the runner's
  ``iteration_callbacks`` instead of counting environment steps. On convergence the converged iteration is now
  logged and saved before training stops.
