* Fixed ``launch_simulation`` closing simulations created by other workers. Each launch now closes only its own
  simulations and preserves the original exception if cleanup also fails.
