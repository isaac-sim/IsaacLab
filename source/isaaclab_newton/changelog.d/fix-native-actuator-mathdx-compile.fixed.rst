* Fixed Newton neural actuators running their network up to about twice as slowly at large environment counts. Their
  Warp-NN kernels adapt to the actuator count again, and compile without libmathdx GEMMs so that a new environment
  count still compiles quickly.
