* Fixed floating-point residuals in elapsed render time triggering another shared-engine step for the same
  scene state. Residuals within one unit of floating-point precision now return an exact zero interval.
