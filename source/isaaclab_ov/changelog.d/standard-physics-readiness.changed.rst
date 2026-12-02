* Preserved borrowed-stage asset and physics-sensor initialization before render copies and
  public readiness callbacks through direct internal preparation, without a separate binding event
  or changes to callback priorities. Owned-stage callback ordering remained unchanged.
