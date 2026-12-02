* Replaced the unreleased internal binding event with direct physics-consumer preparation on
  borrowed stages, preserving initialization before render copies and public readiness callbacks.
  Owned-stage callback ordering remained unchanged.
