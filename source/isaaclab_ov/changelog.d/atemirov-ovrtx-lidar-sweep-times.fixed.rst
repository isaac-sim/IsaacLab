* Fixed OVRTX 0.7 solid-state lidars whose rays form an evenly timed sweep, which traced every ray at one time. Each
  firing group now sees the scene at its firing time, and a ``WORLD`` return uses the mount pose at that time.
