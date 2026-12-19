* **Breaking:** Changed the OvPhysX backend to require OVStage 1.0, the version OvPhysX 1.0 depends on, instead of
  rejecting it. USD population and schema registration use the ``ovstage-usd`` package, and gravity updates use
  OVStage 1.0 writes. Install OvPhysX 1.0 with OVStage 1.0 and ``ovstage-usd``; OvPhysX no longer runs with
  OVStage 0.4. Removed ``isaaclab_ov.ovstage_compat.require_legacy_ovstage_for_ovphysx``, which rejected the pairing.
