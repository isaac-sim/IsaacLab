* Fixed required-field validation for callable objects, mesh converters and declared private fields.
  Validation now skips runtime function state and reports missing fields at the first path to each shared object.
* Fixed repeated resolution of shared scene entities and prevented discarded term settings from hiding later
  scene selections. Managers now finalize selections after all class terms are constructed.
