* Fixed required-field validation for callable objects, mesh converters and declared private fields.
  Configuration traversal skips runtime function state and follows shared paths without recursing through cycles.
* Fixed repeated resolution of shared scene entities in manager terms. Deferred resolution now uses the terms
  registered by each manager and finalizes selections after class terms are constructed.
