* Added scene collision-group compilation before native PhysX replication, composing authored USD
  groups with environment isolation and preserving explicit filtered pairs. A scene collision filter,
  or authored groups combined with environment isolation, makes PhysX parse every environment from USD
  instead of replicating natively, and logs a warning.
