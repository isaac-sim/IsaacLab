* Added scene collision-group compilation to full-stage OVPhysX imports. Isolation-only scenes retain
  native environment IDs and USD groups, including heterogeneous cloning. A scene collision filter, or
  authored groups combined with environment isolation, selects full-stage import and logs a warning.
