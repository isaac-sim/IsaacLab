* Added scene collision-group compilation to native clone assembly, preserving compact source-local
  filter blocks, imported filtered pairs, and all generated convex shapes. With MuJoCo contacts, which
  apply the first world's filters to every world, selectors that differ between worlds raise an error.
