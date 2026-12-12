* Fixed the root state of Newton articulations whose root link is jointed to the world: it now reports the
  root link, and a root pose write moves the world joint's anchor so the root link reaches the pose at the
  current joint coordinates.
