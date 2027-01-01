* Added :meth:`~isaaclab_visualizers.newton.ParticleSurfaceRenderer.update_static` for material that is kept but
  not simulated; the Newton visualizers use it to draw the sand a cached MPM streaming pool has left behind.
* Added a ground sheet to the surface of a cached MPM streaming pool: ground that no pool has reached is drawn at
  the height of untouched sand, following the surface mesh, and the sand's surface is blended into it.
