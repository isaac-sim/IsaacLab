* Fixed the Newton visualizer drawing frames that it captures on demand, as for ``--video``, without what is
  staged before a frame. It now invokes the simulation's pre-render callbacks, so an MPM material with a
  particle surface is drawn as its surface in such clips.
