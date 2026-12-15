* Added a prototype ``isaac_sim`` visualizer backend (``--viz isaac-sim``,
  :class:`~isaaclab_visualizers.isaac_sim.IsaacSimBackendCfg`) that shows an Isaac Lab simulation in the Isaac Sim 7
  viewer application, as a desktop window or in a browser (``ui="browser"``). The host's stage tree, property and
  content panes read Isaac Lab's own OVRTX scene stage through a shared USD context, and Isaac Lab renders the viewer
  cameras and drives every update; the host runs no scheduler.
* The perspective view is the host's free camera with the Newton viewer's camera bindings. Tracking cameras and scene
  sensors are viewport sources listed in each viewport's camera dropdown, and hidden tracking cameras skip rendering.
* Clicking a prim selects and outlines it, and the transform gizmo moves the Isaac Lab asset that owns it. Toolbar
  buttons pause the simulation, pause rendering, reset the episode and show contact arrows.
* The default layout docks a ``Controls`` tab, following the Newton viewer's sections (Simulation, Camera, Debug
  Visuals with Newton's physics overlays, Recording with
  :class:`~isaaclab_visualizers.isaac_sim.IsaacSimRecordingCfg`, Selection API and Key Bindings), left of the viewport.
