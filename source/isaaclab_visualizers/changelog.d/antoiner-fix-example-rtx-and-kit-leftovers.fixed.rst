* Fixed the Newton visualizer's RTX view showing a frozen frame in scripts that never call
  :meth:`~isaaclab.scene.InteractiveScene.update`. The window now renders its own OVRTX viewer camera for each
  presented frame; scene sensors keep the scene's cadence.
* Fixed scene-camera views freezing in loops that render without stepping physics, such as
  ``examples/demos/microduck_warehouse.py``. The view cached its image by physics step, which such loops never
  advance.
