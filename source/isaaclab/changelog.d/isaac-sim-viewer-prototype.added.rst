* Added the ``isaac_sim`` (``--viz isaac-sim``) visualizer type to the visualizer registry and ``--viz`` selection,
  and ``--viz isaac-sim-browser``, which opens it in a browser. Alias options now apply to the visualizer type the
  alias selects, not only to Newton.
  Launch preparation declares its perspective cameras as scene cameras, as for ``newton_rtx``, at the shape of the
  viewer's docked viewport rather than of the whole window.
  :meth:`~isaaclab.visualizers.BaseVisualizer.requires_marker_dispatch` lets a visualizer that renders at its own
  cadence run the marker callbacks only when it draws, instead of every simulation step.
  :meth:`~isaaclab.visualizers.ImageView.redraw` makes the next read of a view capture a new image.
  :meth:`~isaaclab.visualizers.BaseVisualizer.offers_sensor_channels` lets a visualizer that offers each sensor's
  channels start an explicitly named sensor (for example a depth-only camera) on the channels it provides.
  The ``video`` extra now names ``imageio-ffmpeg``, whose bundled ffmpeg the viewers' Recording encodes with.
