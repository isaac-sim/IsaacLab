isaaclab\_isaacsim.app
======================

.. automodule:: isaaclab_isaacsim.app

   .. rubric:: Classes

   .. autosummary::

      KitLauncher
      KitStageBackend
      KitStageBackendCfg


Camera and offscreen rendering support is enabled automatically. No environment variable or command-line
option is required for camera tasks.


Passing launcher arguments
--------------------------

Scripts do not construct the :class:`KitLauncher` themselves. :func:`~isaaclab.app.launch_simulation`
constructs it when the resolved configuration needs Isaac Sim / Kit, and passes it the launcher arguments.
They can be passed as an :class:`argparse.Namespace` or as a dictionary:

.. code:: python

   import argparse

   from isaaclab.app import add_launcher_args, launch_simulation

   parser = argparse.ArgumentParser()
   # add your own arguments
   # ....
   # add the launcher arguments for the command line
   add_launcher_args(parser)
   args = parser.parse_args()

   # -- Option 1: pass the parsed arguments
   with launch_simulation(env_cfg, args):
       ...
   # -- Option 2: pass the settings as a dictionary
   with launch_simulation(env_cfg, {"enable_cameras": True}):
       ...


Kit Launcher
------------

.. autoclass:: KitLauncher
   :members:
   :show-inheritance:

Kit Stage
---------

.. autoclass:: KitStageBackend
   :members:

.. autoclass:: KitStageBackendCfg
   :members:
   :show-inheritance:
