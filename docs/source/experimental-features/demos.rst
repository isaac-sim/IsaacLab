.. _experimental-demos:

Demos
=====

The `Isaac Lab demos repository <https://github.com/isaac-sim/isaaclab_demos>`_ collects runnable demos built on Isaac
Lab, outside its core packages. Each demo pins the Isaac Lab commit it was tested with, and the repository's launcher
installs that commit the first time the demo runs.

Browse the `demo gallery <https://isaac-sim.github.io/isaaclab_demos/>`_ to see the demos and copy their launch
commands without installing Isaac Lab.

.. attention::

   These demos are experimental, live outside Isaac Lab, and are Linux only. They need an NVIDIA GPU with a CUDA
   13-compatible driver, and about 8 GB of disk for each Isaac Lab version they pin.

Install
-------

Install Git and `uv <https://docs.astral.sh/uv/getting-started/installation/>`_, then clone the repository and list
its demos:

.. code-block:: bash

   git clone https://github.com/isaac-sim/isaaclab_demos.git
   cd isaaclab_demos
   uv run --locked isaaclab-demos list
   uv run --locked isaaclab-demos list --tag sharpa --tag pouring

Tag filters select demos matching all requested tags. Add ``--json`` to inspect their pinned commits and metadata.

Run a demo by its ID, for example ``uv run --locked isaaclab-demos run coffee --water``. Its first run downloads and
installs the Isaac Lab commit it pins, which takes a few minutes. Arguments after the ID go to the demo; ``--help``
lists them.
The launcher uses Isaac Sim 6.3 assets by default, independently of the pinned code revision.

Demos
-----

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - Demo
     - What it shows
     - Guide
   * - ``coffee``
     - A Flexiv arm scoops coffee into a cup with a spoon; in the wet scene, the Sharpa hand stirs the mixture.
     - `Coffee preparation <https://github.com/isaac-sim/isaaclab_demos/blob/main/demos/coffee/README.md>`_
   * - ``rj45``
     - A Rizon arm with a Sharpa hand inserts an RJ45 plug into a server rack, releases it, then regrasps and
       extracts it.
     - `RJ45 plug insertion <https://github.com/isaac-sim/isaaclab_demos/blob/main/demos/rj45/README.md>`_
   * - ``water-pouring``
     - A Sharpa hand grasps a teapot by its handle, lifts it and tips simulated water into a bowl.
     - `Water pouring <https://github.com/isaac-sim/isaaclab_demos/blob/main/demos/water_pouring/README.md>`_
   * - ``raspberry-picking``
     - Teleoperates a Franka to pick soft raspberries rendered as 3D Gaussian splats, comparing MPM bruising and
       tearing with elastic VBD tissue. It needs an RTX GPU and the pinned integration revision described in its
       guide, which explains how to seed the launcher cache if needed.
     - `Raspberry picking <https://github.com/isaac-sim/isaaclab_demos/blob/main/demos/raspberry_picking/README.md>`_
   * - ``conveyor-racetrack``
     - A Franka transfers four cubes between counter-rotating conveyor belts.
     - `Racetrack and warehouse
       <https://github.com/isaac-sim/isaaclab_demos/blob/main/packages/conveyor_franka/README.md>`_
   * - ``conveyor-warehouse``
     - A Franka sorts colored parcels onto two circulating warehouse conveyors.
     - `Racetrack and warehouse
       <https://github.com/isaac-sim/isaaclab_demos/blob/main/packages/conveyor_franka/README.md>`_
   * - ``conveyor-suction``
     - A Franka suction tool sorts parcels of different sizes onto receiving belts and into bins.
     - `Suction sorting <https://github.com/isaac-sim/isaaclab_demos/blob/main/demos/conveyor_suction/README.md>`_
   * - ``apple-pick-place``
     - A GR00T N1.7 policy moves an apple onto a plate with a Unitree G1, seeing the head camera image
       Cosmos3-Nano-Sim-Transfer generates from depth. It needs a GR00T policy server and the Cosmos server.
     - `G1 apple pick-and-place
       <https://github.com/isaac-sim/isaaclab_demos/blob/main/demos/apple_pick_place/README.md>`_
   * - ``microduck``
     - Trains a MicroDuck biped to walk, recover from falls, kick a ball and skate on rollers, with Newton MJWarp.
       Loading its optional CC BY-NC-SA 4.0 geometry requires explicit acknowledgement as described in the guide.
     - `MicroDuck tasks <https://github.com/isaac-sim/isaaclab_demos/blob/main/demos/microduck/README.md>`_

Each guide explains how to install and run its demo, including what else it needs to download, such as a policy or the
Cosmos server. The repository's `README <https://github.com/isaac-sim/isaaclab_demos#install-and-run-a-demo>`_ has
every demo's run command.

The gallery command for apple pick-and-place uses ``--cosmos`` to pass Cosmos-generated images to the policy:

.. code-block:: bash

   uv run --locked isaaclab-demos run apple-pick-place --cosmos physics=newton_mjwarp renderer=newton_warp

Start the GR00T and Cosmos servers before launching, following the apple pick-and-place guide. Cosmos runs in a
separate environment using the public Cosmos Framework and checkpoint; plan for about 47 GB of GPU memory for
one environment, plus about 9 GB for each additional environment, and about 50 GB of disk. The GR00T server needs
about 7 GB of GPU memory as well. Omit ``--cosmos`` to send simulator camera images directly to GR00T instead.
See the `Cosmos integration guide
<https://github.com/isaac-sim/isaaclab_demos/blob/main/packages/cosmos_transfer/README.md>`_ to use Cosmos on another
camera task.

Newton GL is the default visualizer. Optional dependencies are selected with ``--extra`` before the demo ID; for
example, ``--extra ovrtx`` enables the RTX renderer and ``--extra rsl-rl`` enables conveyor training and playback.
See the guides for supported visualizers and checkpoint commands. External assets retain their own terms, linked
from the repository's `USD asset notices <https://github.com/isaac-sim/isaaclab_demos/blob/main/ASSET_NOTICES.md>`_.
