.. _isaaclab-installation-root:

Installation
============

.. image:: https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg
   :target: https://developer.nvidia.com/isaac-sim
   :alt: Isaac Sim 6.2.0

.. image:: https://img.shields.io/badge/python-3.12-blue.svg
   :target: https://www.python.org/downloads/release/python-3120/
   :alt: Python 3.12

.. image:: https://img.shields.io/badge/platform-linux--64-orange.svg
   :target: https://releases.ubuntu.com/24.04/
   :alt: Ubuntu 24.04

.. image:: https://img.shields.io/badge/platform-windows--64-orange.svg
   :target: https://www.microsoft.com/en-ca/windows/windows-11
   :alt: Windows 11

**Isaac Lab installs Newton by default.** The standard installation runs without Isaac Sim;
add Isaac Sim or other optional backends when your workflow needs them. Start with the automatic
``uv`` setup, or choose another installation method below.

Choose an installation path
---------------------------

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: **Automatic setup with uv**
      :link: installation-method-uv
      :link-type: ref

      Run with Newton from the Isaac Lab checkout while ``uv`` manages the environment.
      **Recommended for most users.**

   .. grid-item-card:: **Manage a uv environment**
      :link: installation-method-python-env
      :link-type: ref

      Prepare the environment explicitly with ``uv sync``, with optional Isaac Sim support.

   .. grid-item-card:: **Isaac Lab Python package**
      :link: installation-method-wheel
      :link-type: ref

      Install the released Isaac Lab package as a dependency of your own project.

   .. grid-item-card:: **Build Isaac Sim from source**
      :link: installation-method-source
      :link-type: ref

      Build or modify Isaac Sim itself. This is an advanced workflow.

   .. grid-item-card:: **Cloud workstations**
      :link: installation-method-cloud
      :link-type: ref

      Provision a remote GPU workstation on a supported cloud provider.

.. _installation-system-requirements:

System requirements
-------------------

Isaac Lab installs Newton by default, using **NVIDIA Warp** for simulation. The requirements below
cover the default Newton and PyTorch training environment; Isaac Sim is an optional addition.

.. list-table::
   :widths: 24 76
   :header-rows: 1

   * - Component
     - Requirement
   * - Python
     - Python 3.12. The automatic ``uv`` setup manages the environment.
   * - Platform
     - Ubuntu 22.04+ on x86_64, Linux aarch64 (including DGX Spark), or Windows 11 on x86_64.
   * - GPU training
     - A CUDA-capable NVIDIA GPU supported by the selected Newton solver and PyTorch.
       The default CUDA 13 stack requires Turing or newer (compute capability 7.5+).
   * - NVIDIA driver
     - ``595.58.03`` on Linux x86_64; ``580.159`` on Linux aarch64; ``595.97`` on Windows x86_64.
       Use a current production driver for your GPU.
   * - Memory
     - RAM and VRAM needs depend on the task, number of parallel environments, and camera workload.
       Isaac Sim's workstation memory requirements do not apply to a Newton-only installation.

This release uses Warp 1.17. Its prebuilt wheels include the CUDA components needed by Warp,
so a separate CUDA Toolkit installation is not needed for standard wheel-based use. See
`Warp installation <https://nvidia.github.io/warp/v1.17/user_guide/installation.html>`__ and
`compatibility <https://nvidia.github.io/warp/v1.17/user_guide/compatibility.html>`__ for its
platform and GPU requirements.

Building optional CUDA extensions from source, such as ``flash-attn`` for RLinf,
does require a development toolkit with ``nvcc`` and a matching ``CUDA_HOME``.
See :ref:`rlinf-flash-attn-toolkit` for CUDA 13.0 setup and the GR00T SDPA alternatives.

.. hint::

   The default environment also installs **PyTorch with CUDA 13.0**, which sets the driver
   minimum above. Warp 1.17's CUDA 12 wheels alone can run with older drivers; meeting only
   Warp's minimum is not enough for the default GPU training environment. See the
   `PyTorch CUDA 13.0 requirements <https://pytorch.org/blog/pytorch-2-12-release-blog/>`__.

Optional rendering
~~~~~~~~~~~~~~~~~~

* **Rendering:** Headless Newton simulation does not require RTX hardware. Add the requirements
  of your chosen :doc:`renderer </source/concepts/renderers>` or
  :doc:`visualizer </source/concepts/visualization>` when you need camera images or an interactive
  view. RTX rendering has its own
  `GPU and driver requirements <https://docs.omniverse.nvidia.com/materials-and-rendering/latest/common/technical-requirements.html>`__.

.. dropdown:: Linux aarch64 and DGX Spark requirements

   DGX Spark requires CUDA 13 or newer and the corresponding PyTorch build. Install the build
   prerequisites before installing Isaac Lab:

   .. code-block:: bash

      sudo apt install python3.12-dev libgl1-mesa-dev libx11-dev libxcursor-dev \
         libxi-dev libxinerama-dev libxrandr-dev

   SkillGen, XR teleoperation, Hub Workstation Cache, Cosmos Transfer1, and RLinf are
   not currently supported or validated on DGX Spark. SkillGen depends on native CUDA/C++
   extensions whose toolchain has not been validated on DGX Spark, while XR remains limited by
   unvalidated encoding performance.

   The RLinf page's aarch64 OpenMP note is an experimental troubleshooting workaround,
   not a supported DGX Spark installation path; see :ref:`rlinf-post-training`.

.. _installation-method-uv:

Automatic setup with uv (recommended)
-------------------------------------

Use this path for the fastest setup from an Isaac Lab checkout. ``uv`` resolves the
project environment on each invocation, so you do not need to create or activate an environment manually.

Install ``uv``, clone Isaac Lab, and start a workflow:

.. tab-set::
   :sync-group: os

   .. tab-item:: :icon:`fa-brands fa-linux` Linux x86_64
      :sync: linux-x86_64

      .. code-block:: bash

         curl -LsSf https://astral.sh/uv/install.sh | sh

      .. isaaclab-clone-commands::

      .. code-block:: bash

         # Newton backend without Isaac Sim
         uv run isaaclab train --rl_library rsl_rl \
            --task Isaac-Cartpole-Direct physics=newton_mjwarp

         # OV PhysX backend
         uv run --extra ovphysx isaaclab train --rl_library rsl_rl \
            --task Isaac-Cartpole-Direct physics=ovphysx

         # Play a policy
         uv run isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-Direct --viz newton

   .. tab-item:: :icon:`fa-brands fa-linux` Linux aarch64 (DGX Spark)
      :sync: linux-aarch64

      .. code-block:: bash

         curl -LsSf https://astral.sh/uv/install.sh | sh

      .. isaaclab-clone-commands::

      .. code-block:: bash

         # Newton backend
         uv run isaaclab train --rl_library rsl_rl \
            --task Isaac-Cartpole-Direct physics=newton_mjwarp

         # OV PhysX backend
         uv run --extra ovphysx isaaclab train --rl_library rsl_rl \
            --task Isaac-Cartpole-Direct physics=ovphysx

         # Play a policy
         uv run isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-Direct --viz newton

      .. note::

         For direct Python commands that import Isaac Sim on aarch64, prefix the
         command with ``LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1``.

   .. tab-item:: :icon:`fa-brands fa-windows` Windows
      :sync: windows

      Enable Windows long-path support before cloning. In an elevated PowerShell window, run:

      .. code-block:: powershell

         New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force

      Then open a new Command Prompt window and run:

      .. code-block:: batch

         powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

      .. isaaclab-clone-commands::

      .. code-block:: batch

         :: Newton backend without Isaac Sim
         uv run isaaclab train --rl_library rsl_rl ^
            --task Isaac-Cartpole-Direct physics=newton_mjwarp

         :: OV PhysX backend
         uv run --extra ovphysx isaaclab train --rl_library rsl_rl ^
            --task Isaac-Cartpole-Direct physics=ovphysx

         :: Play a policy
         uv run isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-Direct --viz newton

``uv run`` installs the core dependencies automatically. The ``--extra <name>``
option includes the selected optional integration in the command's environment. Place it
before ``isaaclab``; for example, ``--extra ov`` installs both ovphysx and ovrtx
backends. Pass a comma-separated list or repeat ``--extra``. No extras conflict, so
any combination resolves into one environment. The ``--extra all`` shortcut installs the
curated ``ov``, ``rl-games``, ``sb3``, ``skrl``, ``rsl-rl``, ``rerun``, and ``viser`` extras.
It does not include Isaac Sim or the specialized ``skrl-jax``, ``rlinf``, ``mimic``, ``teleop``,
``tetrahedralization``, ``video``, and ``leapp`` extras; request them by name:

.. code-block:: bash

   uv run --extra all isaaclab train --rl_library rsl_rl \
      --task Isaac-Cartpole-Direct physics=ovphysx

See :ref:`installation-optional-extras` for the available extras.

``uv run --extra <name> <command>`` syncs the selected extra into the project environment
and then runs the command.

The source checkout selects PyTorch's CUDA 13.0 build on Linux x86_64, Linux aarch64, and Windows.
No additional command flags are needed.

Use ``uv run`` from the repository root to run this checkout. ``uvx`` creates an isolated
package environment and does not use the checkout's dependencies or CUDA index configuration,
even when invoked from the repository root. For ``uvx``, follow the
:ref:`published-wheel commands <installation-method-wheel>` and pass ``--torch-backend cu130``.

The aggregate wheel pins the PyTorch versions using registry-compatible metadata. Its published-wheel
commands select the CUDA 13.0 build at install time. The wheel supports Python 3.12, matching the source
checkout.

Head over to the :doc:`/source/isaaclab/quickstart`, which starts with your first task and
introduces the available commands, RL libraries, backends, and visualizers.

.. _installation-method-python-env:

Manage a uv environment explicitly
----------------------------------

To prepare the checkout without launching a workflow, run:

.. code-block:: bash

   uv sync --extra ov
   uv run --extra ov python scripts/tutorials/00_sim/create_empty.py --viz newton_rtx

Use ``uv sync`` without extras for a Newton-only environment. uv downloads the required
Python version and manages ``.venv``. To choose another directory, set
``UV_PROJECT_ENVIRONMENT`` before both ``uv sync`` and ``uv run``. Keep the same extras
on subsequent commands so uv preserves the integrations you selected.

You can activate this environment for tools that expect ``python`` on PATH:

.. code-block:: bash

   source .venv/bin/activate

On Windows Command Prompt, use ``.venv\Scripts\activate``.

.. _installation-method-wheel:

Isaac Lab Python package
------------------------

Use this path when Isaac Lab is a dependency of an external Python project. The released
``isaaclab`` package includes the unified ``train``, ``play``, ``zero_agent``, ``random_agent``,
``benchmark``, ``train_multigpu``, ``demo``, and ``example`` commands.
Downstream projects can register their task package through the ``isaaclab.tasks`` Python package
entry-point group; projects created by the template generator configure this automatically.

To create a project built on Isaac Lab, see :ref:`template-generator`.

.. note::

   Isaac Lab wheels are published for major releases, not every patch release.

Installing an unreleased Git revision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The aggregate package can also be built directly from an Isaac Lab Git revision. Point uv at the
``tools/wheel_builder`` subdirectory so it uses the same dependency metadata and packaged runtime
resources as a released wheel:

.. code-block:: toml

   [project]
   dependencies = ["isaaclab"]

   [tool.uv.sources]
   isaaclab = { git = "https://github.com/isaac-sim/IsaacLab.git", rev = "<git-revision>", subdirectory = "tools/wheel_builder" }

Use a commit hash or release tag for reproducible environments. A branch name is accepted, but
updating the lockfile can then select a newer Isaac Lab revision and dependency set.

Installing the published wheel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use NVIDIA's package index for the |isaaclab_wheel_version| release. Do not point Isaac Lab at
the Git source from the previous workflow when installing the published wheel.

Run the published package directly or install it into a persistent environment. All workflows start
with the base ``isaaclab`` package; add optional capabilities only when your project needs them.

.. tab-set::

   .. tab-item:: Direct uvx command

      .. code-block:: bash

         uvx --index https://pypi.nvidia.com \
            --torch-backend cu130 \
            --from "isaaclab==3.0.0" \
            isaaclab demo zoo

      This resolves the published wheel from the package index into an isolated environment. It does
      not require a source checkout, wheel download, or project file.

   .. tab-item:: uv project dependency

      .. code-block:: bash

         uv init --python 3.12 my_isaaclab_project
         cd my_isaaclab_project
         uv add \
            --index-strategy unsafe-best-match \
            --index pytorch-cu130=https://download.pytorch.org/whl/cu130 \
            torch==2.11.0 torchvision==0.26.0
         uv add \
            --index-strategy unsafe-best-match \
            --index nvidia=https://pypi.nvidia.com \
            isaaclab==3.0.0

   .. tab-item:: Standalone uv environment

      .. tab-set::
         :sync-group: pip-platform

         .. tab-item:: :icon:`fa-brands fa-linux` Linux (x86_64)
            :sync: linux-x86_64

            .. code-block:: bash

               uv venv --python 3.12 env_isaaclab
               source env_isaaclab/bin/activate
               uv pip install isaaclab==3.0.0 \
                  --index https://pypi.nvidia.com \
                  --torch-backend cu130

         .. tab-item:: :icon:`fa-brands fa-windows` Windows (x86_64)
            :sync: windows-x86_64

            .. code-block:: batch

               uv venv --python 3.12 env_isaaclab
               env_isaaclab\Scripts\activate
               uv pip install isaaclab==3.0.0 ^
                  --index https://pypi.nvidia.com ^
                  --torch-backend cu130

         .. tab-item:: :icon:`fa-brands fa-linux` Linux (aarch64)
            :sync: linux-aarch64

            .. code-block:: bash

               uv venv --python 3.12 env_isaaclab
               source env_isaaclab/bin/activate
               uv pip install isaaclab==3.0.0 \
                  --index https://pypi.nvidia.com \
                  --torch-backend cu130

The project workflow records the dependencies, package indexes, and lockfile for an application you
maintain; the commands make those project-file changes, so no manual editing is required. Use ``uvx``
for one-off commands or a standalone environment for exploratory work that needs an activated Python
environment. Pass the same index strategy when adding or upgrading dependencies in the project.

.. _installation-optional-extras:

Optional extras
~~~~~~~~~~~~~~~

Add extras only when your project needs them. Most extras work with
``uv pip install "isaaclab[<extra>]"`` in a standalone environment or
``uv add "isaaclab[<extra>]"`` in a uv project. The ``importers`` extra has a dedicated command
below.

.. list-table::
   :header-rows: 1
   :widths: 18 52

   * - Extra
     - What it installs
   * - ``ov``
     - Both OV backends: OV PhysX and OV RTX.
   * - ``ovphysx`` / ``ovrtx``
     - OV PhysX only / OV RTX only.
   * - ``optix``
     - The Newton OptiX renderer runtime for RTX GPUs, available with Python 3.12 on
       Linux x86-64 and Windows x64 only. ARM64 systems, including NVIDIA DGX Spark,
       are not supported.
   * - ``sb3`` / ``skrl`` / ``rsl-rl`` / ``rlinf`` / ``torchrl``
     - The corresponding RL framework.
   * - ``skrl-jax``
     - skrl with CUDA-enabled JAX.
   * - ``wandb``
     - Weights & Biases training metrics and experiment tracking.
   * - ``rerun`` / ``viser``
     - The corresponding visualizer.
   * - ``mimic`` / ``teleop``
     - Isaac Lab Mimic / teleoperation through Isaac Capture (keyboard, SpaceMouse, gamepad, and XR
       input; see :ref:`isaac-teleop-feature`). The wheel's ``mimic`` extra does not include Robomimic.
   * - ``fovi``
     - The experimental :doc:`foveated camera </source/experimental-features/foveated_camera>`
       (``isaaclab_fovi``), with the `fovi <https://pypi.org/project/fovi/>`__ sampling library.
   * - ``tetrahedralization`` / ``video``
     - Mesh tetrahedralization / video recording.
   * - ``newton-neural``
     - :ref:`Learned robot dynamics <newton-neural-robot-dynamics>`.
   * - ``leapp``
     - LEAP model export support.
   * - ``importers``
     - Standalone URDF and MJCF conversion without Isaac Sim.
   * - ``all``
     - The curated ``ov``, ``sb3``, ``skrl``, ``rsl-rl``, ``rerun``, and ``viser``
       extras. Isaac Sim is not included.
   * - ``test``
     - Developer test tooling.

Use ``all`` for the curated list above. Isaac Sim, standalone importers, specialized extras
(``optix``, ``skrl-jax``, ``rlinf``, ``mimic``, ``teleop``, ``fovi``, ``tetrahedralization``,
``video``, ``leapp``, ``newton-neural``, ``wandb``), and the developer ``test`` tooling remain opt-in.

.. note::

   To use RL-Games or Robomimic, install Isaac Lab from a source checkout and select the
   ``rl-games`` or ``mimic`` extra, respectively. These integrations use Git dependencies.

.. note::

   On Linux, the ``mimic`` extra may build its ``egl-probe`` dependency from source. Install
   CMake and a C++ compiler first with ``sudo apt install cmake build-essential``.

.. _installation-importers-extra:

Installing the ``importers`` extra
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install this extra to convert URDF and MJCF files without Isaac Sim.

.. warning::

   Use the full command below. Without the overrides, the importer extra can downgrade packages
   used by the base Isaac Lab install. The overrides keep Isaac Lab's tested versions.

.. isaaclab-uv-importers-wheel-install::

.. _installation-cuda-pytorch:

Installing CUDA-enabled PyTorch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The published-wheel commands above select the CUDA 13.0 PyTorch build during dependency
resolution. Pinning the PyTorch version alone does not select the CUDA build. On Windows,
installing without the CUDA index can select CPU-only PyTorch and cause
``AssertionError: Torch not compiled with CUDA enabled``.

If the error occurs with ``uvx``, rerun the command with ``--torch-backend cu130`` before
``isaaclab``; updating an activated environment does not update uvx's isolated environment.
To update an existing standalone environment that was installed without the CUDA index,
activate that environment and use the command for your platform:

.. tab-set::
   :sync-group: pip-platform

   .. tab-item:: :icon:`fa-brands fa-linux` Linux (x86_64)
      :sync: linux-x86_64

      .. isaaclab-torch-install:: cu130

   .. tab-item:: :icon:`fa-brands fa-windows` Windows (x86_64)
      :sync: windows-x86_64

      .. isaaclab-torch-install:: cu130

   .. tab-item:: :icon:`fa-brands fa-linux` Linux (aarch64)
      :sync: linux-aarch64

      .. note::

         Install the required Python, OpenGL, and X11 development packages before installing
         Isaac Lab:

         .. code-block:: bash

            sudo apt install python3.12-dev libgl1-mesa-dev libx11-dev libxcursor-dev libxi-dev \
               libxinerama-dev libxrandr-dev

      .. isaaclab-torch-install:: cu130

      .. note::

         If Isaac Sim reports OpenMP preload warnings, use the system GNU OpenMP library:

         .. code-block:: bash

            unset LD_PRELOAD
            export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1

Run a project script with ``python my_script.py``.

Generate VS Code or Cursor settings for the current workspace with:

.. code-block:: bash

   uv run isaaclab --editor

.. warning::

   This command generates ``.vscode/settings.json`` and ``pyrightconfig.json`` in the workspace.
   The Pyright configuration inherits an existing ``[tool.pyright]`` table and adds paths discovered
   from the active Python environment.

.. _installation-method-source:
.. _isaaclab-source-installation:

Build Isaac Sim from source
---------------------------

Build Isaac Sim from source only when you need to modify it or test a nightly revision. Building
requires Ubuntu 22.04 or newer on Linux. For driver requirements, see the `technical requirements
<https://docs.omniverse.nvidia.com/materials-and-rendering/latest/common/technical-requirements.html>`__.
On Windows, enable `long-path support
<https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation?tabs=registry#enable-long-paths-in-windows-10-version-1607-and-later>`__
before building.

Clone Isaac Sim next to the Isaac Lab checkout. From the Isaac Lab root, run the source-build
command. It incrementally builds Isaac Sim and links the live release tree as ``_isaac_sim``:

.. code-block:: text

   git clone https://github.com/isaac-sim/IsaacSim.git ../IsaacSim
   uv run isaaclab --isaacsim_source ../IsaacSim

Isaac Lab runs the active ``uv`` environment through Isaac Sim's generated Python launcher.
This loads Kit and extensions directly from the source build without creating wheels or
changing ``pyproject.toml`` and ``uv.lock``. Run Isaac Lab against the source build with:

.. code-block:: text

   uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct

After changing Isaac Sim source, run the same ``--isaacsim_source`` command again. The native
build is incremental, and the link continues to expose the updated build immediately; no
wheel packaging or dependency resolution step is required.


.. _installation-method-container:
.. _workflows:
.. _docker-cloud:
.. _deployment-docker:
.. _docker-guide:
.. _container-lifecycle:
.. _docker-example:
.. _worked-docker-example:
.. _docker-images:
.. _docker-ngc-images:

Migrating from Docker images
----------------------------

The ``main`` branch no longer ships Isaac Lab Docker images or the ``base`` and ``kitless``
Compose profiles. For a local checkout, use :ref:`installation-method-uv`. For example, from
the repository root, start a training run with Newton:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct

If your project runs in a container, install the :ref:`Isaac Lab Python package
<installation-method-wheel>` in your own image. Use a Python version and GPU driver that meet
the :ref:`installation-system-requirements`. Provide GPU access at runtime and mount a writable
directory for logs and checkpoints.

Before switching from ``docker/container.py`` or ``isaaclab --docker``, copy any logs and data
you want to keep from the old volumes. The original helpers and image instructions are available
on the corresponding release branch. The Dockerfiles on ``main`` serve the repository's CI jobs.

.. _installation-method-cloud:

Cloud workstations
------------------

Isaac Automator provisions GPU workstations on AWS, GCP, Azure, and Alibaba Cloud. Install Docker,
then clone and build Isaac Automator:

.. code-block:: bash

   git clone https://github.com/isaac-sim/IsaacAutomator.git
   cd IsaacAutomator
   ./build
   ./run ./deploy-aws

Replace ``deploy-aws`` with ``deploy-gcp``, ``deploy-azure``, or ``deploy-alicloud``. Use
``--isaaclab`` and ``--isaacsim`` to select Git revisions. Connection details for SSH, noVNC, and
NoMachine are stored in ``state/<deployment-name>/info.txt``.

Manage the workstation from the Automator container:

.. code-block:: bash

   ./stop <deployment-name>
   ./start <deployment-name>
   ./upload <deployment-name>
   ./download <deployment-name>
   ./destroy <deployment-name>

Preserve the ``state`` directory because it contains the deployment metadata.

See :ref:`docker-cloud-cloud` for credentials, provider options, connection methods, data transfer,
and the complete workstation lifecycle.

Next steps
----------

Continue with the :doc:`quickstart </source/isaaclab/quickstart>` to run a task and train a policy.
For asset caching, Nucleus migration, and regional asset services, see
:doc:`/source/how-to/manage_asset_downloads`. For setup, launch, and performance problems, use the
:doc:`troubleshooting reference </source/refs/troubleshooting>`.
