.. _isaaclab-installation-root:

Installation
============

.. image:: https://img.shields.io/badge/python-3.12-blue.svg
   :target: https://www.python.org/downloads/release/python-3120/
   :alt: Python 3.12

.. image:: https://img.shields.io/badge/platform-linux--64-orange.svg
   :target: https://releases.ubuntu.com/24.04/
   :alt: Ubuntu 24.04

.. image:: https://img.shields.io/badge/platform-windows--64-orange.svg
   :target: https://www.microsoft.com/en-ca/windows/windows-11
   :alt: Windows 11

**Isaac Lab installs Newton by default.** Add other optional backends when your workflow needs them. Start with the automatic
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

      Prepare the environment explicitly with ``uv sync``.

   .. grid-item-card:: **Isaac Lab Python package**
      :link: installation-method-wheel
      :link-type: ref

      Install the released Isaac Lab package as a dependency of your own project.

   .. grid-item-card:: **Docker containers**
      :link: installation-method-container
      :link-type: ref

      Build or run a container with the physics and rendering stack you need.

   .. grid-item-card:: **Cloud workstations**
      :link: installation-method-cloud
      :link-type: ref

      Provision a remote GPU workstation on a supported cloud provider.

.. _installation-system-requirements:

System requirements
-------------------

Isaac Lab installs Newton by default, using **NVIDIA Warp** for simulation. The requirements below
cover the default Newton and PyTorch training environment.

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

         # Newton backend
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

         :: Newton backend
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
It does not include the specialized ``skrl-jax``, ``rlinf``, ``mimic``, ``teleop``,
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
            --from "isaaclab==3.1.0" \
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
            isaaclab==3.1.0

   .. tab-item:: Standalone uv environment

      .. tab-set::
         :sync-group: pip-platform

         .. tab-item:: :icon:`fa-brands fa-linux` Linux (x86_64)
            :sync: linux-x86_64

            .. code-block:: bash

               uv venv --python 3.12 env_isaaclab
               source env_isaaclab/bin/activate
               uv pip install isaaclab==3.1.0 \
                  --index https://pypi.nvidia.com \
                  --torch-backend cu130

         .. tab-item:: :icon:`fa-brands fa-windows` Windows (x86_64)
            :sync: windows-x86_64

            .. code-block:: batch

               uv venv --python 3.12 env_isaaclab
               env_isaaclab\Scripts\activate
               uv pip install isaaclab==3.1.0 ^
                  --index https://pypi.nvidia.com ^
                  --torch-backend cu130

         .. tab-item:: :icon:`fa-brands fa-linux` Linux (aarch64)
            :sync: linux-aarch64

            .. code-block:: bash

               uv venv --python 3.12 env_isaaclab
               source env_isaaclab/bin/activate
               uv pip install isaaclab==3.1.0 \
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
     - Standalone URDF and MJCF conversion.
   * - ``all``
     - The curated ``ov``, ``sb3``, ``skrl``, ``rsl-rl``, ``rerun``, and ``viser``
       extras.
   * - ``test``
     - Developer test tooling.

Use ``all`` for the curated list above. Standalone importers, specialized extras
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

Install this extra to convert URDF and MJCF files.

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

Generate VS Code or Cursor settings for the current workspace with:

.. code-block:: bash

   uv run isaaclab --editor

.. warning::

   This command generates ``.vscode/settings.json`` and ``pyrightconfig.json`` in the workspace.
   The Pyright configuration inherits an existing ``[tool.pyright]`` table and adds paths discovered
   from the active Python environment.

.. _installation-method-container:
.. _workflows:
.. _docker-cloud:
.. _deployment-docker:
.. _docker-guide:

Docker containers
-----------------

Docker packages Isaac Lab and its dependencies into a reusable environment.
``docker/container.py`` is the main entry point for running Isaac Lab in a container. It wraps
``docker compose`` so that you do not have to remember which Dockerfile, environment files, and
volume mounts belong together -- you name a *profile*, and the script assembles the rest.

The image it builds is also the basis for the other workflows: :ref:`deployment-cluster` converts it
to an Apptainer image, and :ref:`docker-cloud-cloud` provisions a machine that runs it.

Clone Isaac Lab before running the container commands below:

.. isaaclab-clone-commands::

Prerequisites
~~~~~~~~~~~~~

Install `Docker Engine <https://docs.docker.com/engine/install/>`__, `Docker Compose
<https://docs.docker.com/compose/install/>`__, and the `NVIDIA Container Toolkit
<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>`__.
The container is tested with Docker Engine 26.0.0 and Docker Compose 2.25.0; use these versions or
newer. Follow the `post-installation steps`_ so that Docker runs without ``sudo``.

.. note::

    Due to limitations with `snap <https://snapcraft.io/docs/home-outside-home>`_, please make sure
    the Isaac Lab directory is placed under the ``/home`` directory tree when using docker.

Container profiles
~~~~~~~~~~~~~~~~~~

A profile is a `Docker Compose profile <https://docs.docker.com/compose/how-tos/profiles/>`__:
``docker-compose.yaml`` tags each service with one, and Compose starts only the services whose
profile is active. Naming a profile therefore selects a matched set -- one service, one Dockerfile,
one set of environment files, and one image name:

.. list-table::
   :header-rows: 1
   :widths: 12 20 20 24 24

   * - Profile
     - Compose service
     - Dockerfile
     - Environment files
     - Built on top of
   * - ``kitless``
     - ``isaac-lab-kitless``
     - ``Dockerfile.kitless``
     - ``.env.kitless``
     - the Ubuntu 24.04 image

Every command below takes the profile as its first positional argument and defaults to ``kitless``.
The profile can also be passed with ``-p``/``--profile`` before the command, so that stepping a
container through its lifecycle only changes the last word: ``./docker/container.py -p kitless build``,
then ``./docker/container.py -p kitless start``.
Only one profile applies at a time, and the resulting image and container are both named
``isaac-lab-<profile>``. Pass ``--suffix`` to append a name suffix when you want to keep several images
of the same profile. Only one container per profile runs at a time, so stop it before starting the
profile under another suffix. Do not use ``--suffix`` with cluster deployments, whose export
commands expect the unsuffixed image name.

For what each image actually contains and how to choose between them, see :ref:`docker-images`.

.. _container-lifecycle:
.. _docker-example:
.. _worked-docker-example:

Start, run, and retrieve results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the repository root on the host, build and start the default ``kitless`` container,
then open a shell in it:

.. code-block:: bash

    ./docker/container.py start
    ./docker/container.py enter

Inside the container, run the logging example without a visualizer:

.. code-block:: bash

    uv run isaaclab -p scripts/tutorials/00_sim/log_time.py

The script writes simulation time at each step to
``/workspace/isaaclab/logs/docker_tutorial/log.txt``. Stop the script with ``Ctrl+C``
and type ``exit`` to return to the host shell. Retrieve the results before stopping
the container:

.. code-block:: bash

    ./docker/container.py copy
    ./docker/container.py stop

The log is now at ``docker/artifacts/logs/docker_tutorial/log.txt`` on the host.
The ``stop`` command removes the container and preserves its named volumes, including logs
and caches. Older versions deleted volumes on every stop. Pass ``--remove-volumes`` to delete
them explicitly; this is project-wide cleanup, requires the selected container to exist, and
refuses to run while other project containers remain (including stopped ones). Copy results
and remove those containers without volume cleanup first (``docker rm <name>`` for stopped
containers). See :ref:`docker-images` for the
one-time migration from root-owned volumes. The image remains. To remove
it after stopping, run ``docker image rm isaac-lab-kitless``; the next ``start`` rebuilds it. See
`Docker pruning <https://docs.docker.com/engine/manage-resources/pruning/>`__ for other cleanup options.

.. dropdown:: Code for log_time.py
   :icon: code

   .. literalinclude:: ../../../scripts/tutorials/00_sim/log_time.py
      :language: python
      :linenos:

.. note::

    The image copies the repository to ``/workspace/isaaclab`` at build time, so edits made after the
    build are not picked up automatically. To keep the development loop fast, the compose file
    bind-mounts ``source``, ``scripts``, ``docs``, and ``tools`` from the host, so changes to those
    directories appear inside the container immediately. Everything else requires a rebuild.

``container.py`` command reference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run ``./docker/container.py --help`` to list commands and
``./docker/container.py <command> --help`` for that command's arguments.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Command
     - Description
   * - ``build``
     - Build the image without creating a container. Use ``--pull`` to refresh its parent images.
   * - ``start``
     - Build the image and start the container in the background.
   * - ``enter``
     - Open a Bash shell in the container, starting it first if it is not running.
   * - ``config``
     - Print the merged Compose configuration. Use ``--output-yaml <path>`` to write it to a file instead.
   * - ``copy``
     - Copy logs, data, and built documentation to ``docker/artifacts`` on the host.
   * - ``stop``
     - Stop and remove the container, preserving caches, logs, and data.
       Use ``--remove-volumes`` to delete its Compose-managed volumes explicitly.

Every command accepts the following arguments:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Argument
     - Description
   * - ``profile``
     - Optional profile name; defaults to ``kitless``.
   * - ``--files [FILE ...]``
     - Merge additional Compose YAML files after ``docker-compose.yaml``, in the supplied order.
   * - ``--env-files [FILE ...]``
     - Merge additional environment files after the profile defaults, in the supplied order.
   * - ``--suffix [SUFFIX]``
     - Append ``-SUFFIX`` to the image and container names. Omit it for unsuffixed names.
   * - ``--info``
     - Print the resolved container interface configuration instead of running the command.
   * - ``-h``, ``--help``
     - Show help and exit.

Extending the Compose configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--files`` and ``--env-files`` merge extra Compose and environment files into the generated
configuration, which is how optional components are layered on without editing the checked-in files.
Streaming to XR devices is the worked example -- it adds the CloudXR Runtime service alongside
``kitless``. The environment file accepts the CloudXR Runtime EULA with ``ACCEPT_EULA=Y``:

.. code:: bash

    ./docker/container.py start --files docker-compose.cloudxr-runtime.patch.yaml --env-files .env.cloudxr-runtime

Stop it with the same arguments. The teleoperation setup, firewall rules, and client connection
steps are covered in :ref:`cloudxr-teleoperation`. Use ``./docker/container.py config`` to print the
merged result when a combination does not behave as expected.

What persists between runs
~~~~~~~~~~~~~~~~~~~~~~~~~~

The compose file declares named volumes for caches, logs, and your own data. They
remain available across ``container.py stop`` calls. Explicit ``container.py stop --remove-volumes``
deletes them project-wide. Run ``container.py copy`` before volume cleanup to preserve your results
on the host.

``container.py copy`` extracts the three volumes you are most likely to want on the host --
``logs``, ``data_storage``, and ``docs/_build`` -- into ``docker/artifacts``. For anything else, use
``docker cp``, for example ``docker cp isaac-lab-kitless:/workspace/isaaclab/logs .``.

For volumes inherited from an image that ran as ``root``, follow the one-time cleanup
and ownership migration in :ref:`docker-images` before reusing them.

.. dropdown:: All named volumes and their container paths
   :icon: file-directory

   .. list-table::
      :header-rows: 1
      :widths: 23 45 32

      * - Volume Name
        - Description
        - Container Path
      * - isaac-cache-uv
        - Stores uv downloads
        - /home/isaaclab/.cache/uv
      * - isaac-cache-warp
        - Stores compiled Warp kernels
        - /home/isaaclab/.cache/warp
      * - isaac-lab-docs
        - Stores documentation of Isaac Lab when built inside the container
        - /workspace/isaaclab/docs/_build
      * - isaac-lab-logs
        - Stores logs generated by Isaac Lab workflows when run inside the container
        - /workspace/isaaclab/logs
      * - isaac-lab-data
        - Stores whatever data users may want to preserve between container runs
        - /workspace/isaaclab/data_storage

   Run ``docker volume ls`` on the host to find the actual names, which include the Compose project
   prefix, then use ``docker volume inspect <volume-name>``.

Display forwarding with X11
~~~~~~~~~~~~~~~~~~~~~~~~~~~

X11 forwarding lets GUI applications started inside the container display on the host. The first
``start`` asks whether to enable it and records the answer in ``docker/.container.cfg``. To change it
later, set ``X11_FORWARDING_ENABLED`` to ``0`` or ``1`` in that file and run ``start`` again -- the
rebuild is what applies the change.

.. _`post-installation steps`: https://docs.docker.com/engine/install/linux-postinstall/

.. _docker-images:

Container images
----------------

Each :ref:`profile <deployment-docker>` builds an image. This section describes what the images
contain; to build or run one, name its profile in the
:ref:`container lifecycle <container-lifecycle>`.

Available images
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 12 40 48

   * - Profile
     - Contains
     - Use it when
   * - ``kitless``
     - Ubuntu 24.04, Python 3.12, Newton and OVPhysX physics, OVRTX rendering, four RL libraries, and
       the ``fovi``, ``mimic``, ``newton-neural``, ``teleop``, and ``tetrahedralization`` extras
     - You want to train, render, or develop with Isaac Lab in a container

Building an image
~~~~~~~~~~~~~~~~~

Every image builds with the same command; only the profile name changes. From the repository root,
build the image for a profile from the table above, for example ``kitless``:

.. code:: bash

    ./docker/container.py build kitless

``./docker/container.py start kitless`` also builds the image before starting the container. Without
Compose, build the profile's Dockerfile directly; it uses the same default paths:

.. code:: bash

    docker build --pull --file docker/Dockerfile.kitless --tag isaac-lab-kitless .

Release images are also published pre-built, so building is optional; see :ref:`docker-ngc-images`.

Updating an image
~~~~~~~~~~~~~~~~~

Dependencies are installed from ``uv.lock`` with frozen resolution. To update the development
container after pulling repository changes, rebuild it and recreate the service:

.. code:: bash

    ./docker/container.py stop
    ./docker/container.py build --pull
    ./docker/container.py start

Stopping preserves named volumes, and rebuilding does not change their ownership. For a one-time
upgrade from an image that ran as ``root``, copy any results you need, remove the containers of other
profiles (``docker rm --force isaac-lab-base`` for the removed ``base`` profile), then run
``./docker/container.py stop --remove-volumes`` before rebuilding. This deletes the project's caches,
logs, and data so new volumes inherit uid/gid 1000 ownership. Cleanup requires the selected container
to still exist and refuses to run while another container remains in the Compose project.

If the selected container was already removed, start it again before requesting cleanup.
For custom host bind-mounted caches, fix ownership on the host to uid/gid 1000 instead.

Kit-less image
~~~~~~~~~~~~~~

The kit-less image contains neither Isaac Sim nor Kit and builds on Ubuntu 24.04 with Python 3.12. It carries
Newton physics, OVPhysX physics, OVRTX rendering, and the four core RL frameworks: RL Games, RSL-RL,
Stable-Baselines3, and SKRL. The ``newton``, ``viser``, and ``rerun`` visualizers are
included, as are the ``teleop``, ``mimic``, ``fovi``, ``newton-neural``, and ``tetrahedralization``
extras. Use ``--viz newton`` for local visualization with a
display available in the container.
``--viz newton`` opens the OpenGL rasterizer, and its Renderer selector switches the view to the OVRTX
path tracer. Both can render offscreen without Isaac Sim. To open its window from a direct
``docker run``, run ``xhost +local:`` on the host and add ``-e DISPLAY`` and
``-v /tmp/.X11-unix:/tmp/.X11-unix:rw`` to the command below. ``--viz newton_gl`` is an alias of
``--viz newton``; ``--viz newton_rtx`` opens the same window in RTX, with the Renderer
selector available to switch back to OpenGL.

Rendering needs NVIDIA graphics driver capabilities in addition to compute. For direct
``docker run`` commands, pass ``--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all``. The NVIDIA
Container Toolkit exposes the host driver; avoid mounting a second copy of its Vulkan ICD.
If multiple drivers are discovered, select the NVIDIA ICD available inside the container
with ``VK_DRIVER_FILES`` (for example, ``/etc/vulkan/icd.d/nvidia_icd.json``).

No visualizer is selected by default, so
training runs headless unless you ask for one.

The Compose service bind-mounts ``source``, ``scripts``, ``tools``, and ``docs`` and mounts the uv and
Warp cache volumes.

You do not have to build it locally. It is published alongside each Isaac Lab release in the same
registry repository, distinguished by a ``-kitless`` tag suffix:

.. code:: bash

    docker pull nvcr.io/nvidia/isaac-lab:3.1.0-kitless

Running it directly, outside the Compose workflow, is a convenient way to verify the image and your
NVIDIA Container Toolkit setup. ``--interactive`` and ``--tty`` keep the container's shell alive so
that several commands can share it. The ``isaac-lab-kitless-logs`` named volume keeps checkpoints
after the container is removed:

.. code:: bash

    docker run --name isaac-lab-kitless --detach --interactive --tty --gpus all --network host \
        -e NVIDIA_DRIVER_CAPABILITIES=all \
        -v isaac-lab-kitless-logs:/workspace/isaaclab/logs \
        nvcr.io/nvidia/isaac-lab:3.1.0-kitless

    docker exec isaac-lab-kitless \
        isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct \
        --num_envs 16 presets=newton_mjwarp --max_iterations 5

Replay in a browser with:

.. code:: bash

    docker exec --interactive --tty isaac-lab-kitless \
        isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-Direct \
        --num_envs 16 presets=newton_mjwarp --checkpoint latest --viz viser

Viser is reachable through the host network without forwarding a desktop display. Stop playback
with ``Ctrl+C`` without stopping the container. Copy the logs to the host with
``docker cp isaac-lab-kitless:/workspace/isaaclab/logs ./logs``.

Check which architectures a tag publishes with ``docker buildx imagetools inspect <image:tag>``
before choosing a host.

.. _docker-ngc-images:

Pre-built image from NGC
~~~~~~~~~~~~~~~~~~~~~~~~

Released images have Isaac Lab already built in, under ``/workspace/isaaclab``. Use an explicit
version tag with the ``-kitless`` suffix, for example ``3.1.0-kitless``. Tags without the suffix are
based on Isaac Sim, which this version of Isaac Lab no longer supports; see the documentation of the
matching release to run them.

The command in `Kit-less image`_ runs the image without a forwarded desktop display: ``--viz newton``
then runs headless, while the ``viser`` and ``rerun`` visualizers serve a web page. To open a window
through X11 forwarding, let local clients use the host X server and pass the display into the container:

.. code:: bash

  xhost +local:
  docker run --name isaac-lab-kitless --interactive --tty --rm --gpus all --network host \
     -e NVIDIA_DRIVER_CAPABILITIES=all \
     -e DISPLAY \
     -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
     nvcr.io/nvidia/isaac-lab:3.1.0-kitless

``xhost +local:`` lets every local client use your display, not only the container; run
``xhost -local:`` on the host to revoke it when you are done. The Compose workflow sets up X11
forwarding for you; see :ref:`deployment-docker`.

Runtime user
~~~~~~~~~~~~

The cuRobo and kit-less images run as a non-root user with uid/gid 1000. When running
one of these images directly with ``docker run``, keep that default user instead of passing ``--user``,
so that the runtime home and cache directories stay writable. Named volumes inherit the image's
ownership; make host bind mounts writable with ``sudo chown -R 1000:1000 <directory>``.

Python interpreter
~~~~~~~~~~~~~~~~~~

Every image installs from ``uv.lock`` into a Python 3.12 virtual environment at
``/opt/isaaclab-venv``, and ``python`` on the container's ``PATH`` resolves to it.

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
For a local asset root or a regional asset service, see
:doc:`/source/how-to/manage_asset_downloads`. For setup, launch, and performance problems, use the
:doc:`troubleshooting reference </source/refs/troubleshooting>`.
