.. _deployment-cluster:

Running on HPC Clusters
=======================

Prepare the :ref:`Isaac Lab environment <installation-method-python-env>` on a shared
filesystem visible to the compute nodes. Set the working directory of your SLURM or PBS job
to the checkout and run the same training command you use locally. For example, after
allocating a GPU and preparing the environment:

.. code-block:: bash

   uv run --no-sync isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct

Make sure the compute node can access the assets required by the task and write to the log
directory. On clusters that require Apptainer or Singularity, use your site's tooling to
package the environment in :ref:`your own image <deployment-docker>`. The former
``cluster_interface.sh`` workflow depends on the Compose profiles from older releases.

Submitting to OSMO
------------------

`NVIDIA OSMO`_ schedules containerized workloads on a cluster. Supply an image that includes
your Isaac Lab checkout, a synchronized uv environment and the ``uv`` executable. Set the
working directory in the image to the checkout so ``uv run --no-sync`` finds that environment.

The workflow definition lives in ``docker/cluster/osmo_multi_gpu_workflow.yaml``. It requests a
single node and scales training across the GPUs on that node through the
:ref:`train_multigpu <train_multigpu-command>` command. The following parameters can be overridden
at submission time:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Parameter
     - Description
   * - image
     - Your container image and tag. The default uses the Isaac Lab 3.0.0 release.
   * - rl_library
     - The RL library used for training. Defaults to ``rsl_rl``.
   * - num_gpu
     - The number of GPUs to train on. When set to ``1``, the single-process ``train`` entry point
       is used instead of ``train_multigpu``.
   * - num_cpu
     - The number of CPUs requested for the node. These are split evenly across the per-GPU worker
       processes via ``OMP_NUM_THREADS``.
   * - memory
     - The amount of memory requested for the node, in GiB.
   * - storage
     - The amount of scratch storage requested for the node, in GiB.
   * - platform
     - The OSMO platform (node type) to schedule on, e.g. ``dgx-h100``.
   * - master_port
     - The port used by the torchrun rendezvous. Only relevant when ``num_gpu`` is greater than 1.
   * - args
     - The arguments forwarded to the training script, e.g. ``--task <task-name> --num_envs 4096``.
       No visualizer is requested by the workflow, so training runs headless.

To submit a job, use the ``osmo`` CLI:

.. code:: bash

    osmo workflow submit docker/cluster/osmo_multi_gpu_workflow.yaml \
      --set image="registry.example.com/my-project/training:v1" \
      --set num_gpu=4 \
      --set args="--task Isaac-Reorient-KukaAllegro --num_envs 4096"

.. _NVIDIA OSMO: https://developer.nvidia.com/osmo
