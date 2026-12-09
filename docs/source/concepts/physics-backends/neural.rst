.. Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
.. All rights reserved.
..
.. SPDX-License-Identifier: BSD-3-Clause

.. _neural-backend:

Neural (World Models)
=====================

The ``isaaclab_neural`` extension lets a learned **world model** replace the physics engine. A task keeps its
ordinary articulation and cameras; the world model supplies the joint state and the camera frames through the same
interfaces.

.. code-block:: text

    Policy / trainer  ->  Task  ->  Isaac Lab  ->  NeuralManager  ->  WorldModel

The world model only generates images. The manager keeps each environment's joint state itself (the reset record's
state at reset, then the last joint target), so joint observations and actions behave as on a physics backend.


Components
----------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Component
     - Role
   * - ``NeuralCfg``
     - ``PhysicsCfg`` selected as the task's ``physics=`` preset. Holds the model configuration and the reset records.
   * - ``NeuralManager``
     - Physics backend (``backend_name = "neural"``). Buffers one joint target per step, calls the model once per
       chunk, and keeps the predicted frames of each view.
   * - ``WorldModel``
     - Abstract model: ``spec()``, ``reset()``, ``write()``, ``update()``, ``read()``, ``close()``.
   * - ``NeuralRendererCfg``
     - Selected as a camera's ``renderer_cfg``, with the model view the camera shows. Copies that view's frames into
       the camera, including its frame history.
   * - ``Articulation``
     - Virtual articulation. Shares the manager's joint state and targets, so the task's joint observation and action
       terms work unchanged. Its reset starts an episode from a reset record. Everything that needs a body raises.
   * - ``at_chunk_boundary``
     - Termination term that lets a condition fire only where environments can reset.
   * - ``RemoteModelCfg``, ``RemoteWorldModel``
     - Client of a world model served by another process (``isaaclab_neural.models.remote``).
   * - ``Cosmos3Cfg``, ``Cosmos3Model``
     - Client of the Cosmos3 service (``isaaclab_neural.models.cosmos3``).


Using a task's configuration
----------------------------

The task declares an ``ArticulationCfg`` and a ``CameraCfg`` as it would for a physics backend, and selects the world
model with ``NeuralCfg(model_cfg=..., reset_manifest=...)`` and ``NeuralRendererCfg()``. The camera needs
``frame_history_length`` equal to the model's chunk length and the model's image size.

* **Views**: a model predicts one or more named camera views (``WorldModelSpec.views``). Each world-model camera shows
  one of them, set with ``NeuralRendererCfg(view=...)``; for a model with one view, ``view`` can stay ``None``.
  Several cameras of a multi-view model each select their own view.
* **Outputs**: a model predicts one or more camera outputs per view (``WorldModelSpec.outputs``, default
  ``("rgb",)``), named as camera data types. A camera requests them in ``data_types``, and
  ``NeuralRendererCfg.outputs`` declares their layout, RGB by default; for depth, for example, add
  ``RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32)``.
* **Joints and limits** come from the spawned USD asset (a URDF spawner converts to USD): the movable joints in
  traversal order, or in the order of ``ArticulationCfg.joint_ordering``, which must match the reset records. Joint
  limits are read from the USD, and ``soft_joint_pos_limit_factor`` applies as usual. Movable joints are revolute or
  prismatic; a joint with several axes, such as a spherical or D6 joint, raises.
* **Observations and actions**: ``joint_pos`` terms read the joint state and ``JointPositionAction`` writes the target.
  Velocity and effort targets, poses, forces and physical properties raise ``NotImplementedError``.
* **Resets**: ``Articulation.reset``, which the scene calls before the reset events, samples a reset record
  (``image``, ``state``, ``prompt``, ``split`` in the JSON manifest) and starts the episode from it: the record's start
  image becomes the camera's frames (``image`` is a path, ``{view: path}``, or ``{view: {output: path}}`` with ``.npy``
  arrays for outputs other than RGB), and its joint state the joint state and the default joint position. The model
  restarts the environment from the record's image and prompt at the end of the next chunk, before it predicts that
  chunk.

  The standard ``reset_joints_by_offset`` and ``reset_joints_by_scale`` events therefore start from the record; a
  non-zero range moves the joints away from the start image the model sees, so randomize through the records instead.
  ``reset_scene_to_default``, the default reset event, also resets the root pose, which the world model does not have,
  so a task replaces the default event configuration. Training samples records at random; other splits visit them in
  order. ``envs_per_reset_record`` consecutive environments share a record (default 1); a group-relative algorithm
  such as GRPO sets it to its group size so that a group compares rollouts of one scene.
* **Device**: joint state, targets, frames and the start images of the split's records stay on the simulation device.
  Resets and the steps inside a chunk read nothing back to the host. The step that ends a chunk, which waits for the
  model anyway, reads which environments reset, since the records' prompts are host strings.


Timing
------

A model predicts ``chunk_length`` frames from ``chunk_length`` joint targets. Use ``sim.dt = 1 / fps`` and a
``decimation`` that divides the chunk length; with ``decimation = 1``, one environment step is one frame. The model
runs on the step that completes a chunk, and the frames of a chunk arrive together, so a reward on them is paid in
that step.

Isaac Lab resets an environment in any step in which a termination fires, but the model can only restart between
chunks, so a reset in the middle of a chunk raises when the chunk ends. Run every termination, the time-out too,
through ``at_chunk_boundary``, with the condition and its parameters as the term's parameters:

.. code-block:: python

    done = DoneTerm(func=at_chunk_boundary, params={"term": my_condition, "term_params": {...}})
    time_out = DoneTerm(func=at_chunk_boundary, params={"term": mdp.time_out}, time_out=True)

* The condition is judged on the step that completes a chunk. A condition that stays true, such as a success, a
  failure or the time limit, is caught at the next boundary, at most one chunk late; one that holds only briefly
  inside a chunk is missed.
* Episodes can therefore have any length, including the random first episode lengths some trainers use
  (rsl_rl's ``init_at_random_ep_len``).
* Each environment resets at its own next boundary; it does not wait for the others.


Add a world model
-----------------

Implement the ``WorldModel`` interface, subclass ``ModelCfg`` and set its ``class_type``. The manager builds the model
as ``class_type(cfg, num_envs, device)`` with the simulation device, and the model keeps what it needs of those:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Method
     - Responsibility
   * - ``spec()``
     - Chunk length, frame rate, image size, the largest number of environments, the inputs it needs, and the names
       of the views and outputs.
   * - ``reset(env_ids, images, prompts, seeds)``
     - Restart the selected environments (host lists) from their start frames, ``{view: {output: (K, H, W, C)}}``.
       Called right before ``update()``, for the environments that reset since the last chunk.
   * - ``write(name, value)``
     - Set one of the inputs the spec lists, named by ``WorldModelAttribute``: the chunk's joint targets
       ``(N, T, J)`` (``JOINT_TARGETS``) or the joint state before the chunk ``(N, J)`` (``START_JOINT_STATE``).
       Called before every ``update()``.
   * - ``update()``
     - Predict the next chunk from the inputs written.
   * - ``read(view, output)``
     - Return one output of one view from the last update, as frames ``(N, T, H, W, C)``.
   * - ``close()``
     - Release resources.

Frames and inputs are torch tensors on the device. Each written input is the manager's buffer, reused for the next
chunk, so a model that keeps it copies it. A new input needs the backend to provide it as a ``WorldModelAttribute``;
the manager rejects a model whose spec needs one it does not provide. Construction is cheap; load the weights on the
first call.


Models in their own process
---------------------------

``isaaclab_world_model`` owns the transport-independent ``WorldModel``, ``WorldModelSpec`` and ``TensorSpec``
contracts. It installs no simulation, transport or inference dependencies. Providers can implement ``WorldModel``
locally or wrap their own client and server. ``isaaclab_neural.world_model`` keeps its existing type exports.

The reference remote implementation is optional. Install the client with ``uv sync --extra world-model-remote``
in a source checkout, or select ``isaaclab_neural[remote]`` when installing the package. The client installs
``isaaclab_world_model_transport``, not the server. Install ``isaaclab_world_model_server`` only in the server
environment (or select the checkout's ``world-model-server`` extra). The ``test`` extra also installs the server
for integration tests.

A model whose framework should not be installed next to Isaac Lab can run in its own process and Python environment,
served by the optional ``isaaclab_world_model_server`` reference implementation. Its service keeps the weights loaded between sessions and serves one
session at a time. ``RemoteWorldModel`` is the client: it reads the chunk length, frame rate, image size and inputs
from the service, sends start images and inputs, and receives frames.

To serve a model, implement ``ServedModel`` (``isaaclab_world_model_server.service``) in the model's environment:
``capabilities`` declares the chunk length, frame rate, image size and the inputs a step needs, and a session resets
environments from start images and returns an RGB chunk for given inputs. Then call ``serve(model, endpoint)``. Inputs
named like ``WorldModelAttribute`` values reach the service as the backend writes them, and a task selects the model
with ``NeuralCfg(model_cfg=RemoteModelCfg(endpoint=...))``. A model with other inputs, such as Cosmos3's controls,
subclasses ``RemoteWorldModel`` and computes them in ``encode``.

With the service on the same machine and a GPU this process can access directly, chunks stay on the GPU (CUDA IPC,
Linux); otherwise they go through the socket, which carries the frames of up to 17 environments of 16 frames at
480 x 640 per message. ``RemoteModelCfg.transport`` forces either one.

A request that fails, or gets no reply within ``RemoteModelCfg.timeout``, raises in the simulation: the model may
already have advanced its environments, so the client does not retry it. The service closes the session and keeps the
weights loaded, so the next run connects without reloading them.

Several services can share the environments, for example one per GPU: set ``RemoteModelCfg.endpoint`` to a list. The
environments are split into contiguous shares of near-equal size, one per service in list order: with 5 environments
and 2 services, 0-2 on the first and 3-4 on the second. Every chunk sends each service its share before waiting for
any reply, so the services generate at the same time, and a chunk lasts as long as the slowest service. The services
must agree on chunk length, frame rate, image size and inputs, and each needs at least one environment. If one
service fails, the client closes every session.


Cosmos3
^^^^^^^

Cosmos3 runs in the Cosmos Framework's environment. In a server terminal, create that environment at commit
``3a84cd3b67f60520f523e184fa7b82011bc75cb4`` of `cosmos-framework <https://github.com/NVIDIA/cosmos-framework>`_,
install the world-model server package into it, and start the service with a ``unified_v1`` checkpoint:

.. code-block:: bash

    cd "$COSMOS_FRAMEWORK_ROOT"
    uv sync --locked --all-extras --group=cu130-train
    uv run --no-sync uv pip install --editable "$ISAAC_LAB_ROOT/source/isaaclab_world_model" \
        --editable "$ISAAC_LAB_ROOT/source/isaaclab_world_model_transport" \
        --editable "$ISAAC_LAB_ROOT/source/isaaclab_world_model_server"
    export LD_LIBRARY_PATH=
    uv run --no-sync isaaclab-cosmos-world-model-server --checkpoint "$COSMOS3_CHECKPOINT"

Wait for ``World model ready at ...``, then run the task in the Isaac Lab environment. A task selects the model with
``NeuralCfg(model_cfg=Cosmos3Cfg(joint_mapping=...))``. ``Cosmos3Model`` converts joint targets to 59 normalized
controls with the task's ``JointMappingCfg``, so the robot description and the normalization stay with the task.

The service's ``--mode window`` (default) generates any number of environments as one batch, each with its own start
frame, prompt and seed; ``--mode session`` serves one. A batch needs little memory beyond the weights, but is not
faster per environment on a GPU that one environment already uses fully: on an RTX PRO 6000, a chunk takes about 3 s
per environment at any batch size. ``scripts/benchmarks/benchmark_cosmos3_world_model.py``, run in the Framework
environment, measures time and memory for each batch size.

To use several GPUs, start one service per GPU, each in its own terminal with its own device and endpoint; each loads
its own copy of the model:

.. code-block:: bash

    cd "$COSMOS_FRAMEWORK_ROOT"
    export LD_LIBRARY_PATH=
    uv run --no-sync isaaclab-cosmos-world-model-server --checkpoint "$COSMOS3_CHECKPOINT" --device cuda:1 \
        --endpoint unix:///tmp/isaaclab-cosmos3-gpu1.sock

Start the second with ``--device cuda:2 --endpoint unix:///tmp/isaaclab-cosmos3-gpu2.sock``, and set
``Cosmos3Cfg.endpoint`` to the list of both:

.. code-block:: python

    Cosmos3Cfg(endpoint=["unix:///tmp/isaaclab-cosmos3-gpu1.sock", "unix:///tmp/isaaclab-cosmos3-gpu2.sock"], ...)

The medical-pad task
^^^^^^^^^^^^^^^^^^^^

``Isaac-Cosmos3-Medical-Pad-Unfold-v0`` is a manager-based task on this backend. It uses ``JointPositionAction`` over
the 58 recorded H2 joints, a ``joint_pos`` observation and the head camera's image, and has no reset event. Its reward
and its success and failure terminations read one ``ClassifierTracker``, which judges each generated chunk frame by
frame:

* An episode **succeeds** (**fails**) at the first frame that completes 30 consecutive frames of the classifier's best
  (worst) class. The streaks continue across chunks and start again with each episode.
* The **reward** is the sum of the classifier's per-frame progress up to and including that frame; later frames
  belong to an episode that has already ended. The term's weight is the frame rate, which cancels the reward manager's
  ``step_dt`` scaling.
* The **terminations** report the outcome when the chunk completes. Episodes also time out after 30 chunks.

The URDF import needs the ``importers`` extra. The task fixes the 17 joints that the reset records do not cover, so
the articulation's joints are exactly the 58 recorded ones. The task also needs the ``ov`` extra: its default
configuration routes commands and generated camera chunks through OVStage, using ``OvstageImageRendererCfg``.

Prepare its checkpoints and start the service from the Isaac Lab checkout, with the Framework environment:

.. code-block:: bash

    cd "$ISAAC_LAB_ROOT"
    uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync python scripts/tools/cosmos/prepare_medical_pad.py --download
    export LD_LIBRARY_PATH=
    uv run --project "$COSMOS_FRAMEWORK_ROOT" --no-sync isaaclab-cosmos-world-model-server \
        --checkpoint .pretrained_checkpoints/medical_pad_unfold/world_model

``prepare_medical_pad.py`` checks the model files listed in the task's ``assets/artifacts.json`` and points the world
model's config at them; it also copies the Framework's action statistics, which the task's joint mapping reads in the
Isaac Lab environment. Then, in the Isaac Lab environment, replay recorded controls into ``generated.mp4``, or run the
task:

.. code-block:: bash

    uv sync --extra importers --extra video --extra ov
    uv run python scripts/tools/cosmos/cosmos3_replay.py --output outputs/cosmos3/replay
    uv run python scripts/environments/random_agent.py --task Isaac-Cosmos3-Medical-Pad-Unfold-v0 --num_envs 2

Train a PPO policy from the head camera's image and the joint positions with ``rsl_rl``. Window mode generates all
environments as a batch. Start with a few environments and iterations, and use the batching measurements above
before increasing the batch size:

.. code-block:: bash

    uv run isaaclab train --rl_library rsl_rl --task Isaac-Cosmos3-Medical-Pad-Unfold-v0 --num_envs 2 --max_iterations 3


Typed models and simulation attributes
--------------------------------------

The articulation manager is a compatibility adapter for joint-command-conditioned video models. Its joint
positions are the commanded positions, not predicted or physically measured positions. It checks this capability
and typed layouts when binding a model. Models that predict root or object state can instead use
``isaaclab_neural.ovstage_data.OvstageModelData`` to bind their data directly to simulation attributes.
This interface remains experimental.

``TensorSpec`` (in ``isaaclab_world_model``, also available from ``isaaclab_neural.world_model``)
describes one tensor per environment. Its shape excludes the environment dimension; temporal outputs include
the chunk dimension. It declares dtype, units, coordinate frame and semantics (``command``, ``state`` or
``observation``). Supported dtypes are ``uint8``, ``float32``, ``int64`` and ``bool``. Bindings must match all
these fields; they do not silently convert coordinates or units.

Local models declare ``WorldModelSpec.input_specs``, ``output_specs`` and ``reset_specs``. Output and reset
names have the form ``entity/attribute``; ``read()`` returns each of them. A model
can return different shapes and modalities for different entities, or state alone with ``image_size=None``.
The legacy ``views``, ``outputs`` and ``image_size`` fields describe the articulation camera adapter.

Served models declare the same layouts as dictionaries in their capabilities: ``inputs``, ``outputs`` and
``reset_inputs``. For example:

.. code-block:: python

    from isaaclab_world_model import TensorSpec

    outputs = {
        "robot/position": TensorSpec((16, 3), "float32", "m", "world", "state").to_dict(),
        "front/rgb": TensorSpec((16, 480, 640, 3), "uint8").to_dict(),
        "wrist/depth": TensorSpec((16, 240, 320, 1), "float32", "m", "camera").to_dict(),
    }

A typed served session returns a flat dictionary keyed by these names. Its reset receives a flat dictionary
matching ``reset_inputs``. ``RemoteWorldModel`` forwards native inputs without requiring a subclass and
reconstructs the local nested output dictionaries. A model-specific encoder such as Cosmos keeps its own
input mapping. ``step_tensors()`` returns named outputs; ``step_inputs()`` and Cosmos's ``step_controls()``
retain the single-RGB-tensor return used by existing replay and benchmark scripts.

Adapters that omit ``outputs`` and ``reset_inputs`` retain the original single-view RGB step and image reset.
Services must agree on the complete typed contract before a multi-service session opens. Both socket and
CUDA IPC output paths validate shapes and dtypes. Controls and reset inputs still cross the host/socket
boundary; CUDA IPC avoids host staging for output tensors only.

OVStage bindings and progression
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a task using ``NeuralCfg``, set its optional ``data`` configuration to select stage-backed execution:

.. code-block:: python

    from isaaclab_neural.ovstage_data_cfg import AttributeBindingCfg, OvstageModelDataCfg
    from isaaclab_ov.renderers import OvstageImageRendererCfg

    physics.data = OvstageModelDataCfg(
        inputs={
            name: AttributeBindingCfg(prim_path="/World/envs/env_.*/Robot", attribute=f"model:{name}")
            for name in ("joint_targets", "start_joint_state")
        },
        outputs={
            "camera/rgb": AttributeBindingCfg(prim_path="/World/envs/env_.*/Camera", attribute="sensor:rgb")
        },
    )
    camera.renderer_cfg = OvstageImageRendererCfg(chunk_length=16, attributes={"rgb": "sensor:rgb"})
    camera.frame_history_length = 16

Each expression must match one prim per environment in the same traversal order as the articulation and camera.
Bind exactly the model's input and output names. Typed model layouts remain authoritative; legacy joint and
camera layouts are resolved from the scene. Configuration alone does not import the OVStage runtime.

The manager creates the shared stage before cameras initialize. At each chunk boundary it writes accumulated
commands, commits their snapshot, reads that snapshot through ``OvstageModelData``, steps the model, and commits
the generated outputs. Camera observations and reward terms then read the stage. Model selection and transport
remain independent of these bindings, so local models and ``RemoteWorldModel`` use the same lifecycle.

An episode reset updates only selected environments through its device mask. ``sim.forward()`` commits their
starting observations before consumers run; the standard manager-based environment calls it after resets.
The initial history repeats the starting image with the same physical reset timestamp in every slot. Generated
chunks carry strictly increasing physical sample times. The model itself receives prompts and seeds at its
existing host reset boundary, immediately before the next inference. A full simulation reset rebinds assets,
model data and cameras and restarts the chunk clock.

``data=None`` retains direct delivery through ``NeuralRendererCfg``. The manager still supports joint-command
inputs and camera outputs only; predicted root/object state and other native inputs use the standalone adapter
below until their asset views and scheduling are integrated.

``AttributeBinding`` names one prim per environment, in environment order, a stage attribute and its
``TensorSpec``. Construct ``OvstageModelData(stage_backend, model, inputs, outputs, device)`` with a binding
for every declared input and output. Give each output attribute one writer, using separate attributes for
commands and predicted state. The adapter checks duplicate output destinations, including metadata attributes.

The application owns the progression order:

1. Call ``data.write_inputs(values)`` to write and seal a complete input snapshot, or write input attributes with
   producer-stream ordering and commit them through ``OvstageBackend.commit()``.
2. Call ``data.step(input_ordinal, sample_times_ns)``. Times are an ``int64`` device tensor of shape
   ``(num_envs, chunk_length)`` in physical nanoseconds. The ordinal selects the input snapshot; it is not
   interpreted as physical time. The adapter reads inputs, runs the model and commits the outputs.
3. Update camera or state consumers. Do not commit a shared stage while another producer still intends to
   write at that ordinal. The adapter does not replace the application's scheduler.

Outputs are explicit chunk arrays, so this does not require OVStage to retain a time series. Each output
attribute has companion ``:episode`` (``int64[1]``), ``:time_ns`` (``int64[chunk_length]``) and ``:valid``
(``bool[1]``) arrays. A reset invalidates only the selected environments before calling the model. It occurs
between synchronous chunks. The existing model reset API takes host IDs; the adapter does not convert GPU
masks into IDs.

For externally scheduled inference, capture ``generation = data.episode.clone()`` before inference and call
``data.publish(outputs, generation, sample_times_ns)`` when it completes. Publication drops environments whose
episode changed, whose time moved backwards or repeated, or whose chunk times are not strictly increasing.
Generation filtering protects output publication; it does not cancel inference or repair a model's internal
state. Serialize reset against any outstanding inference on the same stateful model.

OVStage's placed reads can own temporary device storage. The adapter waits for its consumer stream before
releasing that storage, and waits for writes before reusing source buffers. These boundary waits are required
by the current runtime. Tensor metadata checks and generation masks do not read device values on the host.

Camera chunks
^^^^^^^^^^^^^

``OvstageImageRendererCfg`` supports an ``attributes`` map from camera output names to stage attributes and
an ``outputs`` map of ``RenderBufferSpec`` layouts. For chunk output, set ``chunk_length`` and the camera's
``frame_history_length`` to the same value greater than one. The renderer requires the companion provenance
attributes above, copies the complete chunk into history, and publishes its last frame as the current output.
All requested modalities must agree on episode and sample times. Invalid episodes clear their history;
repeated reads do not report new samples. Provenance is available as device tensors in
``CameraData.info[output_name]`` under ``episode``, ``time_ns`` and ``valid``.

The default configuration continues to consume one latest RGB image from ``sensor:rgb`` without provenance.
Its existing behavior retains that image across reset until the producer replaces it. This mode is suitable
for a latest-image display; use chunk mode when rewards or observations require generated frame history.

Tests
-----

The tests need no model weights. The typed-model tests exercise deterministic root dynamics, object inputs,
two RGB/depth views, partial resets, socket sharding and CPU/CUDA OVStage camera publication. CUDA IPC tests
require Linux and run the service in a separate process. OVStage tests require the ``ov`` dependencies.
The medical-pad tests compare direct and stage-backed observations, rewards, chunk histories and partial resets
exactly, and cover a full simulation rebuild. The CUDA camera test checks command reads, provenance and mask resets.

.. code-block:: bash

    uv run python -m pytest source/isaaclab_neural/test -q
