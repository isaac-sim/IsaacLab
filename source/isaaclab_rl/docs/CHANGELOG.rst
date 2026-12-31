Changelog
---------

.. towncrier release notes start

7.0.2 (2026-12-31)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``--checkpoint <run directory>`` in RSL-RL play and export and in TorchRL play. Play could load a sibling run
  whose name extends the directory name and failed for a trailing slash or a relative path, and RSL-RL export failed
  for any run directory. All three now load the newest checkpoint in that directory, as training does.


7.0.1 (2026-12-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed symmetry compilation for articulations with repeated body names.


7.0.0 (2026-12-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Shared configuration traversal for checkpoint renderer discovery while excluding visualizer streaming cameras.
* Reduced redundant computation in TorchRL PPO training and added optional CUDA graph compilation
  of the minibatch loss with ``agent.compile_loss=true``.

Removed
^^^^^^^

* **Breaking:** Removed the unused ``--disable_fabric`` option from play and simple agents. Omit the flag when
  launching them.
* **Breaking:** Removed support for ``--kit_args`` in the entrypoint dispatcher. Omit this option when launching tasks.
* **Breaking:** Removed :func:`~isaaclab_rl.entrypoints.common.enable_cameras_for_video`. Camera rendering no longer needs a
  launcher flag.


6.0.0 (2026-12-23)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed support for absolute RMPflow actions in the zero agent. Use differential IK instead.


5.10.0 (2026-12-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_rl.utils.pretrained_checkpoint.get_pretrained_checkpoint_task`, which names the task whose
  published checkpoints a task plays.

Changed
^^^^^^^

* Changed ``--checkpoint pretrained`` to play an MDP2 task, ``<task>-MDP2``, with the published checkpoint of
  ``<task>``, the task it migrates, as no checkpoint is published under MDP2 task names. A registration's
  ``pretrained_checkpoint_task`` keyword names another task.


5.9.0 (2026-12-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg.reflections`,
  :attr:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg.observations` and :attr:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg.actions`,
  which describe symmetry augmentation by reflection planes and the data pattern of each observation and action term,
  such as vector components, joints, bodies, rays or images. Joints take their signs from their asset's joint axes,
  and their axes and default positions must reflect onto their mirror joints'.
* Added :func:`~isaaclab_rl.rsl_rl.compile_symmetry`, which compiles them once from the environment's term layout into
  one gather per observation group and combination of reflections, and rejects patterns that do not match the terms.

Changed
^^^^^^^

* Changed :attr:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg.data_augmentation_func` to default to None, in which case the
  RSL-RL runner compiles the configured reflections with :func:`~isaaclab_rl.rsl_rl.compile_symmetry`. Runners built
  directly from ``to_dict(agent_cfg)`` instead of with ``create_rsl_rl_runner`` must set it themselves.


5.8.2 (2026-12-17)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Preserved the final TensorBoard metrics when a Ray Tune training process exited between polling intervals.


5.8.1 (2026-12-15)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Ray Tune log directory detection for RSL-RL and skrl training runs with a custom run name
  by logging the experiment name after appending its suffix.
* Fixed :class:`~isaaclab_rl.rl_games.RlGamesVecEnvWrapper` raising a ``KeyError`` when explicit ``obs_groups``
  omit ``"states"`` or ``"obs"``. Missing keys now take the defaults used when ``obs_groups`` is None: ``policy`` as
  observations and ``critic``, when the environment provides it, as states. Unknown keys raise a ``ValueError``.


5.8.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added logging of MDP2 environments to the RSL-RL runner: once per iteration, it logs
  :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_logs` in place of the logs of each step, and the images of
  :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_images`.

Fixed
^^^^^

* Fixed in-process training, playback and export runs leaving PyTorch determinism enabled for the caller after a
  ``--deterministic`` run; the dispatcher now restores the caller's settings when the run returns.


5.7.1 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed RSL-RL LEAPP TorchScript deployment on CUDA by capturing the policy on the environment device instead of embedding a CPU transfer.


5.7.0 (2026-12-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added short names to ``--agent`` for every RL library: ``--agent sac`` selects
  ``<library>_sac_cfg_entry_point``. Full entry point keys still work.

Changed
^^^^^^^

* Changed the RSL-RL, RL-Games, and Stable-Baselines3 command-line overrides to set the agent device only when
  ``--device`` is given.

Fixed
^^^^^

* Fixed the RL-Games wrapper bootstrapping episodes that terminated and timed out on the same step, and the
  Stable-Baselines3 wrapper bootstrapping time-outs of finite-horizon tasks. All wrappers now bootstrap only
  time-outs that did not terminate, and only for infinite-horizon tasks.


5.6.0 (2026-12-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_rl.utils.pretrained_checkpoint.get_pretrained_checkpoint_agent_entry_point` and
  :func:`~isaaclab_rl.utils.pretrained_checkpoint.get_pretrained_checkpoint_agent_variant` to name published checkpoints.
* Added the ``logger`` format to ``--capture_env_sensors_format``, which sends captured sensor frame grids to the
  RSL-RL run's own logger (TensorBoard or W&B) through the ``"images"`` step info.
* Added environment training progress to RSL-RL training checkpoints: for an environment with ``checkpoint`` and
  ``restore`` methods, such as :class:`~isaaclab_experimental.envs.MDP2RLEnv`, the runner saves its progress, such as
  its curricula's, with each checkpoint and restores it when training resumes.

Changed
^^^^^^^

* Bumped the RSL-RL dependency to ``rsl-rl-lib-extras`` 6.1.0.0. Resumed runs now continue at the
  iteration after the loaded checkpoint instead of repeating it, and the RND ``weight_schedule.final_value``
  is scaled by the environment step ``dt`` like ``weight``.

Fixed
^^^^^

* Fixed ``--checkpoint pretrained`` loading the published checkpoint for another ``--agent`` configuration, such as
  RSL-RL SAC or skrl IPPO. Those configurations now fetch their own checkpoint name and report when none is published.


5.5.3 (2026-12-08)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed PBT checkpoint exchange by storing tensor and NumPy scalar objectives as Python numbers and retrying
  complete metadata reads through the shared YAML I/O. Existing Python integer scores retain their exact values.


5.5.2 (2026-12-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``--video`` in the ``train`` and ``play`` entrypoints failing deep into startup when ``moviepy`` is missing. The check now runs before the simulation launches and tells the user to install the ``video`` extra.
* Improved RLinf checkpoint directory errors to report the directory, required ``full_weights.pt`` filename,
  and number of matching files when no unique weights file was found.
* Fixed RLinf PPO resume from post-warmup checkpoints by restoring the actor and critic optimizer layout
  before DCP loading, and rejected warmup checkpoints whose progress could not be restored safely.


5.5.1 (2026-12-05)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the ``isaac_rtx`` and ``auto_rtx`` renderer types from pretrained checkpoint backend discovery.


5.5.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added RSL-RL SuperMimic configuration, physical successor observations, and shared single- and multi-GPU training. Learning, networks and replay use ``rsl-rl-lib-extras``.
* Added playback of published motion checkpoints and LEAPP export with observation history and reference-motion inputs.
* Added LEAPP export for proprioceptive model-based motion actors, including observation history, motion transitions and physical joint outputs.
* Added ``play --rl_library rsl_rl --evaluate`` for bounded episode reward, duration and termination reporting on manager-based tasks, using the existing playback configuration and checkpoint lifecycle.
* Added an optional ``runner.isaaclab_context`` training recipe setting with merged training environment overrides around RLinf worker initialization and training, without adding environment constructor parameters.
* Added shared runner construction for training, playback, export, and benchmarks, including qualified
  runner callables and terminal-observation configuration before environment creation.
* Exposed compilation settings on the base runner configuration, including distillation.
* Added typed SAC model, distribution, network, and algorithm configurations with native RSL-RL defaults.
* Forwarded terminal observations through the vector wrapper without changing the environment's extras.
* Defaulted the SAC cosine learning-rate schedule length to the run's ``max_iterations`` times ``num_updates``.

Changed
^^^^^^^

* Preserved the ``newtonkaminodvi`` checkpoint identifier for the renamed ``KaminoSCCSolverCfg``.
* Changed the SuperMimic runner configuration to enable ``compute_final_obs`` instead of the removed every-step final
  observations, and the RSL-RL dependency to ``rsl-rl-lib-extras`` 6.0.0.2.
* Updated the ``--video`` help text for the renamed ``newton`` visualizer type.
* Mapped playback and export checkpoints to the selected agent device.
* Delegated optional optimizer restoration to native RSL-RL checkpoint loading.
* Rejected published PPO checkpoints for ``OffPolicyRunner`` agents in playback and export.
* Updated LEAPP export sessions to version 0.8.1 with session-scoped RGB normalization and
  tensor-broadcasting function patches. Retained explicit recurrent-state capture and
  numerical validation across changing inputs and inference resets.
* Included simulator-free LEAPP export tests in kitless CI selection.

Deprecated
^^^^^^^^^^

* Deprecated ``--frontend warp``: MDP2 replaces it, with its ``-MDP2`` tasks.

Fixed
^^^^^

* Unified RSL-RL training and benchmark checkpoint selection, including configured student resume.
* Kept explicit checkpoint references separate from configured filename patterns and resolved run directories directly,
  including relative paths and names containing regular-expression characters.
* Preserved the published dance checkpoint sensor, history and motion-window interfaces on the shared physical task for playback and LEAPP export.
* Exported newly trained SuperMimic actors with explicit reference inputs and the shared task observation functions.
* Reused the RSL-RL playback and LEAPP export flows, standard observation history and action annotations for motion policies; retained explicit checkpoint paths or URLs.
* Supported direct single-agent and multi-agent environments when configuring every-step pre-reset observations.
* Fixed RLinf training and playback to pass the CLI task override to worker registration.
* Preserved split-specific environment overrides from RLinf recipes when merging command-line overrides, replacing conflicting recipe keys including backend preset selectors.
* Resolved ``--checkpoint latest`` and ``best`` in RLinf playback against the training task id recorded in
  run manifests, so recipes with a separate evaluation task id find their checkpoints.
* Resolved a relative RLinf ``--config_path`` to an absolute directory, which Hydra requires.
* Selected LEAPP observation groups from the runner's resolved actor or distillation-student observation
  set, including groups consumed by custom encoders, and rejected policies outside the supported MLP/CNN/RNN family.
* Captured RSL-RL policies on CPU during LEAPP export to avoid unsupported device-specific fused inference operators.
* Aligned the RSL-RL dependency with the validated SAC implementation and checkpoint-selection API.
* Made RSL-RL timeouts exclusive of true terminations, so PPO and replay algorithms did not
  bootstrap episodes that reached a failure and a time limit on the same step.
* Selected the registered default RL library of experimental tasks, such as ``Isaac-Cartpole-MDP2``, when
  ``--rl_library`` is not given.


5.4.1 (2026-11-19)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_experimental.envs.MDP2RLEnv` to the environment types that the RL wrappers accept.

Changed
^^^^^^^

* Changed pretrained checkpoint lookup to resolve the ``newton_optix`` renderer like ``newton_warp``.


5.4.0 (2026-11-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--export_deployment_usd`` to the training entry points, exporting environment 0 to
  ``deployment.usda`` in the run's log directory before startup events.


5.3.3 (2026-11-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added trailing ``KEY=VALUE`` environment config overrides, such as ``physics=newton_mjwarp``, to the RLinf
  ``train`` and ``play`` commands. They are applied in every RLinf train and eval environment worker.


5.3.2 (2026-11-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab_rl.sb3.process_sb3_cfg` giving every ``lin_<value>`` schedule the value of the last one
  parsed. With ``learning_rate: lin_3e-4`` and ``clip_range: lin_0.2``, the learning rate started at 0.2.


5.3.1 (2026-11-03)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Required a checkpoint for custom distillation algorithms before creating the training environment.
* Included student observation groups when exporting distilled policies to LEAPP.


5.3.0 (2026-10-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``"warp"`` as an ``ml_framework`` option to :func:`~isaaclab_rl.skrl.import_skrl_runner` and to the
  ``--ml_framework`` argument of the skrl train/play entrypoints, enabling training with skrl's Warp
  implementation. Install it with the ``skrl`` extra.

Changed
^^^^^^^

* Changed the minimum supported skrl version to 2.1.1, which is required for the Warp ML framework.
* Changed the skrl train/play run summary to show the selected ML framework.

Fixed
^^^^^

* Fixed ``--checkpoint latest`` loading the best-reward checkpoint instead of the newest one for skrl runs and for
  rl_games runs whose config name sorts after ``last_``, such as ``shadow_hand`` or ``reach_franka``. The selector
  now picks the newest periodic or ``score_to_win`` checkpoint and falls back to the previous behavior when there
  are none.


5.2.2 (2026-10-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Selected recording sources from composed visualizer configs while preserving shared image views
  and headless, on-demand capture when no window was selected.

Fixed
^^^^^

* Preserved physics, renderer, and visualizer selector aliases when filtering external task callback arguments.


5.2.1 (2026-10-17)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed random-agent playback for direct multi-agent tasks by generating batched actions for each agent.


5.2.0 (2026-10-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_rl.rsl_rl.RslRlMLPModelCfg.GaussianDistributionCfg.std_range` to clamp the standard
  deviation of RSL-RL Gaussian output distributions, exposing the existing ``std_range`` argument of RSL-RL.

Fixed
^^^^^

* Fixed TorchRL wrapper stepping when its output device differs from the simulation device.
* Updated RLInf configuration loading for compatibility with Hydra 1.4.


5.1.0 (2026-10-13)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--no-resume_optimizer_state`` to RSL-RL training to restore checkpoint models and iteration with a fresh policy optimizer. RND retained its separate optimizer state.

Fixed
^^^^^

* Allowed a further Ctrl+C during environment shutdown to force process termination.
* Loaded installed downstream task registrations in direct distributed workers before selecting the training backend.


5.0.0 (2026-10-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--seed`` to the RL-Games export command, matching the RSL-RL export command.

Changed
^^^^^^^

* **Breaking:** Changed the RSL-RL, RL-Games, and Stable-Baselines3 workflows to run the agent on the simulation's
  device, as skrl and TorchRL do. They ignored ``--device`` for the agent outside distributed runs and used the
  agent configuration's ``cuda:0``; pass ``--device`` to choose where both run.

Fixed
^^^^^

* Fixed ``--checkpoint pretrained`` rejecting tasks that run on a Newton Kamino solver, such as
  ``Isaac-Fourbar-Pole-Swingup``. Newton solvers are named after their config class, for example
  ``newtonkaminopadmm``.
* Fixed RLinf playback launched with ``uv run`` failing when Ray attempted to upload working directories larger
  than 512 MiB. The upload is now disabled for both RLinf training and playback.


4.0.1 (2026-10-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Applied task play-mode configuration during LEAPP exports so inference-only resources are initialized correctly.


4.0.0 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``[INFO]`` messages printed by the training, playback, export, and simple-agent entry points
  and the Weights & Biases helpers to ``logger.info``. They still print as ``[INFO]: <message>`` by default.

Removed
^^^^^^^

* **Breaking:** Removed the legacy RSL-RL policy configuration classes, deprecated model fields,
  and automatic configuration migration. Define ``actor`` and ``critic`` or ``student`` and
  ``teacher`` model configurations directly, and use ``distribution_cfg`` for stochastic models.
* **Breaking:** Removed ``export_policy_as_jit`` and ``export_policy_as_onnx`` from
  ``isaaclab_rl.rsl_rl``. Use the RSL-RL runner methods ``export_policy_to_jit`` and
  ``export_policy_to_onnx`` instead.
* Removed obsolete runtime RSL-RL minimum-version checks; the project dependency provides
  the supported version.


3.0.0 (2026-10-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** The zero and random agents no longer open the Newton GL visualizer by default. Pass
  ``--visualizer newton_gl`` to open it.
* **Breaking:** ``--video`` takes an optional source, ``--video [SOURCE]``, and ``--visualizer`` still decides
  which visualizers open a window:

  * ``--video`` (``--video viz``): the first capture-capable visualizer ``--visualizer`` selects, else a headless
    ``newton_gl``, also when only streaming visualizers such as ``viser`` or ``rerun`` are selected.
  * ``--video viz:<type>`` (``kit``, ``newton_gl``, ``newton_rtx``): the selected visualizer of that type, else an
    extra headless one, e.g. ``--video viz:newton_gl --visualizer viser``.
  * ``--video sensor:<name>[:<channel>]``: that scene sensor; no visualizer is added.

  A Hydra override is never taken as the source: ``--video presets=newton_mjwarp`` records from ``viz`` and
  applies the preset. ``--video`` without ``--visualizer`` now records from a headless ``newton_gl`` instead of a
  headless Kit; pass ``--video viz:kit`` for the previous behavior.
* Accepted bare visualizer types in ``--video``, so ``--video newton_gl`` is equivalent to
  ``--video viz:newton_gl``.
* **Breaking:** :func:`~isaaclab_rl.entrypoints.common.pre_launch_video_config`, called before
  :func:`~isaaclab.app.launch_simulation`, adds a recorder for the ``--video`` source unless the environment config
  declares recorders, and no longer selects ``--visualizer kit`` or sets ``headless``; the launch resolves the
  source. :func:`~isaaclab_rl.entrypoints.common.apply_video_recording`, called inside the launch, only applies the
  output directory, ``--video_length`` and ``--video_interval``. The zero and random agents now configure
  recording after the launch.
* :func:`~isaaclab_rl.entrypoints.common.enable_cameras_for_video` only enables cameras for
  ``--capture_env_sensors``; the launch enables the rendering a video source needs.
* The ``video`` field of the :mod:`isaaclab_rl.entrypoints.api` requests takes a ``--video`` source string as
  well as a bool.
* ``get_pretrained_checkpoint_backend_names`` ignores the renderers of visualizer configs, so a published
  checkpoint lookup with a visualizer selected, e.g. ``--visualizer newton_gl`` or ``--visualizer kit``, no longer
  asks for a ``newton`` or ``rtx`` render-backend checkpoint.

Fixed
^^^^^

* Fixed Isaac Sim crashing at startup in OpenBLAS's at-fork handler when ``moviepy`` is installed: the
  reinforcement learning entry points imported the environment runtime, and with it the video recorder's
  ``moviepy`` and SciPy, before the launch.
* Corrected zero-agent hold actions for absolute differential IK configured with a nonzero action offset.
* Fixed RLinf playback ignoring ``--checkpoint`` and training resume selecting a directory below
  ``global_step_<N>``. Checkpoint files, directories containing one ``full_weights.pt``, and the existing
  ``latest``/``best`` selectors remained supported.
* Resolved RLinf model and checkpoint paths before launching Ray workers and merged actor-model settings
  into rollout settings while preserving explicit rollout overrides.


2.0.0 (2026-10-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* The run summary of the reinforcement learning workflows is printed after the launch and reports the resolved
  backends, visualizers, and device, so ``--viz none`` shows no visualizer and distributed runs show each
  rank's device. Automatic backend selectors are no longer shown next to the backend they resolved to.
* **Breaking:** Call :func:`~isaaclab_rl.entrypoints.common.apply_video_recording` inside
  :func:`~isaaclab.app.launch_simulation`: without declared recorders it records from the first capture-capable
  visualizer the launch resolved into ``env_cfg.sim.visualizer_cfgs`` and raises when there is none. Only
  :func:`~isaaclab_rl.entrypoints.common.pre_launch_video_config`, called before the launch, adds a headless Kit
  visualizer for ``--video``. The zero and random agents now configure recording after the launch.
* Computed the Stable-Baselines3 wrapper's done flags from the host copies of the termination and
  truncation flags, saving one device-to-host transfer per step.

Removed
^^^^^^^

* **Breaking:** Removed the ``apply_device`` argument of :func:`~isaaclab_rl.entrypoints.common.apply_env_overrides`,
  which no longer writes ``--device``; :func:`~isaaclab.app.launch_simulation` writes it to
  ``env_cfg.sim.device``. Call :func:`~isaaclab_rl.entrypoints.common.show_run_summary` inside
  :func:`~isaaclab.app.launch_simulation`.
* **Breaking:** Removed :func:`~isaaclab_rl.entrypoints.common.validate_distributed_device`: with ``--distributed``,
  :func:`~isaaclab.app.launch_simulation` always assigns each rank a ``cuda:N`` device, so the check could not fail.

Fixed
^^^^^

* Fixed multi-GPU training saving ``params/env.yaml`` and ``params/agent.yaml`` with the seed of
  whichever rank wrote last, and leaving extra settings-only folders when ranks started in different
  seconds. All ranks of a ``train_multigpu`` launch now shared one run folder: rank 0 wrote its settings,
  videos, and sensor captures where a single-GPU run does, and every other rank wrote its own ``params/``,
  videos, and sensor captures to ``rank_<rank>/``. For multi-node jobs on shared storage, pass the same
  ``--run_timestamp`` to ``train_multigpu`` on every node.
* Fixed skrl multi-GPU training saving the final checkpoint from every rank to the same file.
* Fixed multi-GPU training ending with a ``destroy_process_group() was not called`` warning after a
  successful run.
* Fixed resumed RSL-RL multi-GPU training loading the checkpoint onto the GPU that saved it in every
  process instead of the process's own GPU, which could make the first update fail with
  ``normal expects all elements of std >= 0.0``.


1.3.1 (2026-09-29)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed train/play entrypoints leaving environments open after setup failures or interrupts.
  Cleanup closed the final environment wrapper and ignored further Ctrl+C presses during teardown.
  Random/zero agents used the same cleanup and propagated interrupts instead of reporting success.


1.3.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``use_mixed_precision`` to :class:`~isaaclab_rl.rsl_rl.RslRlPpoAlgorithmCfg` and
  ``torch_compile_mode`` to :class:`~isaaclab_rl.rsl_rl.RslRlOnPolicyRunnerCfg` to configure RSL-RL's
  bfloat16 policy update and ``torch.compile`` of the actor and critic. Both options remained disabled by default.
  Set ``torch_compile_mode="default"`` (CLI: ``agent.torch_compile_mode=default``) to enable compilation.
  Compilation added startup overhead and could change floating-point results and sampled training trajectories.

Changed
^^^^^^^

* Used the shared indexed fill operation to reset recurrent policy state during RL-Games playback.
* Enabled ``torch.backends.cudnn.benchmark`` in the RSL-RL training entrypoint, matching the existing
  non-deterministic environment seeding behavior.


1.2.1 (2026-09-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the redundant RL-Games action clone before out-of-place clipping.


1.2.0 (2026-09-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--video``, ``--video_length``, and ``--video_interval`` CLI arguments to the zero and
  random checkpoint-free agents (:mod:`isaaclab_rl.entrypoints.simple_agents`), reusing the video
  recording infrastructure shared with the train and play entrypoints.
* Added :attr:`~isaaclab_rl.entrypoints.SimpleAgentRequest.video` to request video recording from the
  typed zero and random agent APIs.

Fixed
^^^^^

* Fixed ``--video`` playback stopping before every video recorder had finished its first clip. Playback
  now runs until the recorder whose first clip ends last is done, including its ``step_offset`` when
  ``--video_length`` is passed.


1.1.1 (2026-09-22)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the zero and random agents to exit cleanly on ``Ctrl+C`` and close the environment without printing a
  ``KeyboardInterrupt`` traceback.


1.1.0 (2026-09-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_rl.torchrl.IsaacLabTorchRLWrapper` to wrap Isaac Lab environments for the
  `TorchRL <https://github.com/pytorch/rl>`_ library. The wrapper implements :class:`~torchrl.envs.EnvBase`
  directly, preserving per-group observation structure (e.g. ``"policy"``/``"critic"``) as a
  :class:`~torchrl.data.Composite` spec and exposing ``done``/``terminated``/``truncated`` as separate spec
  keys. Reset requests that TorchRL issues after a step with done environments are served from the current
  observations, since Isaac Lab already reset those environments inside ``step()``, and the terminal
  observation (``extras["final_obs"]``, when ``cfg.compute_final_obs`` is enabled) is reported for done
  transitions so that time-limit bootstrapping is correct.
* Added :func:`~isaaclab_rl.torchrl.train_ppo` with :class:`~isaaclab_rl.torchrl.TorchRlPpoCfg`, a PPO example
  built from TorchRL's collector, GAE, and clipped PPO loss, and the ``torchrl`` backend of the unified ``train``
  and ``play`` entrypoints (``--rl_library torchrl``). Training supports named runs, optional clipped value loss
  and adaptive KL learning rates, and records policy and throughput diagnostics in TensorBoard.
* Added automatic Weights & Biases checkpoint resolution to the RSL-RL ``train`` and ``play``
  entrypoints. Passing a wandb run URL (``https://wandb.ai/<entity>/<project>/runs/<run_id>``,
  optionally with a ``?checkpoint=<iteration>`` query) or a ``wandb:<entity>/<project>/<run_id>``
  shorthand as ``--checkpoint`` downloads and loads that run's checkpoint with no extra arguments.
* Starting a new ``--logger wandb`` training run with RSL-RL now prints the
  ``wandb:<entity>/<project>/<run_id>`` shorthand for the run being created, so it can be copied
  straight into a later ``--checkpoint``.

Changed
^^^^^^^

* Restructured the ``isaaclab_rl.entrypoints`` backends so that every train, play, and export module exposes the
  same ``run(argv)`` function with module-level imports; the play backends are no longer module-level scripts
  executed through ``runpy``. Shared playback pieces moved to ``isaaclab_rl.entrypoints.common``
  (``add_common_play_args``, ``run_playback``, ``resolve_published_checkpoint``, ``resolve_seed``,
  ``normalize_task_name``) and the LEAPP exporters share ``run_export``, ``prepare_export_env``, and
  ``leapp_capture`` from ``export_common``. Downstream code that imported the play modules as scripts should
  call their ``run(argv)`` function instead.
* Added :func:`~isaaclab_rl.rsl_rl.check_rsl_rl_version` and :func:`~isaaclab_rl.rsl_rl.create_rsl_rl_runner`,
  :func:`~isaaclab_rl.skrl.check_skrl_version` and :func:`~isaaclab_rl.skrl.import_skrl_runner`, and
  :meth:`~isaaclab_rl.rl_games.RlGamesVecEnvWrapper.from_agent_cfg` with
  :func:`~isaaclab_rl.rl_games.register_rl_games_env`, which the entrypoints now share. The RSL-RL play and
  export backends require ``rsl-rl-lib`` 5.0.1 or newer like training already did; the legacy
  ``export_policy_as_jit``/``export_policy_as_onnx`` path for older releases was dropped from playback.
* The framework wrappers validate their environment through :func:`isaaclab_rl.utils.env_types.check_env_type`
  instead of repeating the type check.
* ``apply_env_overrides`` now also applies ``--disable_fabric`` and ``--export_io_descriptors``, so the
  ``--disable_fabric`` flag of the play entrypoints is functional and IO descriptors are only enabled when the
  flag is passed. The zero and random agents honor ``--deterministic``.
* Population-Based Training restarts re-execute :data:`sys.executable` instead of the legacy
  ``_isaac_sim/python.sh`` launcher.

Removed
^^^^^^^

* Removed the unused ``dispatch_library_entrypoint``, ``import_local_module``, ``configure_io_descriptors``, and
  ``wrap_training_capture`` helpers from ``isaaclab_rl.entrypoints.common``. Use the unified
  ``isaaclab_rl.entrypoints.run_train_cli``/``run_play_cli`` dispatchers, ``apply_env_overrides``, and
  ``wrap_sensor_capture`` instead. ``pre_launch_video_config`` takes ``(env_cfg, args_cli)``; its unused
  ``log_dir`` parameter was dropped.


1.0.0 (2026-09-20)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed ``Sb3VecEnvWrapper`` to expose normalized ``[-1, 1]`` bounds instead of the artificial
  ``[-100, 100]`` fallback for unbounded continuous action spaces. Pass ``action_bounds=(-100, 100)``
  to preserve the previous action space when loading an existing Stable-Baselines3 checkpoint.

Deprecated
^^^^^^^^^^

* Deprecated the ``--export_io_descriptors`` training option. It remains
  available for compatibility and will be removed in Isaac Lab 3.2. Use the
  LEAPP export workflow for supported RSL-RL/PyTorch deployments.


0.17.5 (2026-09-16)
~~~~~~~~~~~~~~~~~~~

Deprecated
^^^^^^^^^^

* Deprecated legacy RSL-RL configurations. They will no longer be supported in Isaac Lab 3.1; migrate to the current
  RSL-RL configuration schema.


0.17.4 (2026-09-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Moved the LEAPP policy exporters into the installed ``isaaclab_rl`` package.

Fixed
^^^^^

* Fixed RL environment wrapper validation errors reporting the outer Gymnasium wrapper type instead
  of the rejected unwrapped environment type.
* Rejected incompatible agent configurations in RL-Games playback before launching simulation,
  with guidance to select a matching RL library instead of failing with an opaque ``TypeError``.
  Camera feature presets use ``--rl_library rsl_rl --agent rsl_rl_cfg_entry_point`` with
  ``presets=resnet18`` or ``presets=theia_tiny``.
* Restored launch-safe lazy imports for RSL-RL LEAPP exports, preventing Isaac Sim 6.1 PhysX exports from exiting
  without producing ONNX artifacts.


0.17.3 (2026-09-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed SKRL train, play, and LEAPP export to default to the canonical task config and derive the algorithm from
  ``agent.class``. ``--algorithm`` now explicitly selects an algorithm recipe and is rejected when ``--agent`` resolves
  to a different class. Older runs named after a config suffix such as ``box_discrete`` require an explicit checkpoint
  path.


0.17.2 (2026-09-09)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added policy frequency metadata to LEAPP export artifacts for all supported RL libraries.


0.17.1 (2026-09-08)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed published checkpoint lookup ignoring non-default domain presets, which could fetch an
  incompatible policy or miss an available preset-specific checkpoint. Preset-specific checkpoints
  can now also be trained, collected, reviewed, and published through the checkpoint management tool.
* Fixed the zero and random agents overriding task-defined simulation devices when ``--device`` was omitted.


0.17.0 (2026-09-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added mode-specific terminal messages when policy playback, the zero-action agent, or the random-action agent
  finished initialization.

Changed
^^^^^^^

* Changed :func:`~isaaclab_rl.utils.pretrained_checkpoint.get_published_pretrained_checkpoint` to raise
  ``RuntimeError`` when a published checkpoint cannot be downloaded, for instance when the
  ``.pretrained_checkpoints`` cache directory is not writable, instead of returning ``None``. The
  originating error is chained as the cause. ``None`` is now returned only when the asset server does not
  report the checkpoint, which covers both an unpublished checkpoint and a server that could not be
  reached; callers that relied on ``None`` to mask local download failures must catch ``RuntimeError``.

Fixed
^^^^^

* Fixed RSL-RL play video filenames missing the numeric checkpoint stem used for playback.
* Fixed RLinf training launched with ``uv run`` failing when Ray attempted to upload working directories larger than 512 MiB.
* Fixed :func:`~isaaclab_rl.utils.pretrained_checkpoint.get_published_pretrained_checkpoint` reporting
  every download failure as ``A pre-trained checkpoint is currently unavailable for this task.``. A
  checkpoint the asset server does not provide is still reported that way, but the message now names the
  location that was tried, the task and backends it was derived from, and what to do instead.
* Fixed ``--deterministic`` not making camera observations reproducible. The flag configured the
  physics solver but left :attr:`warp.config.deterministic` at ``NOT_GUARANTEED``, and Newton's
  sensor and geometry kernels -- unlike its solvers -- take no per-module determinism option and
  fall back to that global. The scene BVH is built over an atomically compacted shape list, so its
  primitive order varied between processes and a tiled camera rendered a few pixels differently
  from identical simulation state, which was enough to make image-observation training diverge.


0.16.4 (2026-09-04)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the zero and random agents to use the Newton GL visualizer by default. Pass ``--viz kit`` to keep using
  the Kit visualizer.

Fixed
^^^^^

* Fixed single-GPU reinforcement learning entrypoints eagerly importing the multi-GPU Torch Elastic launcher.
* Fixed pretrained checkpoint resolution for coupled tasks such as ``Isaac-Lift-Cable-Franka``,
  ``Isaac-Lift-Cloth-Franka``, and ``Isaac-Lift-Soft-Franka``, which raised
  ``Unsupported Newton solver for pretrained checkpoints: CouplerProxyCfg``. A Newton coupled
  solver is now named by its entry solvers in order followed by its coupling scheme, so a proxy
  coupler over MJWarp and VBD entries resolves to the ``newtonmjwarpvbdproxy`` physics token.
  Checkpoint names for uncoupled solvers are unchanged.
* Fixed ``play.py`` (all RL library backends) stopping the rollout after
  ``video_recorders[0].video_length`` steps instead of ``video_length + step_offset`` steps
  when ``--video`` is passed without an explicit ``--video_length``, which silently truncated
  clips recorded with a nonzero :attr:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg.step_offset`.


0.16.3 (2026-09-03)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``--deterministic`` to set :attr:`~isaaclab.physics.PhysicsCfg.deterministic` on the
  resolved physics config. The entrypoint no longer selects backend-specific determinism settings or
  validates solvers; each physics manager translates the request and rejects what it cannot support.
  Deterministic physics costs runtime and memory; drop the flag to opt out.

Fixed
^^^^^

* Fixed RSL-RL training resolving agent metadata before external task registration callbacks run.
* Fixed ``--deterministic`` not making training runs reproducible. The flag configured PyTorch and
  the Isaac RTX renderer but never reached the physics solver, so runs on Newton backends stayed
  free-running and their reward curves diverged.


0.16.2 (2026-09-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the zero agent to infer finite hold commands for absolute task-space controllers, support composite and
  multi-agent action spaces, and reject invalid task configurations before launching the simulator.


0.16.1 (2026-08-25)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed run summaries to report the concrete physics and renderer backends directly, without
  reparsing preset selectors after task composition.


0.16.0 (2026-08-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added backend-aware pretrained checkpoint discovery using
  ``<task_name>_<physics_backend>_<render_backend>_<rl_library>`` filenames,
  with ``newtonmjwarp`` identifying the Newton MJWarp physics backend.
* Added preferred core-task checkpoint training and local collection by RL
  library.

Changed
^^^^^^^

* Changed new pretrained checkpoint uploads to use one flat directory per RL
  library. Legacy callers that do not provide backend names continue to use the
  previous ``<library>/<task>/checkpoint`` layout.

Fixed
^^^^^

* Fixed legacy checkpoint log discovery to preserve task-specific experiment
  directories.
* Fixed LEAPP export scripts to select pretrained checkpoints for the resolved
  physics and rendering backends.
* Fixed checkpoint documentation and CLI help to describe the ``pretrained``
  selector, automatic local discovery, and published-asset availability.


0.15.0 (2026-08-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Enabled ``--video`` recording with ``--viz newton_rtx``.

Changed
^^^^^^^

* **Breaking:** Unified checkpoint loading on ``--checkpoint``. Removed RSL-RL ``--load_run`` and ``--resume``, and RLinf ``--rl_model_path``, ``--resume_dir``, and ``--max_epochs``.
* **Breaking:** Changed the ``train`` and ``play`` CLI commands to use a task's
  registered default RL library when ``--rl_library`` is omitted. Pass
  ``--rl_library`` explicitly to select a different library.


0.14.1 (2026-08-12)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the train and play startup summary reporting ``physics=physx`` and ``renderer=rtx`` by the
  name the command line asked for. Both name a backend family that is resolved at launch, so the
  summary now names the backend the run will actually use next to the family it was asked for --
  ``rtx (ovrtx)`` for a kitless ``physics=ovphysx renderer=rtx`` run and ``rtx (isaacsim_rtx)``
  when the run needs Kit.
* Fixed the summary of a ``--video`` training run reporting no visualizer, which happened because
  the recording visualizer was injected after the summary was printed.


0.14.0 (2026-08-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a startup loading screen to the ``train`` and ``play`` entrypoints. Each run now prints a
  summary of its task, workflow, RL library, physics, renderer, presets, visualizer, device, and
  environment count, followed by a progress bar that hands the console back before training starts.
  The presets row lists any other presets the run selected, such as ``presets=cube``, and reads
  ``none`` when it selected none.
* Added :func:`~isaaclab_rl.entrypoints.run_train_multigpu_cli`, which moves the multi-GPU launcher
  into the package alongside the train and play entry points.
  ``scripts/reinforcement_learning/train_multigpu.py`` is now a shim over it.

Changed
^^^^^^^

* Updated all play entrypoints (``play_rsl_rl``, ``play_sb3``, ``play_skrl``,
  ``play_rl_games``) to use :func:`~isaaclab_rl.entrypoints.common.create_isaaclab_env`
  instead of bare ``gym.make``, restoring warp frontend support and MARL-to-single-agent
  conversion at play time (parity with the train entrypoints).

* Replaced the ``gym.wrappers.RecordVideo`` wrapper approach with
  :func:`~isaaclab_rl.entrypoints.common.apply_video_recording`, which injects a
  :class:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg` into the env config
  before creation so recording is driven inside ``env.step()`` rather than via a wrapper.

Fixed
^^^^^

* Fixed the multi-GPU launcher leaving worker processes behind on Ctrl-C. It ran torchrun in its own
  process group, so the terminal signalled torchrun and every worker at the same moment the launcher
  forwarded a signal of its own, and the extra signal interrupted torchelastic's shutdown before it
  had reaped the workers. The launcher now starts the worker tree in a new session, forwards one
  signal to it, and escalates to ``SIGTERM`` and then ``SIGKILL`` so a worker wedged in a native call
  cannot outlive the run.


0.13.0 (2026-08-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_rl.rsl_rl.RslRlBaseRunnerCfg.init_at_random_ep_len`
  for configuring initial episode-length randomization.

Changed
^^^^^^^

* Updated all play entrypoints (``play_rsl_rl``, ``play_sb3``, ``play_skrl``,
  ``play_rl_games``) to use :func:`~isaaclab_rl.entrypoints.common.create_isaaclab_env`
  instead of bare ``gym.make``, restoring warp frontend support and MARL-to-single-agent
  conversion at play time (parity with the train entrypoints).

* Replaced the ``gym.wrappers.RecordVideo`` wrapper approach with
  :func:`~isaaclab_rl.entrypoints.common.apply_video_recording`, which injects a
  :class:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg` into the env config
  before creation so recording is driven inside ``env.step()`` rather than via a wrapper.


0.12.0 (2026-08-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added LEAPP policy export support for RL-Games, skrl, and
  Stable-Baselines3.
* Added the ``leapp`` optional dependency group for uv-based export and
  deployment workflows.


0.11.0 (2026-07-31)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the checkpoint-free playback workflows :func:`~isaaclab_rl.zero_agent` and
  :func:`~isaaclab_rl.random_agent`, their :class:`~isaaclab_rl.SimpleAgentRequest`
  parameters, and the :func:`~isaaclab_rl.run_zero_agent_cli` and
  :func:`~isaaclab_rl.run_random_agent_cli` command-line dispatchers.
* Added a ``--max_steps`` argument to the zero and random agents, bounding the number of
  environment steps to run. The agents run unbounded when it is omitted.

Changed
^^^^^^^

* Changed ``scripts/environments/zero_agent.py`` and ``scripts/environments/random_agent.py``
  to thin delegates of the reusable entrypoints in :mod:`isaaclab_rl.entrypoints`. Their
  command-line interface is unchanged.


0.10.1 (2026-07-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed reusable reinforcement learning entrypoints to restore caller Torch and
  SKRL backend settings after in-process training and playback.


0.10.0 (2026-07-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :meth:`~isaaclab_rl.rsl_rl.RslRlVecEnvWrapper.get_observations` to read the
  environment-owned observation buffer instead of private environment methods. The
  returned observations now match the latest reset/step returns, including observation
  noise.


0.9.0 (2026-07-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--frontend {torch,warp}`` to the shared reinforcement-learning
  training and play CLIs (all supported RL libraries) for selecting the
  environment runtime; default ``torch`` is unchanged. The ``rlinf``
  integration constructs environments inside the external framework and is
  not frontend-routable.


0.8.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added reusable unified training and playback entrypoints under :mod:`isaaclab_rl`, including the
  :class:`~isaaclab_rl.TrainingRequest` and :class:`~isaaclab_rl.PlaybackRequest` programmatic APIs
  and the :func:`~isaaclab_rl.train`, :func:`~isaaclab_rl.play`, :func:`~isaaclab_rl.run_train_cli`,
  and :func:`~isaaclab_rl.run_play_cli` functions.
* Added a ``--train_env_cfg`` flag to the play entrypoints that plays the training environment
  configuration as-is, skipping the play-mode overrides defined by the environment configuration's
  ``play_mode`` method.
* Added :func:`~isaaclab_rl.entrypoints.common.resolve_play_task_name` that redirects a retired
  ``-Play`` task id to its training task id with a deprecation warning.
* Added agent-aware task help to the unified RL-Games, RSL-RL, skrl, and
  Stable-Baselines3 training and playback commands.

Changed
^^^^^^^

* Changed RL Games population-based training launches to stop forwarding the deprecated
  ``--headless`` and ``--enable_cameras`` arguments. Configure visualization through the
  selected visualizer instead.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.
* Removed the deprecated per-library scripts under ``scripts/reinforcement_learning/<library>/``
  (``train.py``, ``play.py``, and ``cli_args.py``). Use the unified
  ``scripts/reinforcement_learning/train.py`` and ``play.py`` executables with
  ``--rl_library <library>``, or the programmatic :func:`~isaaclab_rl.train` and
  :func:`~isaaclab_rl.play` APIs instead.
* Removed the ``--use_last_checkpoint`` flag from the RL-Games ``play`` entrypoint.
  Use ``--checkpoint latest`` to select the newest checkpoint instead.

Fixed
^^^^^

* Fixed the ``--deterministic`` flag not configuring PyTorch deterministic operations in the RL-Games,
  RSL-RL, Stable-Baselines3, and skrl backends of the unified ``train`` and ``play`` entrypoints.


0.7.0 (2026-07-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bumped the ``rsl-rl-lib`` dependency to ``5.4.1``, which natively supports image-only policies
  (observation sets with no 1D groups).
* Changed :attr:`~isaaclab_rl.rsl_rl.RslRlCNNModelCfg.class_name` to default to rsl-rl's
  ``CNNModel`` now that it supports image-only observations out of the box.

Removed
^^^^^^^

* Removed the Isaac Lab ``CNNModel`` override of rsl-rl's ``CNNModel`` that previously added
  image-only observation support. Use rsl-rl's ``CNNModel`` (the new default of
  :attr:`~isaaclab_rl.rsl_rl.RslRlCNNModelCfg.class_name`) instead.


0.6.2 (2026-06-28)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Updated ``Sb3VecEnvWrapper`` to use Isaac Lab Same-Step ``extras["final_obs"]``
  as SB3 ``terminal_observation`` when it is available.


0.6.1 (2026-06-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab_rl.skrl.SkrlVecEnvWrapper` failing to import the JAX wrapper on recent JAX
  versions by preloading the ``jax.experimental.multihost_utils`` submodule that skrl's distributed
  models reference without importing.
* Fixed LEAPP export of RSL-RL recurrent policies to preserve actor hidden
  state across supported RSL-RL policy APIs.


0.6.0 (2026-06-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_rl.rsl_rl.models.CNNModel`, a drop-in extension of rsl-rl's ``CNNModel`` that
  also supports image-only policies (observation sets with no 1D groups). rsl-rl's model raises
  ``ValueError: torch.cat(): expected a non-empty list of Tensors`` in that case.

Changed
^^^^^^^

* Changed :attr:`~isaaclab_rl.rsl_rl.RslRlCNNModelCfg.class_name` to default to
  :class:`~isaaclab_rl.rsl_rl.models.CNNModel` so CNN policies support image-only observations out of
  the box. The new model is identical to rsl-rl's ``CNNModel`` when 1D observation groups are present;
  set ``class_name="CNNModel"`` to restore the previous behavior.


0.5.3 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Normalized extra names to their PEP 685 canonical hyphenated forms. The
  underscore aliases ``rsl_rl`` and ``rl_games`` are removed; use
  ``rsl-rl`` and ``rl-games`` instead (e.g.
  ``pip install isaaclab-rl[rsl-rl]``).
* Changed the ``skrl`` optional dependency floor to ``2.1.0`` for
  compatibility with ``warp-lang`` 1.13.


0.5.2 (2026-05-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added RSL-RL LEAPP export scripts and integration tests for exporting trained
  policies with semantic input, output, and state annotations.


0.5.1 (2026-04-21)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Locked h5py dependency to last stable version 3.15.1 to prevent package import errors on Windows with version 3.16.0.
* Updated skrl wrapper to support the new version of skrl 2.0.


0.5.0 (2026-3-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^
* Added function to handle deprecated RSL-RL configurations and automatically convert them to the new format compatible
  with RSL-RL 4.0 and 5.0.
* Added new configuration classes "MLPModelCfg", "RNNModelCfg", and "CNNModelCfg", and "DistributionCfg" for the new
  versions of RSL-RL.
* Added "check_for_nan" and "share_cnn_encoders" parameters to the configuration classes for RSL-RL 5.0.
* Added recurrent configurations for the "Isaac-Velocity-Flat-Anymal-D-v0" task for RSL-RL. to run RSL-RL CI.

Changed
^^^^^^^
* Adapted RSL-RL's train.py and play.py scripts to work with both old and the new versions of RSL-RL.

Deprecated
^^^^^^^^^^
* Deprecated old configuration classes "RslRlDistillationStudentTeacherCfg",
  "RslRlDistillationStudentTeacherRecurrentCfg", "RslRlPpoActorCriticCfg", and "RslRlPpoActorCriticRecurrentCfg" in
  favor of the new "MLPModelCfg", "RNNModelCfg", and "CNNModelCfg" configuration classes for RSL-RL 4.0.
* Deprecated old parameters "stochastic", "init_noise_std", "noise_std_type", amd "state_dependent_std" in favor of the
  new "DistributionCfg" configuration class for RSL-RL 5.0.


0.4.7 (2025-12-29)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added :mod:`isaaclab_rl.utils.pretrained_checkpoint` sub-module to handle various pre-trained checkpoint tasks.
  This module was previously located in the :mod:`isaaclab.utils` module.


0.4.6 (2025-11-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added support for decoupling RL device from simulation device in for RL games wrapper.
  This allows users to run simulation on one device (e.g., CPU) while running RL training/inference on another device.


0.4.5 (2025-12-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added state_dependent_std rsl_rl param to RSL-RL wrapper.


0.4.4 (2025-10-15)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added onnxscript package to isaaclab_rl setup.py to fix onnxscript package missing issue in aarch64 platform.


0.4.3 (2025-10-15)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Isaac-Ant-v0's sb3_ppo_cfg default value, so it trains under reasonable amount of time.


0.4.2 (2025-10-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Updated opset version from 11 to 18 in RSL-RL OnnxPolicyExporter to avoid onnex downcast issue seen in aarch64.


0.4.1 (2025-09-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Made PBT a bit nicer by
* 1. added resume logic to allow wandb to continue on the same run_id
* 2. corrected broadcasting order in distributed setup
* 3. made score query general by using dotted keys to access dictionary of arbitrary depth


0.4.0 (2025-09-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Introduced PBT to rl-games.


0.3.0 (2025-09-03)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Enhanced rl-games wrapper to allow dict observation.


0.2.4 (2025-08-07)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Disallowed string values in ``sb3_ppo_cfg.yaml`` from being passed to ``eval()`` in
  :meth:`~isaaclab_rl.sb3.process_sb3_cfg`. This change prevents accidental or malicious
  code execution when loading configuration files, improving overall security and reliability.


0.2.3 (2025-06-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Support SB3 VecEnv wrapper to configure with composite observation spaces properly so that the cnn creation pipelines
  natively supported by sb3 can be automatically triggered


0.2.2 (2025-06-30)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Call :meth:`eval` during :meth:`forward`` RSL-RL OnnxPolicyExporter


0.2.1 (2025-06-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Relaxed upper range pin for protobuf python dependency for more permissive installation.


0.2.0 (2025-04-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Switched to a 3.11 compatible branch for rl-games as Isaac Sim 5.0 is now using Python 3.11.


0.1.5 (2025-04-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Optimized Stable-Baselines3 wrapper ``Sb3VecEnvWrapper`` (now 4x faster) by using Numpy buffers and only logging episode and truncation information by default.
* Upgraded minimum SB3 version to 2.6.0 and added optional dependencies for progress bar


0.1.4 (2025-04-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configurations for distillation implementation in RSL-RL.
* Added configuration for recurrent actor-critic in RSL-RL.


0.1.3 (2025-03-31)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the location of :meth:`isaaclab_rl.rsl_rl.RslRlOnPolicyRunnerCfg._modify_action_space`
  to be called only after retrieving the dimensions of the environment, preventing errors
  related to accessing uninitialized attributes.


0.1.2 (2025-03-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added symmetry and curiosity-based exploration configurations for RSL-RL wrapper.


0.1.1 (2025-03-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a parameter to clip the actions in the action space inside the RSL-RL wrapper.
  This parameter is set to None by default, which is the same as not clipping the actions.
* Added attribute :attr:`isaaclab_rl.rsl_rl.RslRlOnPolicyRunnerCfg.clip_actions` to set
  the clipping range for the actions in the RSL-RL on-policy runner.


0.1.0 (2024-12-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

Initial version of the extension.
This extension is split off from ``isaaclab_tasks`` to include the wrapper scripts for the supported RL libraries.

Supported RL libraries are:

* RL Games
* RSL RL
* SKRL
* Stable Baselines3
