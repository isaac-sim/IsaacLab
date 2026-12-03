.. Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
.. All rights reserved.
..
.. SPDX-License-Identifier: BSD-3-Clause

.. _environment-browser:

Environments
============

Build a command and browse the core and contributed tasks available in Isaac Lab.

Command Builder
---------------

Select ``newton_steel`` under ``physics=`` for tasks that offer the Steel solver.

.. raw:: html

   <div class="environment-browser" data-environment-browser>
     <section class="environment-command-panel" aria-label="Isaac Lab command builder">
       <div class="environment-command-row environment-command-row-primary">
         <span class="environment-command-prefix" aria-hidden="true">uv run isaaclab</span>
         <div class="environment-mode-switch" role="group" aria-label="Command mode">
           <button type="button" class="is-active" data-command-mode="train" aria-pressed="true">Train</button>
           <button type="button" data-command-mode="play" aria-pressed="false">Play</button>
         </div>
         <label class="environment-inline-field">
           <span>--rl_library</span>
           <select data-environment-field="rl" aria-label="RL library"></select>
         </label>
         <label class="environment-inline-field environment-task-field">
           <span>--task</span>
           <select data-environment-field="task" aria-label="Task"></select>
         </label>
       </div>
       <div class="environment-command-row environment-command-row-options">
         <label class="environment-selector environment-selector-physics">
           <span>physics=</span>
           <select data-environment-field="physics" aria-label="Physics preset"></select>
         </label>
         <label class="environment-selector environment-selector-renderer">
           <span>renderer=</span>
           <select data-environment-field="renderer" aria-label="Renderer preset"></select>
         </label>
         <label class="environment-selector environment-selector-preset">
           <span>presets=</span>
           <select data-environment-field="presets" aria-label="Domain preset"></select>
         </label>
         <label class="environment-checkpoint-toggle">
           <input type="checkbox" data-environment-field="checkpoint">
           <span>Use Pre-trained Checkpoint</span>
         </label>
       </div>
       <p class="environment-non-rl-note" data-non-rl-note role="status" hidden>
         <i class="fa-solid fa-circle-info" aria-hidden="true"></i>
         This environment does not support RL training or playback. The command runs it with the
         zero-action agent instead.
       </p>
       <p class="environment-non-rl-note environment-optix-note" data-optix-note role="status" hidden>
         <i class="fa-solid fa-triangle-exclamation" aria-hidden="true"></i>
         <code>newton_optix</code> requires an NVIDIA RTX GPU (RT cores) and a recent driver.
       </p>
       <p class="environment-backend-warning" data-backend-warning role="status" hidden>
         This combination of physics, renderer, and preset can't launch. Choose a different option.
       </p>
       <p class="environment-non-rl-note" data-training-checkpoint-note role="status" hidden>
         Distillation requires a trained teacher checkpoint. Replace
         <code>/path/to/teacher/model.pt</code> in the command with your teacher checkpoint path before running.
         See <a href="#distillation-training">Distillation training</a> below.
       </p>
       <div class="environment-command-output">
         <code data-command-output></code>
         <div class="environment-command-actions">
           <span class="environment-copy-status" data-copy-status aria-live="polite"></span>
           <button type="button" class="environment-copy-button" data-copy-command
                   aria-label="Copy command" title="Copy command">
             <i class="fa-regular fa-copy" aria-hidden="true"></i>
           </button>
         </div>
       </div>
     </section>
   </div>

Distillation training
---------------------

``Isaac-Velocity-Rough-G1-Depth-Student`` requires a checkpoint from the matching
``Isaac-Velocity-Rough-G1-29DoF`` teacher. Train the teacher first:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Rough-G1-29DoF physics=newton_steel

Then pass its checkpoint to student training. Replace ``<run>`` and ``<iteration>``
with the teacher's run directory and saved iteration:

.. code-block:: bash

   uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Rough-G1-Depth-Student physics=newton_steel renderer=isaacsim_rtx --checkpoint logs/rsl_rl/g1_rough_teacher/<run>/model_<iteration>.pt --num_envs 512

The teacher checkpoint is required regardless of the physics or renderer selection.
The Play command uses a trained student checkpoint instead.

Task Preview
------------

.. raw:: html

   <div class="environment-browser" data-environment-preview>
     <section class="environment-preview-panel" aria-live="polite">
       <div class="environment-preview-stage">
         <video data-preview-video muted autoplay loop playsinline preload="metadata" hidden></video>
         <img data-preview-image
              src="../../_static/environment-previews/cartpole.jpg"
              alt="Isaac-Cartpole preview">
         <div class="environment-preview-caption">
           <span class="environment-preview-label">Selected task</span>
           <strong data-preview-task>Isaac-Cartpole</strong>
         </div>
       </div>
       <dl class="environment-preview-details">
         <div><dt>Mode</dt><dd data-preview-mode>Train</dd></div>
         <div><dt>RL Library</dt><dd data-preview-rl>rsl_rl</dd></div>
         <div><dt>Physics</dt><dd data-preview-physics>newton_mjwarp</dd></div>
         <div><dt>Renderer</dt><dd data-preview-renderer>Default</dd></div>
         <div><dt>Preset</dt><dd data-preview-presets>Default</dd></div>
         <div><dt>VRAM</dt><dd data-preview-vram>Not available</dd></div>
       </dl>
     </section>
   </div>

Try Manipulation in Your Browser
--------------------------------

UR10 reach and Franka lift use pretrained policies. Cube stacking
uses a scripted controller. Each scene also offers Manual end-effector control.

.. isaaclab-demos:: ur10_reach, franka_lift, franka_stack
   :title: Explore manipulation
   :physics: rigid

Benchmarks
----------

.. isaaclab-benchmark-data::

.. raw:: html

   <div class="environment-browser" data-environment-benchmarks
        data-benchmark-release-dates="2026-09-09:EA 3.0,2026-10-12:GA 3.0"
        data-benchmark-develop-dates="2026-08-23,2026-08-30,2026-09-06,2026-09-13,2026-09-20,2026-09-27,2026-10-04,2026-10-11">
     <section class="environment-benchmark-panel">
       <div class="environment-benchmark-toolbar">
         <div class="environment-benchmark-switch" role="group" aria-label="Benchmark channel">
           <button type="button" data-benchmark-channel="release" aria-pressed="false">Release</button>
           <button type="button" class="is-active" data-benchmark-channel="develop" aria-pressed="true">Develop</button>
         </div>
         <div class="environment-benchmark-switch" role="group" aria-label="Benchmark workload">
           <button type="button" class="is-active" data-benchmark-workload="collection" aria-pressed="true">Collection</button>
           <button type="button" data-benchmark-workload="training" aria-pressed="false">Training</button>
         </div>
       </div>
       <div class="environment-benchmark-results">
         <div class="environment-benchmark-chart" data-benchmark-chart></div>
         <div class="environment-benchmark-table" data-benchmark-table tabindex="0"
              role="region" aria-label="Benchmark FPS measurements, scroll for more configurations" hidden></div>
       </div>
       <div class="environment-benchmark-stub" data-benchmark-empty hidden>
         <i class="fa-solid fa-chart-line" aria-hidden="true"></i>
         <div>
           <strong>Benchmark data is not available yet</strong>
         </div>
       </div>
       <div class="environment-benchmark-error" data-benchmark-error hidden>Benchmark data could not be loaded.</div>
     </section>
   </div>

Available Tasks
---------------

.. raw:: html

   <div class="environment-browser" data-environment-tasks>
     <div class="environment-task-toolbar">
       <label class="environment-task-search">
         <i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i>
         <span class="visually-hidden">Search tasks and capabilities</span>
         <input type="search" data-task-search placeholder="Search tasks or capabilities" autocomplete="off">
       </label>
       <label class="environment-task-filter">
         <span class="visually-hidden">Task category</span>
         <select data-task-category aria-label="Task category">
           <option value="all">All categories</option>
           <option value="classic">Classic control</option>
           <option value="manipulation">Manipulation</option>
           <option value="locomotion">Locomotion</option>
         </select>
       </label>
       <div class="environment-scope-switch" role="group" aria-label="Task collection">
         <button type="button" class="is-active" data-task-scope="core" aria-pressed="true">Core</button>
         <button type="button" data-task-scope="contrib" aria-pressed="false">Contrib</button>
         <button type="button" data-task-scope="warp" aria-pressed="false">Warp</button>
       </div>
       <span class="environment-task-count" data-task-count></span>
     </div>
     <div class="environment-task-list" data-task-list></div>
     <p class="environment-empty-state" data-task-empty hidden>No tasks match this search.</p>
   </div>
