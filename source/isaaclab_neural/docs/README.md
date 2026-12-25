# Isaac Lab Neural

Learned models that run Isaac Lab tasks, in two independent parts:

- **Neural robot dynamics (NeRD):** a learned solver inside the Newton backend. Newton keeps the scene, and the model
  predicts the robot's next state.
- **World models:** a physics backend of its own. A learned model generates camera frames from joint targets in place
  of a physics engine; it does not use Newton. See the "Neural (World Models)" page under Physics Backends in the
  Isaac Lab documentation.

## Neural robot dynamics

`NeRDCfg` defines the model architecture and physical inputs. Task-specific definitions such as
`AnymalCNeRDCfg` do not contain recording, optimization or inference workflows.

`NeRDTrainingCfg` independently configures optimization. Recording uses task-declared environment
configurations, exploration actions, reset/termination events and existing RecorderManager terms.
The recorder term writes batched shards through the native `TrajectoryWriter` and describes the
recorded robot in the dataset. Training builds the model definition on that description.

`NeRDSolverCfg` and `MJWarpNeRDSolverCfg` configure runtime inference. Each solver adapter loads its
checkpoint during normal Newton solver construction and checks it against the live robot.
The backend owns state, contacts, graph capture and queued model changes.

The scripts in `scripts/neural` compose a task with these pieces to record and fit a model; the
package itself imports no task registry. Dataset and checkpoint paths are explicit. Policy training, playback and evaluation use
the existing RL entrypoints: `isaaclab play --rl_library rsl_rl --evaluate` scores one checkpoint on
the physics that `physics=` selects.
