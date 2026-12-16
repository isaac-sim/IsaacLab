# OV Simulation Data API in Isaac Lab


## Overview

The goal is for Isaac Sim Next and Isaac Lab to share simulators, renderers, and world models. The OV Sim Data API specification defines how these components read and write simulation state.

## RenderData

I propose aligning BaseRenderer with the OV Simulation Data API by replacing the render_data argument with usd-path, an immutable key scoped to the simulation. Callers would use the path to address renderer operations, while each backend would manage its own rendering resources.
The main design choice is what the path identifies. A camera prim defines a viewpoint. A render product defines a capture from one or more viewpoints, including its resolution, requested outputs, and capture lifecycle. Since create_render_data(CameraRenderSpec) already sets up those capture properties, I propose using the render product’s path for capture operations.

## Sensor pose and calibration writes

`update_sensor(render_data, positions, orientations)` and `update_sensor_intrinsics(render_data, intrinsics, parameters)` are Isaac Lab migration operations. The *OV Sim Data API — Implementation-Agnostic Specification* (draft 0.4.9, §4.1, revision `e44580bd`) requires each update to identify the attributes it writes and supply aligned values for the affected prims. The two operations apply that requirement to pose and calibration, which can change independently.

| Operation | Observable acceptance criterion |
| --- | --- |
| `update_sensor` | Moving a camera changes its rendered viewpoint and preserves its projection. The pose call takes only the capture path, positions, and orientations. |
| `update_sensor_intrinsics` | Changing focal length with the camera pose held fixed changes the projection. If the backend rejects a proposed calibration, the previous calibration remains usable. |

These operations resolve the capture path to sensor prims inside each backend and take effect in render order. Full §4.1 conformance requires explicit prim keys, attribute columns, and simulation timestamps. Reviewers can verify that migration by writing pose and calibration independently at distinct simulation times and reading back each attribute at both times.
