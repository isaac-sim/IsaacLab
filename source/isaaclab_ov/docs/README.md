# Isaac Lab: Omniverse Integrations

This extension provides the kit-less OVPhysX simulation backend and Omniverse
renderers for Isaac Lab, including OVRTX for RTX-based tiled camera rendering.

PhysX USD schemas and material configurations are available without the Kit
integration package:

```python
from isaaclab_ov.sim.schemas import PhysxJointCfg, PhysxRigidBodyCfg
from isaaclab_ov.sim.spawners.materials import PhysxMaterialCfg
```

The existing `isaaclab_isaacsim.sim.schemas` and
`isaaclab_isaacsim.sim.spawners.materials` imports remain compatibility exports.
New code should use the standalone paths. The configuration classes, schema
attributes, and joint velocity unit conversions retain their existing behavior.
