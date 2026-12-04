# Isaac Lab: Omniverse Integrations

This extension provides the kit-less OVPhysX simulation backend and Omniverse
renderers for Isaac Lab, including OVRTX for RTX-based tiled camera rendering.

PhysX USD schemas and material configurations are available without the Kit
integration package:

```python
from isaaclab_ov.sim.schemas import PhysxJointCfg, PhysxRigidBodyCfg
from isaaclab_ov.sim.spawners.materials import PhysxMaterialCfg
```

The Kit integration package and its compatibility exports have been removed.
Update imports to the standalone paths above. The configuration classes, schema
attributes, and joint velocity unit conversions retain their existing behavior.
