<!--
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

# Bucket drum rover on streaming MPM soil

`IsaacContrib-Excavation-MPM-BucketDrumRover` is a wheeled rover that digs soil, carries it and dumps it.
The soil is a 20 cm layer of dry sand over firm ground, simulated as a Newton MPM particle pool that follows
the rover. The tile cache keeps what the rover leaves behind: its ruts, the trench and the dumped soil.

The rover follows the layout of NASA's RASSOR excavator (Mueller et al., "Regolith Advanced Surface Systems
Operations Robot (RASSOR)", IEEE Aerospace Conference, 2013): an arm with one joint at each end of the
chassis and a bucket drum at the tip of each arm. A drum is hollow and its scoops spiral from the rim to the
middle. Turned in the digging direction the scoops cut the soil and carry it inward, where it stays; turned
the other way they let it out. The two drums turn in opposite directions, so their digging forces on the
rover cancel. The rover is built in `util/rover.py`: boxes and cylinders collide, and smooth meshes, treads,
rims and the parts on the chassis are drawn only. It drives on four wheels, where RASSOR has tracks, and its
dimensions are chosen for the simulation, not taken from RASSOR.

## Actions

| Action | Joints | Unit |
| --- | --- | --- |
| Wheel speed | four wheels | rad/s, positive rolls forward |
| Arm angle | front and rear arm | rad, positive lowers the drum |
| Drum speed | front and rear drum | rad/s, positive digs, negative empties |

The environment has no reward and no trained policy. A script drives it through one cycle:

```bash
uv run isaaclab -p examples/mpm/bucket_drum_rover_excavation.py
# the ray-traced view, with the sun low so that the ruts and the trench cast shadows
uv run isaaclab -p examples/mpm/bucket_drum_rover_excavation.py --visualizer newton_rtx
```

In that cycle the drums cut 8 cm deep while the rover advances 0.5 m, collect about 15 kg (front) and 6 kg
(rear) of soil in 18 s, keep it while the rover drives 1.2 m, and are empty 4 s after they reverse.

## Notes

- The wheels and the drums are the bodies the soil acts on. The rover rests on the soil and sinks about 2 cm.
- The wheel drives are soft speed controllers. Stiffer ones spin the wheels at once, and the wheels then dig
  themselves into the soil instead of driving off. While digging, the script commands a higher wheel speed
  than the rover reaches, to push against the drag of the drums.
- The arm drives cannot lift the rover, and the script lowers the drums into the soil slowly. Lowered faster
  than they cut, the drums push the rover up.
- The soil's force is fed back to the rover at full strength (`proxy_relaxation=1.0`). Under-relaxed, the force
  arrives late and the rover bounces higher on the soil with every landing.
- The simulated patch is 2.8 m long and 1.2 m wide and does not turn with the rover, so the rover drives
  along X.
- The scoops are 3 cm thick and the grid cells are 2.5 cm. Thinner scoops or a coarser grid are not tried.
- The task needs a Newton build with particle streaming.
