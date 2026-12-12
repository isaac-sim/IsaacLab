<!--
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

# Bucket drum rover on streaming MPM soil

`IsaacContrib-Excavation-MPM-BucketDrumRover` is a wheeled rover that digs soil, carries it and dumps it.
The soil is a 12 cm layer of dry sand over firm ground, simulated as a Newton MPM particle pool that follows
the rover. The tile cache keeps what the rover leaves behind: its ruts, the trench and the dumped soil.

The rover follows the layout of NASA's RASSOR excavator (Mueller et al., "Regolith Advanced Surface Systems
Operations Robot (RASSOR)", IEEE Aerospace Conference, 2013): an arm with one joint at each end of the
chassis and a bucket drum at the tip of each arm. A drum is hollow and its scoops spiral from the rim to the
middle. Turned in the digging direction the scoops cut the soil and carry it inward, where it stays; turned
the other way they let it out. The two drums turn in opposite directions, so their digging forces on the
rover cancel. The rover is built from boxes and cylinders in `util/rover.py`; it drives on four wheels, where
RASSOR has tracks, and its dimensions are chosen for the simulation, not taken from RASSOR.

## Actions

| Action | Joints | Unit |
| --- | --- | --- |
| Wheel speed | four wheels | rad/s, positive rolls forward |
| Arm angle | front and rear arm | rad, positive lowers the drum |
| Drum speed | front and rear drum | rad/s, positive digs, negative empties |

The environment has no reward and no trained policy. A script drives it through one cycle:

```bash
uv run isaaclab -p examples/mpm/bucket_drum_rover_excavation.py
```

In that cycle the drums collect about 4 kg (front) and 8 kg (rear) of soil in 15 s of digging, keep it while
the rover drives 1.9 m, and are empty 3 s after they reverse.

## Notes

- The wheels and the drums are the bodies the soil acts on. The rover rests on the soil and sinks about 2 cm.
- The soil's force is fed back to the rover at full strength (`proxy_relaxation=1.0`). Under-relaxed, the force
  arrives late and the rover bounces higher on the soil with every landing.
- The simulated patch is 2.8 m long and 1.2 m wide and does not turn with the rover, so the rover drives
  along X.
- The scoops are 3 cm thick and the grid cells are 2.5 cm. Thinner scoops or a coarser grid are not tried.
- The task needs a Newton build with particle streaming.
