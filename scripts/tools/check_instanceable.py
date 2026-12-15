# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Measure cloning and setup time for a USD asset with OVPhysX.

An asset path may be a local file or a Nucleus/HTTPS URL; remote assets are downloaded before use.

Usage with different inputs (replace `<Asset-Path>` and `<Asset-Path-Instanced>` with the path to the
original asset and the instanced asset respectively):

```bash
uv run python scripts/tools/check_instanceable.py <Asset-Path> -n 4096
uv run python scripts/tools/check_instanceable.py <Asset-Path-Instanced> -n 4096
```

The reported times cover scene creation and physics setup. Compare the two runs with the same backend,
clone count and hardware. Timing alone does not confirm which USD prims are instanceable.
"""

import argparse
import contextlib

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import Timer, instantiate
from isaaclab.utils.assets import check_file_path, retrieve_file_path


def main() -> None:
    """Measure cloning and setup time for a USD asset."""
    parser = argparse.ArgumentParser(description="Compare USD cloning and setup times with OVPhysX.")
    parser.add_argument("input", help="The path to the USD file.")
    parser.add_argument("-n", "--num_clones", type=int, default=128, help="Number of clones to spawn.")
    parser.add_argument("-s", "--spacing", type=float, default=1.5, help="Spacing between instances in a grid.")
    add_launcher_args(parser)
    args_cli = parser.parse_args()

    if not check_file_path(args_cli.input):
        raise ValueError(f"Invalid file path: {args_cli.input}")
    # Let --help work without the optional OVPhysX package.
    from isaaclab_ov.physics import OvPhysxCfg

    sim_cfg = SimulationCfg(dt=0.01, physics=OvPhysxCfg())
    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)

        num_clones = args_cli.num_clones
        scene_cfg = InteractiveSceneCfg(num_envs=num_clones, env_spacing=args_cli.spacing)
        scene_cfg.light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DistantLightCfg())
        # Resolve through retrieve_file_path so Nucleus/HTTPS inputs are downloaded first; applying
        # os.path.abspath() to a URL would prepend the working directory and corrupt it.
        scene_cfg.asset = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Asset", spawn=sim_utils.UsdFileCfg(usd_path=retrieve_file_path(args_cli.input))
        )

        # Create a timer to measure the cloning time
        with Timer(f"[#clones: {num_clones}] Asset: {args_cli.input}"):
            # Clone the scene
            with Timer(">>> Cloning time (scene creation)"):
                _scene = instantiate(scene_cfg, sim)
            # Play the simulator
            with Timer(">>> Setup time (sim.reset)"):
                sim.reset()

        # Simulate scene (if a GUI is open)
        if sim.visualizers:
            with contextlib.suppress(KeyboardInterrupt):
                while sim.is_running():
                    # perform step
                    sim.step()


if __name__ == "__main__":
    # run the main function
    main()
