# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Inspect USD instances and measure cloning and setup time with OVPhysX.

An asset path may be a local file or a Nucleus/HTTPS URL; remote assets are downloaded before use.

Usage with different inputs (replace `<Asset-Path>` and `<Asset-Path-Instanced>` with the path to the
original asset and the instanced asset respectively):

```bash
uv run --extra ovphysx python scripts/tools/check_instanceable.py <Asset-Path> -n 4096
uv run --extra ovphysx python scripts/tools/check_instanceable.py <Asset-Path-Instanced> -n 4096
```

The counts describe the asset under env_0. OVPhysX creates the remaining clones in physics.
Compare scene creation and reset times with the same clone count, backend, visualizer and hardware.
"""

import argparse
import contextlib
from types import SimpleNamespace

from isaaclab_ov.physics import OvPhysxCfg

from pxr import Usd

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

    num_clones = args_cli.num_clones
    sim_cfg = SimulationCfg(dt=0.01, physics=OvPhysxCfg())
    scene_cfg = InteractiveSceneCfg(num_envs=num_clones, env_spacing=args_cli.spacing)
    scene_cfg.light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DistantLightCfg())
    # Viewers such as newton_rtx need the scene at launch to add their cameras.
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        sim = SimulationContext(sim_cfg)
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

        asset = sim_utils.get_current_stage().GetPrimAtPath("/World/envs/env_0/Asset")
        prims = list(Usd.PrimRange(asset, Usd.TraverseInstanceProxies()))
        print(
            f">>> USD instances: {sum(prim.IsInstance() for prim in prims)}, "
            f"prims inside instances: {sum(prim.IsInstanceProxy() for prim in prims)}/{len(prims)}"
        )

        # Keep stepping while a visualizer is open.
        if sim.visualizers:
            with contextlib.suppress(KeyboardInterrupt):
                while sim.is_running():
                    # perform step
                    sim.step()


if __name__ == "__main__":
    # run the main function
    main()
