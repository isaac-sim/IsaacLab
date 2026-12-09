# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generate concrete tabletop pick/place tasks that later runs replay.

With Isaac Lab installed, run::

    uv run python scripts/tools/generate_tabletop_tasks.py --num_tasks 64 --viz none

Every reset of ``IsaacContrib-TableTop-PickPlace-Franka`` samples new objects, a table, start poses and
an instruction. This script resets the environment until it has ``--num_tasks`` such resets and saves
them as records, alternating between the task families (``--tasks`` selects families). No policy runs
and the simulation is not stepped.

The JSON file holds one record per line under ``"tasks"``; a task's ID is its position in that list.
``env.tabletop.set_task(env_ids, records)`` replays records on any worlds at their next reset, and
``scripts/large_models/pi05_evaluate.py --task_file`` runs trials of each record.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="IsaacContrib-TableTop-PickPlace-Franka")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_tasks", type=int, default=64, help="Number of tasks to generate.")
parser.add_argument("--tasks", nargs="+", metavar="FAMILY", help="Task families; default: all declared families.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--output", type=Path, default=Path(__file__).resolve().parents[2] / "datasets/heterogeneous_tasks/tasks.json"
)
add_launcher_args(parser)
args, overrides = parser.parse_known_args()
if min(args.num_envs, args.num_tasks) < 1:
    parser.error("--num_envs and --num_tasks must be positive")

import gymnasium as gym  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main() -> None:
    """Record resets of the registered scene until the requested number of tasks is reached."""
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, overrides=overrides)
    cfg.seed = args.seed
    families = list(cfg.tasks)
    selected = args.tasks or families
    if unknown := set(selected) - set(families):
        parser.error(f"Unknown task families: {sorted(unknown)}")
    tasks = []
    with launch_simulation(cfg, args):
        with closing(gym.make(args.task, cfg=cfg).unwrapped) as env:
            worlds = list(range(env.num_envs))
            while len(tasks) < args.num_tasks:
                requests = [families.index(selected[(len(tasks) + world) % len(selected)]) for world in worlds]
                env.tabletop.set_task(worlds, requests)
                env.reset(seed=None if tasks else args.seed)
                tasks += env.tabletop.recorded_tasks(worlds)
        # Save before the launcher closes: a Kit application ends the process on exit.
        lines = ",\n".join(json.dumps(task) for task in tasks[: args.num_tasks])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f'{{"env": {json.dumps(args.task)}, "seed": {args.seed}, "tasks": [\n{lines}\n]}}\n')
    print(f"Saved {args.num_tasks} tasks to {args.output}", flush=True)


if __name__ == "__main__":
    main()
