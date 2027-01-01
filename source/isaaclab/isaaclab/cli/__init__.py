# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import importlib.metadata
import logging
import sys
from pathlib import Path

from .commands.format import command_format
from .commands.list_envs import command_list_envs
from .commands.misc import command_build_docs, command_editor
from .utils import ISAACLAB_ROOT, run_python_command

logger = logging.getLogger(__name__)

_TASK_ENTRY_POINT_GROUP = "isaaclab.tasks"


def _exit_on_error(status: int) -> None:
    """Raise ``SystemExit`` when an in-process command reports a failure."""
    if status != 0:
        raise SystemExit(status)


def load_external_tasks() -> None:
    """Import task packages registered by installed downstream projects.

    Load the ``isaaclab.tasks`` entry points before looking up registered task IDs.
    Entry points should reference modules so repeated discovery uses Python's import cache.
    A package that fails to import is reported with a warning, so one broken package cannot stop
    every workflow.
    """
    for entry_point in importlib.metadata.entry_points(group=_TASK_ENTRY_POINT_GROUP):
        try:
            entry_point.load()
        except Exception:
            logger.warning(
                f"The '{entry_point.name}' task entry point of {entry_point.dist.name} failed to load.", exc_info=True
            )


def train(args: list[str] | None = None) -> None:
    """Run unified reinforcement learning training."""
    from isaaclab_rl.entrypoints import run_train_cli

    _exit_on_error(run_train_cli(args))


def train_multigpu(args: list[str] | None = None) -> None:
    """Run unified multi-GPU reinforcement learning training."""
    from isaaclab_rl.entrypoints import run_train_multigpu_cli

    _exit_on_error(run_train_multigpu_cli(args))


def play(args: list[str] | None = None) -> None:
    """Run unified reinforcement learning playback."""
    from isaaclab_rl.entrypoints import run_play_cli

    _exit_on_error(run_play_cli(args))


def leapp(args: list[str] | None = None) -> None:
    """Export or deploy a policy with LEAPP."""
    parser = argparse.ArgumentParser(
        description="Export or deploy policies with LEAPP.",
        prog=f"{Path(sys.argv[0]).name} leapp",
    )
    parser.add_argument("command", choices=("export", "deploy"), help="LEAPP workflow to run.")
    if args is None:
        args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        parser.parse_args(args)
    parsed_args = parser.parse_args(args[:1])
    command_args = args[1:]

    if parsed_args.command == "export":
        from isaaclab_rl.entrypoints import run_export_cli

        _exit_on_error(run_export_cli(command_args))
    else:
        from .commands.deploy import command_deploy_leapp

        _exit_on_error(command_deploy_leapp(command_args))


def zero_agent(args: list[str] | None = None) -> None:
    """Run an environment with a zero-action agent."""
    from isaaclab_rl.entrypoints import run_zero_agent_cli

    _exit_on_error(run_zero_agent_cli(args))


def random_agent(args: list[str] | None = None) -> None:
    """Run an environment with a random-action agent."""
    from isaaclab_rl.entrypoints import run_random_agent_cli

    _exit_on_error(run_random_agent_cli(args))


def list_envs(args: list[str] | None = None) -> None:
    """List registered Isaac Lab environments."""
    command_list_envs(args)


def demo(args: list[str] | None = None) -> None:
    """List or run a packaged Isaac Lab demo.

    Args:
        args: Command-line arguments. Uses ``sys.argv`` when omitted.
    """
    from isaaclab.programs import DEMOS, run_program_cli

    run_program_cli("demo", DEMOS, args)


def example(args: list[str] | None = None) -> None:
    """List or run a packaged Isaac Lab example.

    Args:
        args: Command-line arguments. Uses ``sys.argv`` when omitted.
    """
    from isaaclab.programs import EXAMPLES, run_program_cli

    run_program_cli("example", EXAMPLES, args)


def teleop(args: list[str] | None = None) -> None:
    """Run a live teleoperation, demonstration recording, or demonstration replay workflow.

    Args:
        args: Command-line arguments. Uses ``sys.argv`` when omitted.
    """
    from isaaclab_teleop.entrypoints import run_cli

    _exit_on_error(run_cli(args))


def benchmark(args: list[str] | None = None) -> None:
    """Run a runtime, startup, training, or play benchmark, optionally across several GPUs.

    Args:
        args: Command-line arguments. Uses sys.argv when omitted.
    """
    from ..benchmark import run_benchmark_cli

    _exit_on_error(run_benchmark_cli(args))


def microbenchmark(args: list[str] | None = None) -> None:
    """Run a component micro-benchmark with an exact physics variant."""
    from ..benchmark import run_microbenchmark_cli

    _exit_on_error(run_microbenchmark_cli(args))


def cli() -> None:
    """Parse CLI arguments and run the requested command."""
    task_commands = {
        "benchmark": benchmark,
        "leapp": leapp,
        "microbenchmark": microbenchmark,
        "train": train,
        "train_multigpu": train_multigpu,
        "play": play,
        "zero_agent": zero_agent,
        "random_agent": random_agent,
    }
    if len(sys.argv) > 1:
        name = sys.argv[1]
        if name in task_commands:
            # Task entry points import decorated math helpers. LEAPP export disables TorchScript in
            # run_export_cli(), which runs only after this import, so those helpers stay compiled.
            if name == "leapp" and len(sys.argv) > 2 and sys.argv[2] == "export":
                import torch

                torch.jit._state.disable()
            load_external_tasks()
            task_commands[name](sys.argv[2:])
            return
        standalone = {"list_envs": list_envs, "demo": demo, "example": example, "teleop": teleop}
        if name in standalone:
            standalone[name](sys.argv[2:])
            return

    executable_name = Path(sys.argv[0]).name
    parser = argparse.ArgumentParser(
        description="Isaac Lab CLI",
        prog=executable_name if executable_name != "__main__.py" else "isaaclab",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "commands:\n"
            "  benchmark       Run a runtime, startup, training, or play benchmark\n"
            "                  (append _multigpu to a workflow to run it across GPUs)\n"
            "  microbenchmark  Run a component micro-benchmark\n"
            "  demo            List or run packaged demonstrations\n"
            "  example         List or run packaged standalone examples\n"
            "  leapp           Export or deploy a policy with LEAPP\n"
            "  list_envs       List registered environments and presets\n"
            "  train           Train an RL policy\n"
            "  train_multigpu  Train an RL policy across multiple GPUs\n"
            "  play            Play a trained RL policy\n"
            "  zero_agent      Run an environment with zero actions\n"
            "  random_agent    Run an environment with random actions\n"
            "  teleop          Run a live teleoperation, demo recording, or demo replay workflow"
        ),
    )

    parser.add_argument(
        "-f",
        "--format",
        nargs="*",
        metavar="FILE",
        help="Run pre-commit on selected files, or on all tracked files when none are supplied.",
    )
    parser.add_argument(
        "-p",
        "--python",
        nargs=argparse.REMAINDER,
        help="Run Python in the active environment.",
    )
    parser.add_argument(
        "-t",
        "--test",
        nargs=argparse.REMAINDER,
        help="Run the repository tooling tests under tools/ with pytest.",
    )
    parser.add_argument(
        "-o",
        "--docker",
        nargs=argparse.REMAINDER,
        help="Run the docker container helper script (docker/container.py).",
    )
    parser.add_argument(
        "--editor",
        nargs=argparse.REMAINDER,
        help="Generate editor settings and import paths for the current workspace.",
    )
    parser.add_argument(
        "-d",
        "--docs",
        action="store_true",
        help="Build the documentation from source using sphinx.",
    )
    parser.add_argument(
        "--docs_multi",
        action="store_true",
        help="Build the multi-version documentation from source using sphinx-multiversion.",
    )
    parser.add_argument(
        "-n",
        "--new",
        nargs=argparse.REMAINDER,
        help="Create a new external project or internal task from template.",
    )

    args = parser.parse_args()

    if (
        args.format is not None or args.docs or args.docs_multi or args.docker is not None or args.test is not None
    ) and not (ISAACLAB_ROOT / "pyproject.toml").is_file():
        parser.error(
            "This command requires an Isaac Lab source checkout. Run it with uv run isaaclab from that checkout."
        )

    if args.format is not None:
        command_format(args.format)

    elif args.editor is not None:
        command_editor(args.editor)

    elif args.docs or args.docs_multi:
        command_build_docs(multi_version=args.docs_multi)

    elif args.docker is not None:
        run_python_command(ISAACLAB_ROOT / "docker" / "container.py", args.docker)

    elif args.python is not None:
        script, *arguments = args.python or ["-i"]
        run_python_command(script, arguments)

    elif args.new is not None:
        run_python_command(ISAACLAB_ROOT / "tools" / "template" / "cli.py", args.new)

    elif args.test is not None:
        run_python_command("-m", ["pytest", str(ISAACLAB_ROOT / "tools"), *args.test])

    else:
        parser.print_help()
