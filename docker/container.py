#!/usr/bin/env python3

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import shutil
from pathlib import Path

# __package__ is empty when this file runs as a script (./docker/container.py), where
# docker/ is itself on sys.path, and "docker" when the tests import it as docker.container.
# The relative form keeps docker.utils.* a single module object, so patches applied by the
# tests affect the same modules this CLI uses.
if __package__:
    from .utils import ContainerInterface, x11_utils
else:
    from utils import ContainerInterface, x11_utils


def parse_cli_args() -> argparse.Namespace:
    """Parse command line arguments.

    This function creates a parser object and adds subparsers for each command. The function then parses the
    command line arguments and returns the parsed arguments.

    Returns:
        The parsed command line arguments.
    """
    parser = argparse.ArgumentParser(description="Utility for using Docker with Isaac Lab.")
    # Written before the command, the profile stays put while stepping through the lifecycle, so
    # only the last word changes between calls: '-p kitless build', then '-p kitless start'.
    parser.add_argument(
        "-p",
        "--profile",
        dest="profile_before",
        default=None,
        help="Container profile, as an alternative to the positional argument. Example: 'kitless'.",
    )

    # We have to create separate parent parsers for common options to our subparsers
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument(
        "profile",
        nargs="?",
        default=None,
        help="Optional container profile specification. Defaults to 'kitless'. Example: 'kitless'.",
    )
    parent_parser.add_argument(
        "-p",
        "--profile",
        dest="profile_after",
        default=None,
        help="Container profile, as an alternative to the positional argument.",
    )
    parent_parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help=(
            "Allows additional '.yaml' files to be passed to the docker compose command. These files will be merged"
            " with 'docker-compose.yaml' in their provided order."
        ),
    )
    parent_parser.add_argument(
        "--env-files",
        nargs="*",
        default=None,
        help=(
            "Allows additional '.env' files to be passed to the docker compose command. These files will be merged with"
            " the profile's default environment files in their provided order."
        ),
    )
    parent_parser.add_argument(
        "--suffix",
        nargs="?",
        default=None,
        help=(
            "Optional docker image and container name suffix.  Defaults to None, in which case, the docker name"
            " suffix is set to the empty string. A hyphen is inserted in between the profile and the suffix if"
            ' the suffix is a nonempty string.  For example, if "kitless" is passed to profile, and "custom" is'
            " passed to suffix, then the produced docker image and container will be named"
            " ``isaac-lab-kitless-custom``."
        ),
    )
    parent_parser.add_argument(
        "--info",
        action="store_true",
        help="Print the container interface information. This is useful for debugging purposes.",
    )

    # Actual command definition begins here
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser(
        "build",
        help="Build the docker image without creating the container.",
        parents=[parent_parser],
    )
    build.add_argument("--pull", action="store_true", help="Check for updated parent images before building.")
    subparsers.add_parser(
        "start",
        help="Build the docker image and create the container in detached mode.",
        parents=[parent_parser],
    )
    subparsers.add_parser(
        "enter", help="Begin a new bash process within an existing Isaac Lab container.", parents=[parent_parser]
    )
    config = subparsers.add_parser(
        "config",
        help=(
            "Generate a docker-compose.yaml from the passed yamls, .envs, and either print to the terminal or create a"
            " yaml at output_yaml"
        ),
        parents=[parent_parser],
    )
    config.add_argument(
        "--output-yaml", nargs="?", default=None, help="Yaml file to write config output to. Defaults to None."
    )
    subparsers.add_parser(
        "copy", help="Copy build and logs artifacts from the container to the host machine.", parents=[parent_parser]
    )
    stop = subparsers.add_parser(
        "stop", help="Stop and remove the container, preserving caches and artifacts.", parents=[parent_parser]
    )
    stop.add_argument(
        "--remove-volumes", action="store_true", help="Also delete Compose volumes, including caches, logs, and data."
    )

    # parse the arguments to determine the command
    args = parser.parse_args()

    # the profile may be given positionally, or with -p before or after the command; all must agree
    given = {p for p in (args.profile, args.profile_before, args.profile_after) if p is not None}
    if len(given) > 1:
        parser.error(f"conflicting profiles: {', '.join(sorted(given))}")
    args.profile = given.pop() if given else "kitless"
    if args.profile == "base":
        parser.error(
            "the 'base' profile was removed together with Isaac Sim; use 'kitless'."
            " Remove an existing container with 'docker rm --force isaac-lab-base'."
        )

    return args


def start_container(ci: ContainerInterface):
    """Start the container, adding the X11 forwarding overlay when X11 forwarding is enabled.

    Args:
        ci: The container interface to start.
    """
    # check if x11 forwarding is enabled
    x11_outputs = x11_utils.x11_check(ci.statefile)
    # if x11 forwarding is enabled, add the x11 yaml and environment variables
    if x11_outputs is not None:
        (x11_yaml, x11_envar) = x11_outputs
        ci.add_yamls += x11_yaml
        ci.environ.update(x11_envar)
    # start the container
    ci.start()


def main(args: argparse.Namespace):
    """Main function for the Docker utility."""
    # check if docker is installed
    if not shutil.which("docker"):
        raise RuntimeError(
            "Docker is not installed! Please check the 'Docker Guide' for instruction: "
            "https://isaac-sim.github.io/IsaacLab/source/workflows/docker/index.html"
        )

    # creating container interface
    ci = ContainerInterface(
        context_dir=Path(__file__).resolve().parent,
        profile=args.profile,
        yamls=args.files,
        envs=args.env_files,
        suffix=args.suffix,
    )
    if args.info:
        print("[INFO] Printing container interface information...\n")
        ci.print_info()
        return

    print(f"[INFO] Using container profile: {ci.profile}")
    if args.command == "build":
        # check if x11 forwarding is enabled
        x11_outputs = x11_utils.x11_check(ci.statefile)
        # if x11 forwarding is enabled, add the x11 yaml and environment variables
        if x11_outputs is not None:
            (x11_yaml, x11_envar) = x11_outputs
            ci.add_yamls += x11_yaml
            ci.environ.update(x11_envar)
        # build the image
        ci.build(pull=args.pull)
    elif args.command == "start":
        start_container(ci)
    elif args.command == "enter":
        # Entering a container that is not up used to be an error telling the user to run
        # 'start' themselves. Do it for them: 'stop' also deletes the .xauth file, so the
        # refresh below would fail on its own anyway.
        if not ci.is_container_running():
            print(
                f"[INFO] Container '{ci.container_name}' is not running. Starting it first"
                " (this builds the image if it does not exist yet)...\n"
            )
            start_container(ci)
        # refresh the x11 forwarding
        x11_utils.x11_refresh(ci.statefile)
        # enter the container
        ci.enter()
    elif args.command == "config":
        ci.config(args.output_yaml)
    elif args.command == "copy":
        ci.copy()
    elif args.command == "stop":
        # stop the container
        ci.stop(remove_volumes=args.remove_volumes)
        # cleanup the x11 forwarding
        x11_utils.x11_cleanup(ci.statefile)
    else:
        raise RuntimeError(f"Invalid command provided: {args.command}. Please check the help message.")


if __name__ == "__main__":
    args_cli = parse_cli_args()
    main(args_cli)
