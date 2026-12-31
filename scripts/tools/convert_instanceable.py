# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Utility to bulk convert URDFs or mesh files into instanceable USD format.

Unified Robot Description Format (URDF) is an XML file format used in ROS to describe all elements of
a robot. For more information, see: http://wiki.ros.org/urdf

URDF conversion uses the standalone URDF importer from the importers extra.
Mesh conversion uses trimesh and can run without the importers extra.

Unique stems use a flat output directory. Repeated stems keep their relative parent directory.
Files sharing a stem in one directory also keep their extension in the directory name.

positional arguments:
  input               The path to the input directory containing URDFs and Meshes.
  output              The path to directory to store the instanceable files.

optional arguments:
  -h, --help                Show this help message and exit
  --conversion-type         Select file type to convert, urdf, mesh, or both. (default: both)
  --merge-joints            Consolidate links that are connected by fixed joints. (default: False)
  --fix-base                Fix the base to where it is imported. (default: False)
  --make-instanceable       Make the asset instanceable for efficient cloning. (default: True)

"""

import argparse
from collections import Counter
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim.converters import MeshConverter, MeshConverterCfg, UrdfConverter, UrdfConverterCfg
from isaaclab.sim.schemas import schemas_cfg
from isaaclab.utils.version import standalone_importers_available

parser = argparse.ArgumentParser(description="Utility to convert a URDF or mesh into an Instanceable asset.")
parser.add_argument("input", type=Path, help="The path to the input directory.")
parser.add_argument("output", type=Path, help="The path to directory to store converted instanceable files.")
parser.add_argument(
    "--conversion-type", type=str.lower, choices=("urdf", "mesh", "both"), default="both", help="File type to convert."
)
parser.add_argument(
    "--merge-joints",
    action="store_true",
    default=False,
    help="Consolidate links that are connected by fixed joints.",
)
parser.add_argument("--fix-base", action="store_true", default=False, help="Fix the base to where it is imported.")
parser.add_argument(
    "--make-instanceable",
    action="store_true",
    default=True,
    help="Make the asset instanceable for efficient cloning.",
)
parser.add_argument(
    "--collision-approximation",
    type=str,
    default="convexDecomposition",
    choices=["convexDecomposition", "convexHull", "none"],
    help=(
        'The method used for approximating collision mesh. Set to "none" '
        "to not add a collision mesh to the converted mesh."
    ),
)
parser.add_argument(
    "--mass",
    type=float,
    default=None,
    help="The mass (in kg) to assign to the converted asset. If not provided, then no mass is added.",
)

add_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.conversion_type != "mesh" and not standalone_importers_available():
    raise SystemExit("URDF conversion requires the importers extra. Run with uv run --extra importers.")


def main():
    if not args_cli.input.is_dir():
        parser.error(f"Input directory does not exist: {args_cli.input}")

    mesh = (".dae", ".glb", ".gltf", ".obj", ".ply", ".stl")
    extensions = {"urdf": (".urdf",), "mesh": mesh, "both": (".urdf", *mesh)}[args_cli.conversion_type]
    sources = [p for p in args_cli.input.rglob("*") if p.suffix.lower() in extensions and p.is_file()]
    stems = Counter(p.stem for p in sources)
    siblings = Counter(p.with_suffix("") for p in sources)

    destinations = {}
    for source in sources:
        relative = source.relative_to(args_cli.input)
        folder = relative.parent if stems[source.stem] > 1 else Path()
        name = source.name if siblings[source.with_suffix("")] > 1 else source.stem
        target = args_cli.output / folder / name
        if target in destinations:
            parser.error(f"{source} and {destinations[target]} both convert into {target}")
        destinations[target] = source

    for target, source in destinations.items():
        common = dict(
            asset_path=str(source),
            usd_dir=str(target),
            usd_file_name=f"{source.stem}.usd",
            make_instanceable=args_cli.make_instanceable,
            force_usd_conversion=True,
        )
        if source.suffix.lower() == ".urdf":
            cfg = UrdfConverterCfg(**common, fix_base=args_cli.fix_base, merge_fixed_joints=args_cli.merge_joints)
            converter = UrdfConverter(cfg)
        else:
            collision = args_cli.collision_approximation
            cfg = MeshConverterCfg(
                **common,
                mass_props=schemas_cfg.MassCfg(mass=args_cli.mass) if args_cli.mass is not None else None,
                rigid_props=schemas_cfg.UsdPhysicsRigidBodyCfg() if args_cli.mass is not None else None,
                collision_props=schemas_cfg.UsdPhysicsCollisionCfg(collision_enabled=collision != "none"),
                mesh_collision_props=(
                    schemas_cfg.UsdPhysicsMeshCollisionCfg(mesh_approximation_name=collision)
                    if collision != "none"
                    else None
                ),
            )
            converter = MeshConverter(cfg)
        print(f"Generated USD file: {converter.usd_path}")


if __name__ == "__main__":
    with launch_simulation(None, args_cli):
        main()
