# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Utility to convert a triangle mesh (OBJ, STL, PLY, glTF) into USD format.

The mesh is read with trimesh and written to USD with the physics properties given on the command line.
Vertex and face colors become display colors, and preview materials preserve diffuse colors, base color
textures, roughness, and metallic factors. FBX files, normal maps, transparency, and custom shaders are
not converted.


positional arguments:
  input               The path to the input mesh file.
  output              The path to store the USD file.

optional arguments:
  -h, --help                    Show this help message and exit
  --make-instanceable,          Make the asset instanceable for efficient cloning. (default: False)
  --collision-approximation     The method used for approximating collision mesh. Defaults to convexDecomposition.
                                Set to \"none\" to not add a collision mesh to the converted mesh.
                                (default: convexDecomposition)
  --mass                        The mass (in kg) to assign to the converted asset. (default: None)

"""

import argparse
import os

from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
from isaaclab.sim.schemas import schemas_cfg
from isaaclab.utils import instantiate, to_dict
from isaaclab.utils.assets import check_file_path
from isaaclab.utils.dict import print_dict

# Define collision approximation choices (must be defined before parser)
_valid_collision_approx = [
    "convexDecomposition",
    "convexHull",
    "triangleMesh",
    "meshSimplification",
    "sdf",
    "boundingCube",
    "boundingSphere",
    "none",
]

parser = argparse.ArgumentParser(description="Utility to convert a mesh file into USD format.")
parser.add_argument("input", type=str, help="The path to the input mesh file.")
parser.add_argument("output", type=str, help="The path to store the USD file.")
parser.add_argument(
    "--make-instanceable",
    action="store_true",
    default=False,
    help="Make the asset instanceable for efficient cloning.",
)
parser.add_argument(
    "--collision-approximation",
    type=str,
    default="convexDecomposition",
    choices=_valid_collision_approx,
    help="The method used for approximating the collision mesh. Set to 'none' to disable collision mesh generation.",
)
parser.add_argument(
    "--mass",
    type=float,
    default=None,
    help="The mass (in kg) to assign to the converted asset. If not provided, then no mass is added.",
)
add_launcher_args(parser)
args_cli = parser.parse_args()

# Mesh-collision approximation token authored for each collision approximation choice.
# A triangle-mesh collider uses the "none" token (the mesh itself is the collider).
collision_approximation_map = {
    "convexDecomposition": "convexDecomposition",
    "convexHull": "convexHull",
    "triangleMesh": "none",
    "meshSimplification": "meshSimplification",
    "sdf": "sdf",
    "boundingCube": "boundingCube",
    "boundingSphere": "boundingSphere",
    "none": None,
}


def preview(usd_path: str, sim_cfg: sim_utils.SimulationCfg) -> None:
    """Open the converted asset in the visualizer selected on the command line.

    Args:
        usd_path: Path of the generated USD file to display.
        sim_cfg: Simulation config resolved by :func:`~isaaclab.app.launch_simulation`.
    """
    if not sim_cfg.visualizer_cfgs:
        return

    # The physics backend ingests the USD stage and every visualizer renders the shared scene data,
    # so no backend-specific code is needed here. Physics is not stepped -- the
    # asset is shown in its imported pose until the visualizer window is closed.
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene_cfg.light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    scene_cfg.asset = AssetBaseCfg(prim_path="/World/ConvertedAsset", spawn=sim_utils.UsdFileCfg(usd_path=usd_path))
    _scene = instantiate(scene_cfg, sim)
    sim.reset()

    # Checked per visualizer rather than through ``SimulationContext.is_running``:
    # that predicate also reports True for an empty visualizer list (headless stepping), and ``render``
    # drops visualizers once they close, so the preview would never exit.
    while any(viz.is_running() and not viz.is_closed for viz in sim.visualizers):
        sim.step_visualization()


def main():
    # check valid file path
    mesh_path = args_cli.input
    if not os.path.isabs(mesh_path):
        mesh_path = os.path.abspath(mesh_path)
    if not check_file_path(mesh_path):
        raise ValueError(f"Invalid mesh file path: {mesh_path}")

    # create destination path
    dest_path = args_cli.output
    if not os.path.isabs(dest_path):
        dest_path = os.path.abspath(dest_path)

    # Mass properties
    if args_cli.mass is not None:
        mass_props = schemas_cfg.MassCfg(mass=args_cli.mass)
        rigid_props = schemas_cfg.UsdPhysicsRigidBodyCfg()
    else:
        mass_props = None
        rigid_props = None

    # Collision properties
    collision_props = schemas_cfg.UsdPhysicsCollisionCfg(collision_enabled=args_cli.collision_approximation != "none")

    # Create Mesh converter config
    approximation_name = collision_approximation_map.get(args_cli.collision_approximation)
    if approximation_name is None and args_cli.collision_approximation != "none":
        valid_keys = ", ".join(sorted(collision_approximation_map.keys()))
        raise ValueError(
            f"Invalid collision approximation type '{args_cli.collision_approximation}'. "
            f"Valid options are: {valid_keys}."
        )
    collision_cfg = (
        schemas_cfg.UsdPhysicsMeshCollisionCfg(mesh_approximation_name=approximation_name)
        if approximation_name is not None
        else None
    )

    mesh_converter_cfg = MeshConverterCfg(
        mass_props=mass_props,
        rigid_props=rigid_props,
        collision_props=collision_props,
        asset_path=mesh_path,
        force_usd_conversion=True,
        usd_dir=os.path.dirname(dest_path),
        usd_file_name=os.path.basename(dest_path),
        make_instanceable=args_cli.make_instanceable,
        mesh_collision_props=collision_cfg,
    )

    # Print info
    print("-" * 80)
    print("-" * 80)
    print(f"Input Mesh file: {mesh_path}")
    print("Mesh importer config:")
    print_dict(to_dict(mesh_converter_cfg), nesting=0)
    print("-" * 80)
    print("-" * 80)

    sim_cfg = sim_utils.SimulationCfg(physics=OvPhysxCfg())
    with launch_simulation(sim_cfg, args_cli):
        # Create Mesh converter and import the file
        mesh_converter = MeshConverter(mesh_converter_cfg)
        # print output
        print("Mesh importer output:")
        print(f"Generated USD file: {mesh_converter.usd_path}")
        print("-" * 80)
        print("-" * 80)

        preview(mesh_converter.usd_path, sim_cfg)


if __name__ == "__main__":
    main()
