# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import os

import h5py

parser = argparse.ArgumentParser(description="Merge a set of HDF5 datasets.")
parser.add_argument(
    "--input_files",
    type=str,
    nargs="+",
    required=True,
    help="A list of paths to HDF5 files to merge.",
)
parser.add_argument("--output_file", type=str, default="merged_dataset.hdf5", help="File path to merged output.")

parser.add_argument(
    "--unversioned_format_version",
    type=int,
    choices=(0, 1),
    help="Confirmed format of inputs without format_version: 0 for WXYZ, 1 for XYZW. No ordering is inferred.",
)

args_cli = parser.parse_args()


def merge_datasets():
    # One root format_version labels every merged episode, so all inputs must have a known, shared format.
    format_version = None
    for filepath in args_cli.input_files:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"The dataset file {filepath} does not exist.")
        # Opening the output truncates it, so it must not be an input, even through a symlink or hard link.
        if os.path.exists(args_cli.output_file) and os.path.samefile(filepath, args_cli.output_file):
            raise ValueError(
                f"Output file '{args_cli.output_file}' is the same file as input '{filepath}' and would overwrite it."
                " Set --output_file to a different path."
            )
        with h5py.File(filepath, "r") as input:
            version = input.attrs.get("format_version", args_cli.unversioned_format_version)
        if version is None:
            raise ValueError(
                f"'{filepath}' has no format_version; older tools may have dropped it. Verify the source ordering"
                " and set --unversioned_format_version to 0 (WXYZ) or 1 (XYZW)."
            )
        version = int(version)
        if format_version not in (None, version):
            raise ValueError(
                f"'{filepath}' has format_version {version}, but earlier inputs have {format_version}. "
                "Merge only matching formats; convert confirmed WXYZ data to XYZW before mixing formats."
            )
        format_version = version

    with h5py.File(args_cli.output_file, "w") as output:
        output.attrs["format_version"] = format_version
        episode_idx = 0
        data_group = output.create_group("data")

        for input_index, filepath in enumerate(args_cli.input_files):
            with h5py.File(filepath, "r") as input:
                for episode in input["data"]:
                    input.copy(f"data/{episode}", output, f"data/demo_{episode_idx}")
                    episode_idx += 1

                if input_index == 0:
                    data_group.attrs["env_args"] = input["data"].attrs["env_args"]
        data_group.attrs["total"] = sum(len(episode.get("actions", ())) for episode in data_group.values())

    print(f"Merged dataset saved to {args_cli.output_file}")


if __name__ == "__main__":
    merge_datasets()
