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

args_cli = parser.parse_args()


def merge_datasets():
    # One root format_version labels every merged episode, so all inputs must share it (missing means 0).
    format_version = None
    for filepath in args_cli.input_files:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"The dataset file {filepath} does not exist.")
        with h5py.File(filepath, "r") as input:
            version = int(input.attrs.get("format_version", 0))
        if format_version not in (None, version):
            raise ValueError(
                f"'{filepath}' has format_version {version}, but earlier inputs have {format_version}. Convert"
                " legacy datasets with HDF5DatasetFileHandler.convert_dataset_to_xyzw before merging."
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
        data_group.attrs["total"] = sum(int(episode.attrs["num_samples"]) for episode in data_group.values())

    print(f"Merged dataset saved to {args_cli.output_file}")


if __name__ == "__main__":
    merge_datasets()
