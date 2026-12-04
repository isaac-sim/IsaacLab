# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import pytest
import torch

from isaaclab.test.utils import test_devices
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler

pytestmark = [pytest.mark.unit, pytest.mark.windows_ci, pytest.mark.kitless]


def test_create_dataset_file(tmp_path, monkeypatch):
    """Accept absolute paths, omitted extensions and bare filenames."""
    monkeypatch.chdir(tmp_path)
    for path in (str(tmp_path / "absolute.hdf5"), str(tmp_path / "no_extension"), "relative.hdf5"):
        dataset_file_handler = HDF5DatasetFileHandler()
        dataset_file_handler.create(path, "test_env_name")
        dataset_file_handler.close()
    assert {path.name for path in tmp_path.iterdir()} == {"absolute.hdf5", "no_extension.hdf5", "relative.hdf5"}


def test_env_args_follow_active_file(tmp_path):
    """Preserve metadata on reopen, then discard it when reusing the handler for a new file."""
    dataset_file_path = str(tmp_path / "first.hdf5")
    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.create(dataset_file_path, "test_env_name")
    dataset_file_handler.close()

    invalid_path = str(tmp_path / "invalid.hdf5")
    with h5py.File(invalid_path, "w"):
        pass
    with pytest.raises(KeyError):
        dataset_file_handler.open(invalid_path)
    # Failed acquisition releases the file and leaves the handler reusable.
    with h5py.File(invalid_path, "w"):
        pass
    dataset_file_handler.open(dataset_file_path, mode="r+")
    dataset_file_handler.add_env_args({"custom_arg": "custom_value"})
    dataset_file_handler.close()

    with h5py.File(dataset_file_path, "r") as dataset_file:
        env_args = json.loads(dataset_file["data"].attrs["env_args"])

    assert env_args == {"env_name": "test_env_name", "type": 2, "custom_arg": "custom_value"}

    second_dataset_path = str(tmp_path / "second.hdf5")
    dataset_file_handler.create(second_dataset_path, "second_env")
    dataset_file_handler.close()

    with h5py.File(second_dataset_path, "r") as dataset_file:
        env_args = json.loads(dataset_file["data"].attrs["env_args"])

    assert env_args == {"env_name": "second_env", "type": 2}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file locks are inherited by child processes")
def test_child_process_does_not_keep_closed_file_locked(tmp_path):
    """A child process started while a file is open must not keep its lock once the file is closed."""
    dataset_file_path = str(tmp_path / "dataset.hdf5")
    dataset_file_handler = HDF5DatasetFileHandler()
    children = []
    try:
        for open_file in (dataset_file_handler.create, lambda path: dataset_file_handler.open(path, mode="r+")):
            open_file(dataset_file_path)
            read_end, write_end = os.pipe()
            # close_fds=False passes on every inheritable descriptor, as native process launchers do
            children.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], close_fds=False))
            # Popen returns before the child's exec has closed its close-on-exec descriptors, which can briefly hold
            # the lock; that same step closes the child's copy of the pipe's write end, so end of file marks it done
            os.close(write_end)
            os.read(read_end, 1)
            os.close(read_end)
            dataset_file_handler.close()
            # reopening for writing needs the exclusive lock the child would still hold
            with h5py.File(dataset_file_path, "r+"):
                pass
    finally:
        for child in children:
            child.kill()
            child.wait()


@pytest.mark.parametrize("external_storage", [False, True])
def test_convert_dataset_to_xyzw_updates_format_version(tmp_path, external_storage):
    """Converted datasets should load their XYZW quaternions without converting them again."""
    input_path = str(tmp_path / "legacy.hdf5")
    output_path = str(tmp_path / "converted.hdf5")
    with h5py.File(input_path, "w") as dataset:
        dataset.attrs["format_version"] = 0
        data = dataset.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "test_env_name"})
        episode = data.create_group("demo_0")
        storage = (
            {"external": [(str(tmp_path / "poses.raw"), 0, h5py.h5f.UNLIMITED)]}
            if external_storage
            else {"compression": "gzip", "compression_opts": 9, "shuffle": True, "chunks": (2, 4), "scaleoffset": 2}
        )
        pose = episode.create_dataset(
            "root_pose", data=torch.arange(28, dtype=torch.float64).reshape(4, 7) / 17, **storage
        )
        pose.attrs["frame"] = "world"
        time = episode.create_dataset("time", data=torch.arange(4))
        time.make_scale("time")
        pose.dims[0].attach_scale(time)
        pose.dims[0].label = "time"
        episode["a_pose_alias"] = pose
        layout = h5py.VirtualLayout(shape=pose.shape, dtype=pose.dtype)
        layout[:] = h5py.VirtualSource(input_path, pose.name, shape=pose.shape)
        episode.create_virtual_dataset("virtual_pose_alias", layout)

    with h5py.File(input_path) as dataset:
        decoded = torch.from_numpy(dataset["data/demo_0/root_pose"][...])
    HDF5DatasetFileHandler.convert_dataset_to_xyzw(input_path, output_path)
    with h5py.File(input_path) as dataset:
        assert dataset.attrs["format_version"] == 0
        torch.testing.assert_close(torch.from_numpy(dataset["data/demo_0/root_pose"][...]), decoded, rtol=0, atol=0)
    Path(input_path).unlink()
    if external_storage:
        (tmp_path / "poses.raw").unlink()
    with h5py.File(output_path) as dataset:
        pose = dataset["data/demo_0/root_pose"]
        assert pose.external is None and pose.attrs["frame"] == "world"
        if not external_storage:
            assert pose.compression_opts == 9 and pose.shuffle
        assert list(pose.dims[0].items()) == [] and pose.dims[0].label == "time"
        assert "REFERENCE_LIST" not in dataset["data/demo_0/time"].attrs

    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(output_path)
    try:
        assert dataset_file_handler.get_format_version() == 1
        loaded_episode = dataset_file_handler.load_episode("demo_0", device="cpu")
        torch.testing.assert_close(loaded_episode.data["root_pose"], decoded[:, [0, 1, 2, 4, 5, 6, 3]], rtol=0, atol=0)
        for alias in ("a_pose_alias", "virtual_pose_alias"):
            torch.testing.assert_close(loaded_episode.data[alias], decoded, rtol=0, atol=0)
    finally:
        dataset_file_handler.close()


def test_failed_write_rolls_back_and_auto_ids_skip_taken(tmp_path: Path) -> None:
    path = str(tmp_path / "episodes.hdf5")
    handler = HDF5DatasetFileHandler()
    handler.create(path)
    with h5py.File(path, "r+") as dataset:
        dataset["data"].attrs.create("total", 0, dtype="int8")
    episode = EpisodeData()
    episode.data = {"actions": torch.zeros(65, 1), "obs": torch.zeros(65, dtype=torch.bfloat16)}
    with pytest.raises(TypeError, match="BFloat16"):
        handler.write_episode(episode)
    assert list(handler.get_episode_names()) == []
    assert handler.get_num_episodes() == 0
    episode.data["obs"] = torch.zeros(65)
    handler.write_episode(episode)
    handler.write_episode(episode, demo_id=2)
    assert handler.get_num_episodes() == 2
    with pytest.raises(ValueError):
        handler.write_episode(episode, demo_id=2)
    handler.close()
    handler.open(path, "r+")
    handler.write_episode(episode)
    assert sorted(handler.get_episode_names()) == ["demo_0", "demo_2", "demo_3"]
    assert handler.get_num_episodes() == 3
    handler.close()
    with h5py.File(path) as dataset:
        assert dataset["data"].attrs["total"] == 195


@pytest.mark.parametrize("device", test_devices())
def test_write_and_load_episode(tmp_path, device):
    """Round-trip episode data and metadata, then play every action through exhaustion."""
    dataset_file_path = str(tmp_path / "episodes.hdf5")
    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.create(dataset_file_path, "test_env_name")

    test_episode = EpisodeData()
    assert test_episode.is_empty()
    assert test_episode.get_next_action() is None
    test_episode.seed = 0
    test_episode.success = True
    test_episode.data = {
        "initial_state": torch.tensor([[1, 2, 3]], device=device),
        "actions": torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device),
        "states": {"robot": torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=device)},
        "obs": {"policy": {"term1": torch.arange(1, 16, device=device).reshape(3, 5)}},
    }
    assert not test_episode.is_empty()
    # Reading an absent action must not advance the cursor before data becomes available.
    assert torch.equal(test_episode.get_next_action(), test_episode.data["actions"][0])
    assert test_episode.get_action(-4) is None
    assert test_episode.get_state(-4) is None

    dataset_file_handler.write_episode(test_episode)
    dataset_file_handler.close()
    dataset_file_handler.open(dataset_file_path)
    loaded_episode = dataset_file_handler.load_episode("demo_0", device=device)
    assert loaded_episode.env_id == "test_env_name"
    assert loaded_episode.seed == test_episode.seed
    assert loaded_episode.success == test_episode.success

    assert torch.equal(loaded_episode.get_initial_state(), test_episode.data["initial_state"])

    assert torch.equal(loaded_episode.data["obs"]["policy"]["term1"], test_episode.data["obs"]["policy"]["term1"])

    for action in test_episode.data["actions"]:
        assert torch.equal(loaded_episode.get_next_action(), action)
    assert loaded_episode.get_next_action() is None

    dataset_file_handler.close()


def _probe_without_pipe_wait(tmp_path):
    """TEMP: the committed test without its pipe wait, as on main before the fix."""
    dataset_file_path = str(tmp_path / "dataset.hdf5")
    dataset_file_handler = HDF5DatasetFileHandler()
    children = []
    try:
        for open_file in (dataset_file_handler.create, lambda path: dataset_file_handler.open(path, mode="r+")):
            open_file(dataset_file_path)
            children.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], close_fds=False))
            dataset_file_handler.close()
            with h5py.File(dataset_file_path, "r+"):
                pass
    finally:
        for child in children:
            child.kill()
            child.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file lock probe")
def test_zz_fix_probe(tmp_path):
    """TEMP (NVBug 7146725, do not merge): call the committed test and the same test without its pipe wait in
    alternation for 60 s, and count calls whose reopen fails with BlockingIOError."""
    import shutil
    import time
    import warnings

    arms = {"committed-test": test_child_process_does_not_keep_closed_file_locked, "no-wait": _probe_without_pipe_wait}
    names = list(arms)
    stats = {name: {"calls": 0, "eagain": 0} for name in names}
    deadline = time.monotonic() + float(os.environ.get("LOCK_PROBE_SECONDS", "60"))
    i = 0
    while time.monotonic() < deadline:
        name = names[i % len(names)]
        run_dir = tmp_path / str(i)
        run_dir.mkdir()
        i += 1
        try:
            arms[name](run_dir)
        except BlockingIOError:
            stats[name]["eagain"] += 1
        stats[name]["calls"] += 1
        shutil.rmtree(run_dir)
    warnings.warn(f"FIXPROBE {json.dumps({'parent': os.getpid(), **stats})}")
