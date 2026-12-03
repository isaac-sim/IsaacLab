# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
import json
import os
import subprocess
import sys
import time

import h5py
import pytest
import torch

from isaaclab.test.utils import test_devices
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler

pytestmark = [pytest.mark.unit, pytest.mark.windows_ci]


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

    dataset_file_handler = HDF5DatasetFileHandler()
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


def _describe_lock_holders(path: str) -> str:
    """Describe the locks on ``path`` and the processes that have it open, from Linux ``/proc``.

    Args:
        path: File to inspect.

    Returns:
        The matching ``/proc/locks`` lines (lock type and owner pid) and ``pid command`` of each process with the
        file open.
    """
    path = os.path.realpath(path)
    stat = os.stat(path)
    inode = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
    with open("/proc/locks", encoding="utf-8") as locks:
        held = [line.strip() for line in locks if inode in line.split()]
    holders = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if any(os.readlink(f"/proc/{pid}/fd/{fd}") == path for fd in os.listdir(f"/proc/{pid}/fd")):
                with open(f"/proc/{pid}/cmdline", "rb") as cmdline:
                    command = cmdline.read().replace(b"\0", b" ").decode(errors="replace").strip()
                holders.append(f"{pid} {command}")
        except OSError:
            continue
    return f"locks {held}, open by {holders}"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file locks are inherited by child processes")
def test_child_process_does_not_keep_closed_file_locked(tmp_path):
    """A child process started while a file is open must not keep its lock once the file is closed."""
    dataset_file_path = str(tmp_path / "dataset.hdf5")
    dataset_file_handler = HDF5DatasetFileHandler()
    children = []
    try:
        steps = (("create", dataset_file_handler.create), ("open", lambda p: dataset_file_handler.open(p, mode="r+")))
        for step, open_file in steps:
            open_file(dataset_file_path)
            # close_fds=False passes on every inheritable descriptor, as native process launchers do
            children.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], close_fds=False))
            dataset_file_handler.close()
            # reopening for writing needs the exclusive lock the child would still hold
            try:
                with h5py.File(dataset_file_path, "r+"):
                    pass
            except BlockingIOError:
                # This has failed rarely in CI without reproducing locally: name the lock holder.
                holders = _describe_lock_holders(dataset_file_path)
                time.sleep(0.1)
                try:
                    with h5py.File(dataset_file_path, "r+"):
                        retry = "reopened 0.1 s later"
                except BlockingIOError:
                    retry = "still locked 0.1 s later"
                children_pids = [child.pid for child in children]
                pytest.fail(f"Reopening after {step} was blocked: {holders}; test children {children_pids}; {retry}")
    finally:
        for child in children:
            child.kill()
            child.wait()


def test_convert_dataset_to_xyzw_updates_format_version(tmp_path):
    """Converted datasets should load their XYZW quaternions without converting them again."""
    input_path = str(tmp_path / "legacy.hdf5")
    output_path = str(tmp_path / "converted.hdf5")
    with h5py.File(input_path, "w") as dataset:
        dataset.attrs["format_version"] = 0
        data = dataset.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "test_env_name"})
        episode = data.create_group("demo_0")
        episode.create_dataset("root_pose", data=[[1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]])

    HDF5DatasetFileHandler.convert_dataset_to_xyzw(input_path, output_path)

    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(output_path)
    try:
        assert dataset_file_handler.get_format_version() == 1
        loaded_episode = dataset_file_handler.load_episode("demo_0", device="cpu")
        torch.testing.assert_close(
            loaded_episode.data["root_pose"], torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
        )
    finally:
        dataset_file_handler.close()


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
        "obs": {"policy": {"term1": torch.arange(1, 16, device=device).reshape(3, 5)}},
    }
    assert not test_episode.is_empty()
    # Reading an absent action must not advance the cursor before data becomes available.
    assert torch.equal(test_episode.get_next_action(), test_episode.data["actions"][0])

    # write the episode to the dataset
    dataset_file_handler.write_episode(test_episode)
    dataset_file_handler.flush()

    assert dataset_file_handler.get_num_episodes() == 1

    # write the episode again to test writing 2nd episode
    dataset_file_handler.write_episode(test_episode)
    dataset_file_handler.flush()

    assert dataset_file_handler.get_num_episodes() == 2

    # close the dataset file to prepare for testing the load function
    dataset_file_handler.close()

    # load the episode from the dataset
    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(dataset_file_path)

    assert dataset_file_handler.get_env_name() == "test_env_name"

    loaded_episode_names = dataset_file_handler.get_episode_names()
    assert len(list(loaded_episode_names)) == 2

    for episode_name in loaded_episode_names:
        loaded_episode = dataset_file_handler.load_episode(episode_name, device=device)
        assert loaded_episode.env_id == "test_env_name"
        assert loaded_episode.seed == test_episode.seed
        assert loaded_episode.success == test_episode.success

        assert torch.equal(loaded_episode.get_initial_state(), test_episode.data["initial_state"])

        assert torch.equal(loaded_episode.data["obs"]["policy"]["term1"], test_episode.data["obs"]["policy"]["term1"])

        for action in test_episode.data["actions"]:
            assert torch.equal(loaded_episode.get_next_action(), action)
        assert loaded_episode.get_next_action() is None

    dataset_file_handler.close()


# TEMP (NVBug 7146725 flake repro, do not merge): which part of the close-then-reopen step the lock needs.
def _probe_try_lock(path: str, plain: bool) -> bool:
    """Whether the exclusive lock on ``path`` can be taken now, the way the reopen takes it."""
    import fcntl

    if plain:
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(fd)
    try:
        with h5py.File(path, "r+"):
            return True
    except BlockingIOError:
        return False


def _probe_inode_locks(path: str) -> list[str]:
    st = os.stat(path)
    inode = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    with open("/proc/locks", encoding="utf-8") as locks:
        return [line.strip() for line in locks if inode in line.split()]


def _probe_has_fd(pid: int, path: str) -> bool:
    try:
        return any(os.readlink(f"/proc/{pid}/fd/{fd}") == path for fd in os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return False


@pytest.mark.skipif(sys.platform == "win32", reason="Linux /proc and flock probe")
def test_zz_lock_race_probe(tmp_path):
    """TEMP (NVBug 7146725, do not merge): EAGAIN rate of the reopen after close, per variant, for 40 s."""
    import fcntl
    import warnings

    code = "import time; print('ready', flush=True); time.sleep(60)"
    arms = ("as-test", "child-ready", "child-before-open", "no-child", "plain-flock")
    stats = {arm: {"n": 0, "eagain": 0, "unlock_us": [], "locks": [], "child_has_fd": []} for arm in arms}
    deadline = time.monotonic() + float(os.environ.get("LOCK_PROBE_SECONDS", "40"))
    i = 0
    while time.monotonic() < deadline:
        arm = arms[i % len(arms)]
        i += 1
        path = os.path.realpath(str(tmp_path / f"p{i}.hdf5"))
        child = None
        if arm == "child-before-open":
            child = subprocess.Popen([sys.executable, "-c", code], close_fds=False, stdout=subprocess.PIPE)
        if arm == "plain-flock":
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            handler = HDF5DatasetFileHandler()
            handler.create(path, "probe")
        if arm == "as-test":
            child = subprocess.Popen([sys.executable, "-c", code], close_fds=False)
        elif arm == "child-ready":
            child = subprocess.Popen([sys.executable, "-c", code], close_fds=False, stdout=subprocess.PIPE)
            child.stdout.readline()
        if arm == "plain-flock":
            os.close(fd)
        else:
            handler.close()
        t0 = time.perf_counter_ns()
        if not _probe_try_lock(path, arm == "plain-flock"):
            locks = _probe_inode_locks(path)
            child_has_fd = child is not None and _probe_has_fd(child.pid, path)
            while not _probe_try_lock(path, arm == "plain-flock") and time.perf_counter_ns() - t0 < 1e9:
                pass
            stats[arm]["eagain"] += 1
            stats[arm]["unlock_us"].append(round((time.perf_counter_ns() - t0) / 1000))
            stats[arm]["locks"].append(locks)
            stats[arm]["child_has_fd"].append(child_has_fd)
        stats[arm]["n"] += 1
        if child is not None:
            child.kill()
            child.wait()
            if child.stdout is not None:
                child.stdout.close()
        os.remove(path)
    warnings.warn(f"LOCKPROBE {json.dumps(stats)}")
