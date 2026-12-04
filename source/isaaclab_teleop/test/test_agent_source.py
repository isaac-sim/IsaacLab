# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An external agent driving one environment row over the source's real socket."""

import json
import socket
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from isaaclab_teleop.agent_client import AgentClient, AgentError, decode_message, encode_message, read_message
from isaaclab_teleop.agent_source import AgentSource
from isaaclab_teleop.agent_source_cfg import AgentSourceCfg
from isaaclab_teleop.source import PlaybackStopped

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_ROW = 1


class _Env:
    """The step, reset, and observation state a source reads from the environment."""

    num_envs, device, step_dt = 2, "cpu", 0.02

    def __init__(self):
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(2, dtype=torch.long)
        self.reward_buf = torch.zeros(2)
        self.reset_terminated = torch.zeros(2, dtype=torch.bool)
        self.reset_time_outs = torch.zeros(2, dtype=torch.bool)
        self.success = torch.zeros(2, dtype=torch.bool)
        self.succeed_at = None
        self.obs_buf = {
            "policy": torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
            "agent": {"pose": torch.tensor([[1.0] * 7, [2.0] * 7])},
            "critic": torch.zeros(2, 1),
        }
        self.observation_manager = SimpleNamespace(
            active_terms={"policy": ["joints", "command"], "agent": ["pose"], "critic": ["value"]},
            group_obs_term_dim={"policy": [(2,), (1,)], "agent": [(7,)], "critic": [(1,)]},
            group_obs_concatenate={"policy": True, "agent": False, "critic": True},
        )
        self.termination_manager = SimpleNamespace(
            active_terms=["success", "time_out"],
            get_term=lambda name: self.success if name == "success" else self.reset_time_outs,
        )

    def step(self, sample, source):
        """Advance one control step, resetting the row as the RL environment orders it."""
        self.common_step_counter += 1
        self.episode_length_buf += 1
        self.reward_buf[:] = 0.5
        succeeded = self.succeed_at == int(self.episode_length_buf[_ROW])
        self.success[_ROW] = succeeded
        self.reset_terminated[_ROW] = succeeded or sample.reset
        if succeeded or sample.reset:
            source.reset(torch.tensor([_ROW]))
            self.episode_length_buf[_ROW] = 0


def _source(**options):
    env = _Env()
    cfg = AgentSourceCfg(
        action_dim=2, action_description="x, y", port=0, observation_groups=["policy", "agent"], **options
    )
    source = AgentSource(cfg, env, env_ids=[_ROW])
    source.start()
    return env, source


def _run(env, source, script, *, step_delay_s=0.0, connect=True, max_steps=None):
    """Step the environment while ``script`` drives the source from an agent's thread.

    The script receives a connected client, which then stops playback, or with
    ``connect=False`` the source's address to manage its own connections.
    Playback ends when the agent stops it or after ``max_steps``.
    """
    samples, outcome = [], {}

    def agent():
        try:
            if not connect:
                outcome["value"] = script(source.address)
                return
            with AgentClient(port=source.address[1], timeout_s=10.0) as client:
                outcome["value"] = script(client)
                client.stop()
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target=agent, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20.0
    try:
        while time.monotonic() < deadline and "error" not in outcome and len(samples) != max_steps:
            sample = source.advance()
            samples.append(sample)
            env.step(sample, source)
            time.sleep(step_delay_s)
    except PlaybackStopped:
        pass
    finally:
        source.close()
    thread.join(5.0)
    if "error" in outcome:
        raise outcome["error"]
    return samples, outcome["value"]


def test_waiting_source_steps_only_under_agent_command():
    """The environment advances exactly the commanded steps, however long the agent deliberates."""
    env, source = _source(wait_for_agent=True)

    def script(agent):
        info = agent.describe()
        time.sleep(0.2)
        before = agent.observe(["agent"])
        acted = agent.act([1.0, 2.0], steps=3, observe=["policy"])
        released = agent.release(steps=2)
        return info, before, acted, released

    samples, (info, before, acted, released) = _run(env, source, script)

    assert [sample.active for sample in samples] == [True, True, True, False, False]
    torch.testing.assert_close(samples[0].actions, torch.tensor([[1.0, 2.0]]))
    assert info["action"] == {"dim": 2, "description": "x, y"} and info["wait_for_agent"]
    assert info["observation_groups"]["agent"] == {"concatenated": False, "terms": [{"name": "pose", "shape": [7]}]}
    assert set(before) == {"agent/pose"}
    np.testing.assert_array_equal(before["agent/pose"], np.full(7, 2.0, dtype=np.float32))
    assert (acted["applied_steps"], acted["reward"], acted["step"], acted["reset"]) == (3, 1.5, 3, False)
    np.testing.assert_array_equal(acted["observations"]["policy"], np.array([3.0, 4.0, 5.0], dtype=np.float32))
    assert (released["applied_steps"], released["step"]) == (2, 5)


def test_real_time_source_never_waits_and_holds_a_command_until_replaced():
    """Steps without a command go to the policy; a held command lasts until the agent replaces it."""
    env, source = _source(wait_for_agent=False)
    assert not source.advance().active

    def script(agent):
        agent.act([1.0, 2.0], steps=None, wait=False)
        start = agent.status()["step"]
        while agent.status()["step"] < start + 3:
            time.sleep(0.005)
        return agent.act([3.0, 4.0], steps=2)

    samples, replaced = _run(env, source, script, step_delay_s=0.002)

    runs = []
    for sample in samples:
        label = tuple(sample.actions.flatten().tolist()) if sample.active else None
        if not runs or runs[-1][0] != label:
            runs.append([label, 0])
        runs[-1][1] += 1
    assert [label for label, _ in runs[:3]] == [None, (1.0, 2.0), (3.0, 4.0)]
    assert runs[1][1] >= 3 and runs[2][1] == 2
    assert replaced["applied_steps"] == 2 and not replaced["reset"]


def test_episode_end_cuts_a_command_short_and_reports_the_task_outcome():
    """Task terminations and agent resets both pass through the environment's reset and reach the agent."""
    env, source = _source(wait_for_agent=True)
    env.succeed_at = 2

    def script(agent):
        cut = agent.act([1.0, 2.0], steps=10)
        return cut, agent.reset()

    samples, (cut, requested) = _run(env, source, script)

    assert [sample.reset for sample in samples] == [False, False, True]
    assert (cut["reset"], cut["applied_steps"], cut["episodes"], cut["episode_step"]) == (True, 2, 1, 0)
    assert cut["last_episode"] == {
        "index": 0,
        "length": 2,
        "terminated": True,
        "time_out": False,
        "terms": {"success": True, "time_out": False},
    }
    assert requested["reset"] and requested["last_episode"]["index"] == 1
    assert requested["last_episode"]["terms"] == {"success": False, "time_out": False}


def test_playback_ending_mid_command_answers_the_waiting_agent():
    """An agent blocked on a command learns that playback ended, as when a demo count is reached."""
    env, source = _source(wait_for_agent=True)

    def script(address):
        with AgentClient(port=address[1], timeout_s=10.0) as agent:
            return agent.act([1.0, 2.0], steps=10)

    samples, interrupted = _run(env, source, script, connect=False, max_steps=2)

    assert len(samples) == 2
    assert (interrupted["stopped"], interrupted["applied_steps"], interrupted["reset"]) == (True, 2, False)

    # A command that completes on playback's last step still reports that playback ended.
    env, source = _source(wait_for_agent=True)
    env.succeed_at = 2
    _, finished = _run(env, source, script, connect=False, max_steps=2)
    assert (finished["stopped"], finished["applied_steps"], finished["reset"]) == (True, 2, True)


def test_simulator_started_by_its_agent_ends_playback_when_the_agent_disconnects():
    """A launcher that dies without stopping playback must not leave a simulator waiting forever."""
    env, source = _source(wait_for_agent=True, wait_timeout_s=5.0, stop_on_disconnect=True)

    def script(address):
        with AgentClient(port=address[1], timeout_s=10.0) as agent:
            return agent.act([1.0, 2.0], steps=2)

    samples, acted = _run(env, source, script, connect=False)

    assert len(samples) == 2 and acted["applied_steps"] == 2


def test_rejected_requests_never_reach_the_controller():
    """A bad request gets an error and leaves the connection, and the next valid command, intact."""
    env, source = _source(wait_for_agent=True)

    def script(agent):
        for request, message in [
            (lambda: agent.act([1.0]), r"expected \(2,\)"),
            (lambda: agent.act([float("nan"), 0.0]), "finite"),
            (lambda: agent.act([1.0, 2.0], steps=None), "wait=false"),
            (lambda: agent.act([1.0, 2.0], steps=0), "positive integer"),
            (lambda: agent.observe(["critic"]), "not exposed"),
            (lambda: agent._request({"op": "fly"}), "Unknown operation"),
        ]:
            with pytest.raises(AgentError, match=message):
                request()
        return agent.act([5.0, 6.0])

    samples, accepted = _run(env, source, script)

    assert len(samples) == 1 and accepted["applied_steps"] == 1
    torch.testing.assert_close(samples[0].actions, torch.tensor([[5.0, 6.0]]))


def test_malformed_peer_is_disconnected_and_the_next_agent_is_served():
    """Array payloads are raw numeric bytes: a peer cannot make the simulator construct objects."""
    env, source = _source(wait_for_agent=True)
    body = json.dumps({"op": "act", "arrays": [{"name": "actions", "dtype": "|O8", "shape": [1]}]}).encode()

    def script(address):
        with socket.create_connection(address, timeout=5.0) as peer:
            peer.sendall(struct.pack(">I", len(body)) + body + b"\0" * 8)
            reply, _ = read_message(peer)
            closed = peer.recv(1) == b""
        with AgentClient(port=address[1], timeout_s=10.0) as successor:
            accepted = successor.act([1.0, 2.0])
            successor.stop()
        return reply, closed, accepted

    samples, (reply, closed, accepted) = _run(env, source, script, connect=False)

    assert not reply["ok"] and "unsupported dtype" in reply["error"] and closed
    assert len(samples) == 1 and accepted["applied_steps"] == 1


def test_wire_format_is_length_prefixed_json_followed_by_little_endian_arrays():
    """Clients in other environments implement this layout without importing Isaac Lab."""
    message = encode_message({"op": "act"}, {"actions": np.array([1.0, 2.0], dtype=">f4"), "flag": np.bool_(True)})
    (size,) = struct.unpack_from(">I", message)
    assert json.loads(message[4 : 4 + size]) == {
        "op": "act",
        "arrays": [
            {"name": "actions", "dtype": "<f4", "shape": [2]},
            {"name": "flag", "dtype": "|b1", "shape": []},
        ],
    }
    assert message[4 + size :] == np.array([1.0, 2.0], dtype="<f4").tobytes() + b"\x01"

    assert decode_message(message[:-1]) is None
    header, arrays, consumed = decode_message(message + b"next")
    assert header == {"op": "act"} and consumed == len(message)
    np.testing.assert_array_equal(arrays["actions"], np.array([1.0, 2.0], dtype=np.float32))
    assert arrays["flag"].shape == () and bool(arrays["flag"])
