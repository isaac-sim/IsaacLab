# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""External agent input for task-owned action terms."""

from __future__ import annotations

import logging
import select
import socket
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from isaaclab.utils import validate

from .agent_client import PROTOCOL_VERSION, decode_message, encode_message
from .source import PlaybackStopped, TeleopSample, TeleopSource

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .agent_source_cfg import AgentSourceCfg

logger = logging.getLogger(__name__)

_WAIT_SLICE_S = 0.05
"""Interval at which a waiting source rechecks its deadline and interrupts."""

_SEND_TIMEOUT_S = 10.0
"""Longest a reply may block the control step before the agent is disconnected."""


@dataclass
class _Command:
    """One agent request that spans control steps."""

    actions: torch.Tensor | None
    """Row actions to apply, or None to yield the action terms to the policy."""
    remaining: int | None
    """Control steps left; None holds the command until it is replaced."""
    reset: bool
    wait: bool
    """Whether the reply is deferred until the command completes."""
    observe: list[str] | bool
    applied: int = 0
    reward: float = 0.0


class AgentSource(TeleopSource):
    """Serve one environment row to an external agent at control-step boundaries.

    All socket work happens inside :meth:`advance` on the simulation thread, so
    the agent reads only completed steps and its commands never race physics.
    One agent connects at a time. Its requests are answered in order; a command
    sent with ``wait`` is answered once its steps have been applied or the
    episode has ended, and later requests queue behind it. A ``stop`` request
    ends playback as :class:`~isaaclab_teleop.source.PlaybackStopped`.
    """

    def __init__(self, cfg: AgentSourceCfg, env: ManagerBasedRLEnv, *, env_ids: list[int]) -> None:
        validate(cfg)
        if len(env_ids) != 1:
            raise ValueError("AgentSource controls exactly one environment row.")
        if type(env_ids[0]) is not int or not 0 <= env_ids[0] < env.num_envs:
            raise ValueError("AgentSource requires a valid environment index.")
        self.cfg = cfg
        self.action_dim = cfg.action_dim
        self._env = env
        self._env_id = env_ids[0]
        self._server: socket.socket | None = None
        self._connection: socket.socket | None = None
        self._buffer = bytearray()
        self._command: _Command | None = None
        self._applied = False
        self._episode_ended = False
        self._last_episode: dict[str, Any] | None = None
        self._episodes = 0
        self._stopping = False
        self._closed = False

    @property
    def address(self) -> tuple[str, int]:
        """Address the source listens on, with the port resolved after :meth:`start`."""
        if self._server is None:
            return self.cfg.host, self.cfg.port
        return self._server.getsockname()[:2]

    def start(self) -> None:
        """Open the listening socket once the playback owner has retained this source."""
        if self._closed or self._server is not None:
            raise RuntimeError("AgentSource.start() requires a new source.")
        missing = set(self.cfg.observation_groups or ()) - set(self._env.observation_manager.active_terms)
        if missing:
            raise ValueError(f"AgentSourceCfg.observation_groups names unknown groups {sorted(missing)}.")
        server = socket.socket(socket.AF_INET6 if ":" in self.cfg.host else socket.AF_INET, socket.SOCK_STREAM)
        try:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((self.cfg.host, self.cfg.port))
            server.listen(1)
            server.setblocking(False)
        except BaseException:
            server.close()
            raise
        self._server = server
        host, port = self.address
        mode = "waits for its agent" if self.cfg.wait_for_agent else "runs in real time"
        logger.info("Agent source for environment %d listens on %s:%d and %s.", self._env_id, host, port, mode)

    def advance(self) -> TeleopSample:
        """Answer the agent at this step boundary and return its command for the next step."""
        if self._closed:
            raise RuntimeError("AgentSource is closed.")
        if self._server is None:
            raise RuntimeError("AgentSource.start() must be called before polling input.")
        self._complete_step()
        self._drain()
        started = time.monotonic()
        while not self._deferred():
            blocking = self.cfg.wait_for_agent and self._command is None
            if self._poll(_WAIT_SLICE_S if blocking else 0.0):
                continue
            if not blocking:
                break
            timeout = self.cfg.wait_timeout_s
            if timeout is not None and time.monotonic() - started > timeout:
                raise TimeoutError(f"The agent sent no command within {timeout} s.")
        command = self._command
        if command is None:
            return TeleopSample(active=False)
        self._applied = True
        if command.reset:
            return TeleopSample(reset=True)
        return TeleopSample(actions=command.actions, active=command.actions is not None)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Record how the controlled row's episode ended; its command ends with it."""
        if self._closed or (env_ids is not None and self._env_id not in env_ids):
            return
        self._episode_ended = True
        length = int(self._env.episode_length_buf[self._env_id])
        if length == 0:
            # A reset before the first step ends no episode.
            return
        terminations = self._env.termination_manager
        self._episodes += 1
        self._last_episode = {
            "index": self._episodes - 1,
            "length": length,
            "terminated": bool(self._env.reset_terminated[self._env_id]),
            "time_out": bool(self._env.reset_time_outs[self._env_id]),
            "terms": {name: bool(terminations.get_term(name)[self._env_id]) for name in terminations.active_terms},
        }

    def close(self) -> None:
        """Answer a command still in flight, then disconnect the agent and stop listening."""
        if self._closed:
            return
        self._stopping = True
        try:
            if self._connection is not None:
                self._complete_step()
                if self._deferred():
                    command = self._command
                    self._send(
                        {"applied_steps": command.applied, "reward": command.reward, "reset": False, "stopped": True}
                    )
        finally:
            for endpoint in (self._connection, self._server):
                if endpoint is not None:
                    endpoint.close()
            self._connection = self._server = None
            self._command = None
            self._closed = True

    """
    Step bookkeeping.
    """

    def _deferred(self) -> bool:
        """Whether a command's reply is pending, which holds later requests back."""
        return self._command is not None and self._command.wait

    def _complete_step(self) -> None:
        """Account for the step that ran since the previous poll."""
        command = self._command
        if command is not None and self._applied:
            command.applied += 1
            command.reward += float(self._env.reward_buf[self._env_id])
            if command.remaining is not None:
                command.remaining -= 1
        self._applied = False
        ended, self._episode_ended = self._episode_ended, False
        if command is None or not (ended or command.remaining == 0):
            return
        self._command = None
        if command.wait:
            reply = {
                "applied_steps": command.applied,
                "reward": command.reward,
                "reset": ended,
                "stopped": self._stopping,
            }
            self._send(reply, self._observations(command.observe) if command.observe else None)

    def _state(self) -> dict[str, Any]:
        """Counters sent with every reply; an episode can end between two commands."""
        return {
            "step": int(self._env.common_step_counter),
            "episode_step": int(self._env.episode_length_buf[self._env_id]),
            "episodes": self._episodes,
            "last_episode": self._last_episode,
        }

    """
    Connection.
    """

    def _poll(self, timeout: float) -> bool:
        """Accept an agent or read its requests; return whether anything arrived."""
        endpoint = self._connection if self._connection is not None else self._server
        ready, _, _ = select.select([endpoint], [], [], timeout)
        if not ready:
            return False
        if self._connection is None:
            try:
                connection, peer = self._server.accept()
            except OSError:
                return False
            connection.setblocking(False)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._connection = connection
            self._buffer.clear()
            logger.info("Agent connected from %s:%d.", *peer[:2])
            return True
        try:
            chunk = self._connection.recv(1 << 16)
        except BlockingIOError:
            return False
        except OSError as error:
            self._drop(f"receive failed: {error}")
            return True
        if not chunk:
            self._drop("the agent disconnected")
            return True
        self._buffer += chunk
        self._drain()
        return True

    def _drain(self) -> None:
        """Handle buffered requests in order until one defers its reply."""
        while self._connection is not None and not self._deferred():
            try:
                message = decode_message(self._buffer)
            except ValueError as error:
                self._send({"ok": False, "error": str(error)})
                self._drop("it sent a malformed request")
                return
            if message is None:
                return
            header, arrays, consumed = message
            del self._buffer[:consumed]
            self._handle(header, arrays)

    def _send(self, reply: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> None:
        if self._connection is None:
            return
        try:
            self._connection.settimeout(_SEND_TIMEOUT_S)
            self._connection.sendall(encode_message({"ok": True, **reply, **self._state()}, arrays))
            self._connection.setblocking(False)
        except OSError as error:
            self._drop(f"send failed: {error}")

    def _drop(self, reason: str) -> None:
        """Disconnect the agent and return its action terms to the policy."""
        logger.info("Agent connection closed: %s.", reason)
        if self._connection is not None:
            self._connection.close()
        self._connection = None
        self._buffer.clear()
        self._command = None
        if self.cfg.stop_on_disconnect and not self._stopping:
            raise PlaybackStopped(f"The agent connection closed: {reason}.")

    """
    Requests.
    """

    def _handle(self, header: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        operation = header.get("op")
        try:
            if operation == "describe":
                self._send(self._describe())
            elif operation == "status":
                self._send({})
            elif operation == "observe":
                self._send({}, self._observations(header.get("groups")))
            elif operation in ("act", "release", "reset"):
                self._command = self._parse_command(operation, header, arrays)
                if not self._command.wait:
                    self._send({})
            elif operation == "stop":
                self._send({})
                raise PlaybackStopped("The agent ended playback.")
            else:
                raise ValueError(f"Unknown operation {operation!r}.")
        except (TypeError, ValueError) as error:
            self._send({"ok": False, "error": str(error)})

    def _parse_command(self, operation: str, header: dict[str, Any], arrays: dict[str, np.ndarray]) -> _Command:
        steps = 1 if operation == "reset" else header.get("steps", 1)
        wait = header.get("wait", True)
        observe = header.get("observe", False)
        if steps is not None and (type(steps) is not int or steps < 1):
            raise ValueError("'steps' must be a positive integer, or null to hold the command.")
        if type(wait) is not bool:
            raise ValueError("'wait' must be a boolean.")
        if steps is None and wait:
            raise ValueError("A held command never completes; send it with wait=false.")
        if not isinstance(observe, bool):
            self._exposed(observe)
        actions = None
        if operation == "act":
            if "actions" not in arrays:
                raise ValueError("'act' requires an 'actions' array.")
            values = np.asarray(arrays["actions"], dtype=np.float32)
            if values.shape not in ((self.action_dim,), (1, self.action_dim)):
                raise ValueError(f"Actions have shape {values.shape}; expected ({self.action_dim},).")
            if not np.isfinite(values).all():
                raise ValueError("Actions must be finite.")
            actions = torch.tensor(values.reshape(1, self.action_dim), device=self._env.device)
        return _Command(actions=actions, remaining=steps, reset=operation == "reset", wait=wait, observe=observe)

    def _exposed(self, groups: Any = None) -> list[str]:
        """Resolve a request's group selection against the groups the agent may read."""
        exposed = self.cfg.observation_groups or list(self._env.observation_manager.active_terms)
        if groups is None or groups is True:
            return list(exposed)
        if not isinstance(groups, list) or any(not isinstance(name, str) for name in groups):
            raise ValueError("Observation groups must be a list of group names.")
        hidden = [name for name in groups if name not in exposed]
        if hidden:
            raise ValueError(f"Observation groups {hidden} are not exposed; available: {list(exposed)}.")
        return groups

    def _observations(self, groups: Any = None) -> dict[str, np.ndarray]:
        """Copy the controlled row of the latest computed observations."""
        observations = getattr(self._env, "obs_buf", None)
        if not observations:
            raise ValueError("The environment has not computed observations yet.")
        arrays = {}
        for group in self._exposed(groups):
            value = observations[group]
            terms = (
                {f"{group}/{name}": term for name, term in value.items()} if isinstance(value, dict) else {group: value}
            )
            for name, term in terms.items():
                arrays[name] = term[self._env_id].detach().cpu().numpy()
        return arrays

    def _describe(self) -> dict[str, Any]:
        manager = self._env.observation_manager
        groups = {
            group: {
                "concatenated": bool(manager.group_obs_concatenate[group]),
                "terms": [
                    {"name": name, "shape": list(shape)}
                    for name, shape in zip(manager.active_terms[group], manager.group_obs_term_dim[group])
                ],
            }
            for group in self._exposed()
        }
        return {
            "protocol": PROTOCOL_VERSION,
            "action": {"dim": self.action_dim, "description": self.cfg.action_description},
            "observation_groups": groups,
            "terminations": list(self._env.termination_manager.active_terms),
            "step_dt": float(self._env.step_dt),
            "wait_for_agent": self.cfg.wait_for_agent,
            "env_id": self._env_id,
        }
