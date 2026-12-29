# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Functions that run a compiled MDP on scene data. The environment steps and resets the scene itself.

Each function runs its launches eagerly. To replay them as CUDA graphs, bind fixed buffers with
:class:`~.capture.CapturedMDP`.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
import warp as wp

from isaaclab.utils.warp import ProxyArray

from .compiled import MDP, MDPState, Transition
from .config import FieldSelector, steps, term_state
from .eager import call_init
from .plan import Call, TermOp
from .rng import SCENE_STREAM


def startup(mdp: MDP, state: MDPState, commit: Callable[[frozenset[FieldSelector]], None] | None = None) -> None:
    """Run the ``init`` hooks of the terms, then the startup events, once, in every world, then ``commit`` their
    :attr:`~.compiled.MDP.startup_writes` of every world to the scene, then the ``init`` hooks that run after them."""
    for op in mdp.term_ops:
        if op.init is not None and not op.init_after_startup:
            call_init(mdp, op, state, op.init)

    mask = ProxyArray(wp.ones(mdp.num_worlds, dtype=wp.bool, device=mdp.device))
    call = Call(state, mask=mask)
    for launch in mdp.launches.startup:
        launch(call)
    if commit is not None:
        commit(mdp.startup_writes)

    for op in mdp.term_ops:
        if op.init is not None and op.init_after_startup:
            call_init(mdp, op, state, op.init)


def process_actions(mdp: MDP, state: MDPState, actions: ProxyArray) -> None:
    """Store the actions, shape ``(num_worlds, action_dim)``, and apply those that apply once per control step, see
    :class:`~.config.ActionRate`. Call it once per control step, before :func:`apply_actions`. Without such actions it
    does nothing, and :func:`apply_actions` stores the actions."""
    call = Call(state, actions=actions)
    for launch in mdp.launches.process_actions:
        launch(call)


def actions_capturable(mdp: MDP) -> bool:
    """Return whether a CUDA graph can capture :func:`process_actions` and :func:`apply_actions`, which run with the
    physics: whether no action term runs on the host."""
    launches = mdp.launches
    return all(launch.capturable for launch in (*launches.process_actions, *launches.apply_actions))


def apply_actions(mdp: MDP, state: MDPState, actions: ProxyArray) -> None:
    """Write the actions that apply before every physics step to their target fields; call it before each."""
    call = Call(state, actions=actions)
    for launch in mdp.launches.apply_actions:
        launch(call)


def evaluate(mdp: MDP, state: MDPState, transition: Transition) -> None:
    """Compute terminations and rewards, resample due commands, and run due interval events. With final observations,
    also observe the worlds that ended, into :attr:`~.compiled.Transition.final_observations`."""
    call = Call(state, transition=transition, observations=transition.observations)
    for launch in mdp.launches.evaluate:
        launch(call)


def reset(
    mdp: MDP, state: MDPState, mask: ProxyArray, commit: Callable[[frozenset[FieldSelector]], None] | None = None
) -> None:
    """Reset the masked worlds: restart their random streams and timers, run reset events, resample commands, then
    reset term state. This is :func:`begin_reset` followed by the rest of the reset.

    ``commit`` makes the scene see the scene fields it is given, those that the reset events wrote since the last
    commit. It is called before every event that asks for it, and tasks without such events need none. The caller
    commits :attr:`~.compiled.MDP.final_reset_writes` after the reset.
    """
    call = Call(state, mask=mask, commit=commit)
    for launch in (*mdp.launches.begin_reset, *mdp.launches.reset):
        launch(call)


def begin_reset(mdp: MDP, state: MDPState, mask: ProxyArray) -> None:
    """Run the first part of a reset of the masked worlds: restart (with episode streams) and advance their random
    streams, and clear their episode lengths and last actions. :func:`scene_keys` then holds the keys of the episodes
    they start, for the simulation to reset with before the rest of the reset, ``mdp.launches.reset``."""
    call = Call(state, mask=mask)
    for launch in mdp.launches.begin_reset:
        launch(call)


def scene_keys(mdp: MDP, state: MDPState) -> ProxyArray:
    """Return the per-world ``int32`` values of the reserved ``scene`` stream, a view that steps update in place.

    After :func:`begin_reset`, the reset worlds' values seed the simulation's own randomness for their new episodes:
    they follow the seed, and, with episode streams, the episode numbers, like every other stream.
    """
    return ProxyArray(state.rng.warp[mdp.streams.index(SCENE_STREAM)])


def observe(mdp: MDP, state: MDPState, observations: dict[str, ProxyArray], mask: ProxyArray) -> None:
    """Compute the observations of every world, once per step, after :func:`evaluate` and :func:`reset`.

    The masked worlds start new episodes: their quantities that observations read are recomputed, and their observation
    histories filled. The histories of the other worlds advance. Changes no other MDP state but the observations' own.
    """
    call = Call(state, mask=mask, observations=observations)
    for launch in mdp.launches.observe:
        launch(call)


def tune(
    mdp: MDP,
    state: MDPState,
    path: str,
    value: Any,
    worlds: slice | Sequence[int] | torch.Tensor | None = None,
    at: Literal["reset", "step"] = "reset",
) -> None:
    """Change a value declared :class:`~.config.Tunable`, such as ``"rewards.track.std"`` or ``"rewards.track.weight"``.

    ``value`` is one value, or one per selected world. ``worlds`` selects worlds by index, slice, or ``bool`` mask, all
    of them if None. At ``"reset"``, each world takes the value when its episode next resets, so that no episode mixes
    two values; at ``"step"``, from the next step on, except a ``when``, which uses take at the end of a step and so
    switch one step later. Each world counts the tunings it applied in
    :attr:`MDPState.revision`. Writes in place, so captured steps keep replaying. Raises ``KeyError`` for a value that
    is not tunable.
    """
    tuned = {value.path: value for value in mdp.tuned}
    if path not in tuned:
        raise KeyError(f"{path!r} is not tunable: declare it with mdp2.Tunable. Tunable values: {sorted(tuned)}.")
    if at not in ("reset", "step"):
        raise ValueError(f"Tunings apply at 'reset' or 'step', got {at!r}.")
    target = tuned[path]
    selected = torch.zeros(mdp.num_worlds, dtype=torch.bool, device=mdp.device)
    selected[slice(None) if worlds is None else worlds] = True

    # A tuning for the next reset waits in the pending copy, and sets the value's bit; a tuning for this step writes
    # the value in place, and drops what waited for the next reset, as it is the newer tuning.
    destination = state.arrays[("pending", target.key) if at == "reset" else target.key].torch
    for values in [destination[:, column] for column in target.columns] or [destination]:
        values[selected] = torch.as_tensor(value, dtype=values.dtype, device=mdp.device)
    word, bit = divmod(mdp.tuned.index(target), 32)
    flags = state.arrays["pending"].torch[:, word]
    if at == "reset":
        flags.bitwise_or_(selected.int() << bit)
    else:
        flags.bitwise_and_(~(selected.int() << bit))
        state.arrays["revision"].torch.add_(selected.int())


def _checkpointed(mdp: MDP) -> dict[str, FieldSelector]:
    """Return the arrays that checkpoints keep, by name: the control steps and the term state declared so."""
    keys = [
        steps,
        *(term_state(op.use, name) for op in mdp.term_ops for name, spec in op.state.items() if spec.checkpoint),
    ]
    return {f"{key.entity}.{key.field}": key for key in keys}


def checkpoint(mdp: MDP, state: MDPState) -> dict[str, torch.Tensor]:
    """Return copies of what a resumed training run continues from, by name: the control steps, :data:`~.config.steps`,
    and the term state declared :attr:`~.terms.State.checkpoint`, such as a curriculum's progress."""
    return {name: state.arrays[key].torch.clone() for name, key in _checkpointed(mdp).items()}


def restore(mdp: MDP, state: MDPState, saved: dict[str, torch.Tensor]) -> None:
    """Copy a :func:`checkpoint` into the state, in place, so that captured steps read it.

    The control steps carry over to any number of worlds. The term state needs the number of worlds that saved it:
    with another, it keeps its own values, and the curricula start over. Values of uses that the MDP no longer has are
    left out, and the MDP's other values keep theirs. Values that a reset event applies to the scene, such as a terrain
    level's origin, take effect at each world's next reset.
    """
    clock = f"{steps.entity}.{steps.field}"
    if clock in saved:
        state.arrays[steps].torch.fill_(int(saved[clock].max()))
        if saved[clock].shape[0] != mdp.num_worlds:
            warnings.warn(
                f"The checkpoint has {saved[clock].shape[0]} worlds and this MDP {mdp.num_worlds}: its term state,"
                " such as the curricula's progress, starts over.",
                UserWarning,
                stacklevel=2,
            )
            return
    for name, key in _checkpointed(mdp).items():
        if name in saved and name != clock:
            state.arrays[key].torch.copy_(saved[name])


_CARRIED = ("timer", "history", "on", "entered")
"""Kinds of the arrays of single ops that :func:`migrate` carries over, by the first part of their keys."""


def migrate(previous: MDP, previous_state: MDPState, mdp: MDP, state: MDPState) -> None:
    """Carry the state of an MDP over to another built on the same scene, such as for an edited task.

    Every array of the MDP that both key alike and shape alike carries over: the state, timers, and histories of the
    uses that both have, the commands, quantities, and progress, the episode lengths, the last actions, and, with
    episode streams in both, the episode numbers. So do the random streams of the uses that both have, with their keys,
    and the values that both declare :class:`~.config.Tunable`, with those
    waiting for the next reset, as they may have been tuned; other reward weights and params are the new task's. The
    host objects that the Python hooks of the uses that both have keep in their cache carry over too. The init hooks of
    the uses that the previous MDP did not have, or whose hooks, params, bound fields, or worlds changed, run, as at
    startup.
    """
    for key, array in state.arrays.items():
        carried = (
            isinstance(key, FieldSelector)
            and not key.scene
            or key in ("revision", "episode_number", "next_episode_number")
        )
        carried |= isinstance(key, tuple) and key[0] in _CARRIED
        old = previous_state.arrays.get(key)
        if (
            carried
            and old is not None
            and old.torch.shape == array.torch.shape
            and old.torch.dtype == array.torch.dtype
        ):
            array.torch.copy_(old.torch)

    keys = state.arrays.get("rng_keys"), previous_state.arrays.get("rng_keys")
    for row, name in enumerate(mdp.streams):
        if name in previous.streams:
            old_row = previous.streams.index(name)
            state.rng.torch[row] = previous_state.rng.torch[old_row]
            if None not in keys:  # The key that a reset restarts the stream from, which a reseed may have changed
                keys[0].torch[row] = keys[1].torch[old_row]
    _migrate_tuned(previous, previous_state, mdp, state)

    # A use of several world configs has an op per params, bindings, and worlds: one that the previous MDP had, with
    # the same hooks, keeps its state, with the host objects of its Python hooks, such as what its init hook built.
    def bound(op: TermOp) -> tuple:
        return op.use, op.params, op.inputs, op.writes, op.worlds, op.compute, op.update, op.reset, op.init, op.external

    uses = [(bound(op), op.name) for op in previous.term_ops]
    for op in mdp.term_ops:
        name = next((old for key, old in uses if key == bound(op)), None)
        if name is None:
            if op.init is not None:
                call_init(mdp, op, state, op.init)
        elif op.name in state.caches:
            state.caches[op.name].update(previous_state.caches.get(name, {}))


def _migrate_tuned(previous: MDP, previous_state: MDPState, mdp: MDP, state: MDPState) -> None:
    """Carry over the tunable values that both MDPs have: the reward weights, which the arrays did not, and what waits
    for the next reset, with the bits that mark it."""
    indices = {value.path: index for index, value in enumerate(previous.tuned)}
    for index, value in enumerate(mdp.tuned):
        if value.path not in indices:
            continue
        old_index = indices[value.path]
        old = previous.tuned[old_index]
        for key in [value.key, ("pending", value.key)] if value.columns else [("pending", value.key)]:
            source, target = previous_state.arrays[key].torch, state.arrays[key].torch
            if value.columns:  # By column, as rewards may have moved
                for column, old_column in zip(value.columns, itertools.cycle(old.columns)):
                    target[:, column] = source[:, old_column]
            elif source.shape == target.shape and source.dtype == target.dtype:
                target.copy_(source)
        word, bit = divmod(index, 32)
        old_word, old_bit = divmod(old_index, 32)
        waits = (previous_state.arrays["pending"].torch[:, old_word] >> old_bit) & 1
        state.arrays["pending"].torch[:, word].bitwise_or_(waits << bit)
