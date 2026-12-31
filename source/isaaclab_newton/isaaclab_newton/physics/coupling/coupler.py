# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton coupler for named solver configurations.

:class:`CouplerSolver` builds each entry's solver from the entry's configuration on its model view and couples
the entries with Newton's experimental coupled solvers; each entry's solver class answers for it (contacts, capture,
status).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import warp as wp
from newton import CollisionPipeline, Contacts, Control, Model, ModelBuilder, ShapeFlags, State
from newton.solvers import SolverBase
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM, SolverCoupledProxy

from isaaclab.cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE, expand_env_regex_ns
from isaaclab.utils import instantiate
from isaaclab.utils.string import resolve_matching_names

from ..mpm_solver_cfg import MPMSolverCfg
from ..newton_backend import collision_pipeline_args
from ..newton_collision_cfg import NewtonCollisionPipelineCfg
from ..newton_manager_cfg import NewtonSolverCfg
from ..newton_solver import NewtonSolver, solver_kwargs
from .coupler_cfg import (
    CouplerAdmmCfg,
    CouplerCfg,
    CouplerEntryCfg,
    CouplerProxyCfg,
    CouplerProxyMappingCfg,
)


@dataclass
class _ResolvedEntry:
    """Entry configuration with model selectors resolved to indices."""

    config: CouplerEntryCfg
    bodies: list[int]
    particles: list[int]
    joints: list[int]
    shapes: list[int]


# ----- Construction --------------------------------------------------------------------


def _validate_cfg(cfg: CouplerCfg) -> None:
    """Validate the coupler configuration and ask each entry's configuration whether it can run coupled."""
    if not isinstance(cfg, (CouplerProxyCfg, CouplerAdmmCfg)):
        raise TypeError(
            f"CouplerCfg subclass {type(cfg).__name__!r} is not supported; use CouplerProxyCfg or CouplerAdmmCfg."
        )
    if not cfg.entries:
        raise ValueError("CouplerCfg.entries must contain at least one solver entry.")

    if any(not isinstance(entry.name, str) or not entry.name for entry in cfg.entries):
        raise ValueError("CouplerCfg entry names must be non-empty strings.")
    names = {entry.name for entry in cfg.entries}
    if cfg.outer_contact_entry is not None and cfg.outer_contact_entry not in names:
        raise ValueError(f"CouplerCfg.outer_contact_entry {cfg.outer_contact_entry!r} names no entry.")

    for entry in cfg.entries:
        nested_cfg = entry.solver_cfg
        if not isinstance(nested_cfg, NewtonSolverCfg):
            raise TypeError(
                f"CouplerEntryCfg {entry.name!r} solver_cfg must be a NewtonSolverCfg, got {type(nested_cfg).__name__}."
            )
        if isinstance(nested_cfg, CouplerCfg):
            raise ValueError(
                f"CouplerEntryCfg {entry.name!r} contains a nested CouplerCfg; nested couplers are not supported."
            )
        error = nested_cfg.class_type.coupling_error(nested_cfg, entry.in_place)
        if error is not None:
            raise NotImplementedError(f"CouplerEntryCfg {entry.name!r} {error}.")


def _build_proxy_coupled_solver(
    model: Model,
    entries: list[SolverCoupled.Entry],
    proxy_cfgs: list[CouplerProxyMappingCfg],
    cfg: CouplerProxyCfg,
    deterministic_mode: wp.DeterministicMode,
) -> SolverCoupledProxy:
    proxies = []
    for proxy_cfg in proxy_cfgs:
        values = vars(proxy_cfg).copy()
        if isinstance(values["collision_pipeline"], NewtonCollisionPipelineCfg):
            collision_cfg = values["collision_pipeline"]
            if collision_cfg.sdf_all_shapes is not None or collision_cfg.speculative_contact_gap_max is not None:
                raise ValueError(
                    "Proxy collision pipelines do not support sdf_all_shapes or speculative_contact_gap_max."
                )
            values["collision_pipeline"] = partial(CollisionPipeline, **collision_pipeline_args(collision_cfg))
        proxies.append(SolverCoupledProxy.Proxy(**values))
    coupling_values = solver_kwargs(SolverCoupledProxy.Config, cfg, deterministic_mode)
    coupling_values["proxies"] = proxies
    coupling = SolverCoupledProxy.Config(**coupling_values)
    return SolverCoupledProxy(model=model, entries=entries, coupling=coupling)


def _build_admm_coupled_solver(
    model: Model,
    entries: list[SolverCoupled.Entry],
    cfg: CouplerAdmmCfg,
    deterministic_mode: wp.DeterministicMode,
) -> SolverCoupledADMM:
    values = solver_kwargs(SolverCoupledADMM.Config, cfg, deterministic_mode)
    if cfg.contact_pairs is None:
        values["contact_pairs"] = SolverCoupledADMM.auto_detect_contact_pairs(entries)
    else:
        values["contact_pairs"] = [
            SolverCoupledADMM.ContactPair(source=source, destination=destination)
            for source, destination in cfg.contact_pairs
        ]
    coupling = SolverCoupledADMM.Config(**values)
    return SolverCoupledADMM(model=model, entries=entries, coupling=coupling)


# ----- Ownership resolution ----------------------------------------------------------


def _resolve_entry(model: Model, entry_cfg: CouplerEntryCfg, env_template: str) -> _ResolvedEntry:
    """Resolve one entry's selectors and derived ownership."""
    bodies = _resolve_entities_to_body_ids(model, entry_cfg.bodies, f"entry {entry_cfg.name!r}", env_template)

    particles = list(dict.fromkeys(map(int, entry_cfg.particles)))
    if entry_cfg.all_particles:
        particles = list(dict.fromkeys([*particles, *range(int(model.particle_count))]))

    joints: list[int] = []
    if entry_cfg.include_child_joints and int(model.joint_count):
        body_set = set(bodies)
        parents = model.joint_parent.numpy()
        joints = [
            joint
            for joint, child in enumerate(model.joint_child.numpy())
            if int(child) in body_set and (int(parents[joint]) < 0 or int(parents[joint]) in body_set)
        ]

    shapes: list[int] = []
    if entry_cfg.include_body_shapes or entry_cfg.include_static_shapes:
        body_set = set(bodies)
        for shape, body_raw in enumerate(model.shape_body.numpy()):
            body = int(body_raw)
            if (entry_cfg.include_body_shapes and body in body_set) or (entry_cfg.include_static_shapes and body < 0):
                shapes.append(shape)
    if entry_cfg.shape_label_patterns:
        labeled_shapes = [(index, label) for index, label in enumerate(model.shape_label) if label is not None]
        try:
            matched_shapes, _ = resolve_matching_names(
                [expand_env_regex_ns(pattern, env_template) for pattern in entry_cfg.shape_label_patterns],
                [label for _, label in labeled_shapes],
            )
        except ValueError as error:
            raise ValueError(f"CouplerEntryCfg {entry_cfg.name!r}: failed to resolve shape-label patterns.") from error
        shapes.extend(labeled_shapes[index][0] for index in matched_shapes)

    return _ResolvedEntry(
        config=entry_cfg,
        bodies=bodies,
        particles=particles,
        joints=list(dict.fromkeys(joints)),
        shapes=list(dict.fromkeys(shapes)),
    )


def _resolve_proxy(model: Model, proxy_cfg: CouplerProxyMappingCfg, env_template: str) -> CouplerProxyMappingCfg:
    """Resolve a proxy mapping to collidable body ids without changing its declaration."""
    selected = _resolve_entities_to_body_ids(
        model, proxy_cfg.bodies, f"proxy {proxy_cfg.source!r}->{proxy_cfg.destination!r}", env_template
    )
    collide_flag = int(ShapeFlags.COLLIDE_SHAPES)
    collide_bodies = {
        int(body)
        for body, flags in zip(model.shape_body.numpy(), model.shape_flags.numpy())
        if int(body) >= 0 and int(flags) & collide_flag
    }
    bodies = [body for body in selected if body in collide_bodies]
    if proxy_cfg.bodies and not bodies:
        raise ValueError(
            f"CouplerProxyMappingCfg {proxy_cfg.source!r}->{proxy_cfg.destination!r} selected no bodies "
            "with ShapeFlags.COLLIDE_SHAPES."
        )
    return replace(proxy_cfg, bodies=bodies, particles=list(dict.fromkeys(map(int, proxy_cfg.particles))))


def _resolve_entities_to_body_ids(model: Model, specs: list[str | int], field: str, env_template: str) -> list[int]:
    """Resolve body-label regexes or raw body ids to unique, order-preserving body ids."""
    labels = list(model.body_label)
    body_ids: list[int] = []
    for spec in specs:
        if isinstance(spec, int):
            if not 0 <= spec < len(labels):
                raise ValueError(f"CouplerCfg {field}: body id {spec} is out of range [0, {len(labels)}).")
            body_ids.append(spec)
            continue
        if isinstance(spec, str):
            pattern = expand_env_regex_ns(spec, env_template)
            matched, _ = resolve_matching_names(f"(?:{pattern})(?:/.*)?", labels, raise_when_no_match=False)
            if not matched:
                raise ValueError(f"CouplerCfg {field}: body-label regex {spec!r} matched no Newton bodies.")
            body_ids.extend(matched)
            continue

        raise TypeError(
            f"CouplerCfg {field}: expected a full-label regex string or raw body id; got {type(spec).__name__}."
        )

    return list(dict.fromkeys(body_ids))


def _validate_resolved_entries(
    model: Model,
    entries: list[_ResolvedEntry],
    cfg: CouplerCfg,
    active_proxy_destinations: set[str] | None = None,
) -> None:
    """Reject entries that neither own nor receive model elements."""
    active_proxy_destinations = active_proxy_destinations or set()
    for entry in entries:
        owns_any = any((entry.bodies, entry.particles, entry.joints, entry.shapes))
        if not owns_any and entry.config.name not in active_proxy_destinations:
            raise ValueError(f"CouplerEntryCfg {entry.config.name!r} neither owns nor receives any model elements.")

    if isinstance(cfg, CouplerProxyCfg):
        _validate_no_cross_entry_proxy_joints(model, {entry.config.name: entry for entry in entries})


def _validate_no_cross_entry_proxy_joints(model: Model, entries: dict[str, _ResolvedEntry]) -> None:
    body_owner = {int(body): name for name, entry in entries.items() for body in entry.bodies}
    for joint, (parent_raw, child_raw) in enumerate(zip(model.joint_parent.numpy(), model.joint_child.numpy())):
        parent = int(parent_raw)
        child = int(child_raw)
        parent_owner = body_owner.get(parent)
        child_owner = body_owner.get(child)
        if parent >= 0 and parent_owner is not None and child_owner is not None and parent_owner != child_owner:
            raise ValueError(
                f"CouplerProxyCfg does not support cross-entry joint {joint} between "
                f"{parent_owner!r} and {child_owner!r}; keep the articulation in one entry "
                "or use ADMM coupling."
            )


# ----- Solver ----------------------------------------------------------------------------


def coupling_body_wrenches(solver: SolverCoupled) -> list[wp.array]:
    """Return the wrenches that the coupling put on the model's bodies in the last step.

    This is the wrench a body received from the entries that do not own it: proxy feedback for a proxy
    coupler, and the contacts between entries for an ADMM coupler. Contacts that an entry resolves among
    its own bodies and shapes are not part of it.

    Args:
        solver: Newton's coupled solver.

    Returns:
        Arrays of world-frame wrenches [N, N·m], each of shape ``(body_count,)`` and indexed by the model's
        body index; the wrench on a body is their sum.

    Raises:
        RuntimeError: If the installed Newton cannot report the wrenches of this coupler.
    """
    if hasattr(solver, "get_coupling_body_wrenches"):
        return [solver.get_coupling_body_wrenches()]
    if hasattr(solver, "_proxy_mappings"):
        # Newton before newton-physics/newton#6121 keeps the proxy feedback in a private field only. Isaac
        # Lab's proxy bodies are the source bodies themselves, so the field is indexed by the model's body
        # index.
        return [mapping.coupling_forces for mapping in solver._proxy_mappings]
    raise RuntimeError(
        f"The installed Newton does not report coupling wrenches for {type(solver).__name__};"
        " it needs 'SolverCoupled.get_coupling_body_wrenches'."
    )


class CouplerSolver(NewtonSolver):
    """Couple named entries, each built from its own solver configuration on its model view."""

    cfg: CouplerCfg

    contact_sensors = False

    @classmethod
    def solver_classes(cls, cfg: CouplerCfg) -> tuple[type[SolverBase], ...]:
        return tuple(
            solver_cls
            for entry in cfg.entries
            for solver_cls in entry.solver_cfg.class_type.solver_classes(entry.solver_cfg)
        )

    @classmethod
    def prepare_builder(cls, cfg: CouplerCfg, builder: ModelBuilder) -> None:
        """Prepare the shared builder once per distinct entry solver class."""
        for entry_cfg in {entry.solver_cfg.class_type: entry.solver_cfg for entry in cfg.entries}.values():
            entry_cfg.class_type.prepare_builder(entry_cfg, builder)

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverCoupled:
        """Resolve entry ownership, build each entry's solver on its model view, and couple the entries.

        ``{ENV_REGEX_NS}`` in entry and proxy body selectors and shape patterns expands against ``env_template``; the
        configuration stays unchanged.
        """
        cfg = self.cfg
        _validate_cfg(cfg)
        template = DEFAULT_ENV_TEMPLATE if env_template is None else env_template
        resolved_entries = [_resolve_entry(model, entry, template) for entry in cfg.entries]
        proxies: list[CouplerProxyMappingCfg] = []
        active_proxy_destinations: set[str] = set()
        if isinstance(cfg, CouplerProxyCfg):
            proxies = [_resolve_proxy(model, proxy, template) for proxy in cfg.proxies]
            active_proxy_destinations = {proxy.destination for proxy in proxies if proxy.bodies or proxy.particles}
        _validate_resolved_entries(model, resolved_entries, cfg, active_proxy_destinations)
        self.entry_bodies: dict[str, list[int]] = {entry.config.name: entry.bodies for entry in resolved_entries}
        """Model indices of the bodies that each entry owns, by entry name."""
        self._entry_contact_observables: dict[str, SolverBase.Observables] = {}
        self._contact_observables: SolverBase.Observables | None = None
        self._contacts: Contacts | None = None
        self.entries: dict[str, NewtonSolver] = {}
        """Driver of each entry's solver, by entry name; filled while Newton builds the entries."""
        entries = [_coupled_entry(entry, mode, env_template, self.entries) for entry in resolved_entries]
        return self.build_coupled(model, entries, proxies, mode)

    def build_coupled(
        self,
        model: Model,
        entries: list[SolverCoupled.Entry],
        proxies: list[CouplerProxyMappingCfg],
        mode: wp.DeterministicMode,
    ) -> SolverCoupled:
        """Construct Newton's coupled solver from the built entries; tasks with a custom coupled solver override it.

        A proxy configuration without proxies steps its entries independently: Newton's proxy solver advances only
        connected proxy groups.
        """
        cfg = self.cfg
        if isinstance(cfg, CouplerAdmmCfg):
            return _build_admm_coupled_solver(model, entries, cfg, mode)
        if not proxies:
            return SolverCoupled(model=model, entries=entries)
        return _build_proxy_coupled_solver(model, entries, proxies, cfg, mode)

    def request_entry_contact_forces(self, name: str, contacts: Contacts | None) -> SolverBase.Observables | None:
        """Make an entry report the forces of the contacts it resolves among its own bodies and shapes.

        Newton's coupled solvers pass only body observables on to their entries, so the request is added to the
        entry's observables on every step.

        Args:
            name: Name of the entry.
            contacts: The contacts of the step. None if the entries detect their own contacts; the coupler then
                allocates the storage that they report them into.

        Returns:
            The observables whose ``contact_f`` the entry fills on every step, or None if the entry's solver does
            not report contact forces.
        """
        # All sensors on an entry must read the same buffers that its solver fills.
        if name in self._entry_contact_observables:
            return self._entry_contact_observables[name]
        solver = self.native.solver(name)
        if SolverBase.ObservableKind.CONTACT_F not in solver.supported_observables:
            return None
        if contacts is None:
            if self._contacts is None:
                # one storage that fits the contacts of every entry
                entry_contacts = [entry.create_contacts() for entry in self.entries.values()]
                capacity = max((c.rigid_contact_max for c in entry_contacts if c is not None), default=0)
                self._contacts = Contacts(capacity, 0, device=self.native.model.device)
            contacts = self._contacts
        observables = solver.observables(
            {SolverBase.ObservableKind.CONTACT_F}, contacts=self.native.entry_contacts(name, contacts)
        )
        self._entry_contact_observables[name] = observables
        if self._contact_observables is None:
            self._contact_observables = self.native.observables(())
        return observables

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        if self._entry_contact_observables:
            if contacts is None:
                contacts = self._contacts
            if observables is None:
                observables = self._contact_observables
            for name, contact_observables in self._entry_contact_observables.items():
                entry_observables = observables.entry_observables[name]
                if entry_observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
                    continue
                if entry_observables.kinds:
                    # keep the arrays that the step's consumers read and add the contact forces to them
                    merged = self.native.solver(name).observables(
                        entry_observables.kinds | contact_observables.kinds, contacts=contact_observables.contacts
                    )
                    for field, value in vars(entry_observables).items():
                        if isinstance(value, wp.array):
                            setattr(merged, field, value)
                    merged.contact_f = contact_observables.contact_f
                    contact_observables = merged
                observables.entry_observables[name] = contact_observables
        super().step(state_in, state_out, control, contacts, dt, observables=observables)

    def mark_non_finite_worlds(self, state: State, faults: wp.array) -> None:
        """Include each coupled entry's state and private solver buffers."""
        super().mark_non_finite_worlds(state, faults)
        for name, entry in self.entries.items():
            entry.mark_non_finite_worlds(self.native.entry_state(name), faults)

    def supports_capture(self) -> bool:
        return all(entry.supports_capture() for entry in self.entries.values())

    def uses_collision_pipeline(self) -> bool:
        """Whether an entry that collides outside its proxies expects contacts from Newton's collision pipeline."""
        cfg = self.cfg
        if not isinstance(cfg, CouplerProxyCfg):
            return True
        directions = {(proxy.source, proxy.destination) for proxy in cfg.proxies}
        proxy_destinations = {destination for _, destination in directions}
        outer_contact_entries = {entry.name for entry in cfg.entries if entry.name not in proxy_destinations}
        outer_contact_entries.update(source for source, _ in directions)
        outer_contact_entries.update(
            destination
            for source, destination in directions
            if self.native.get_proxy_contacts(source, destination) is None
        )
        return any(
            name in outer_contact_entries and entry.uses_collision_pipeline() for name, entry in self.entries.items()
        )

    def create_collision_pipeline(self, **kwargs) -> CollisionPipeline:
        """Collide the whole model, or only :attr:`~CouplerCfg.outer_contact_entry`'s shape pairs."""
        if self.cfg.outer_contact_entry is not None:
            # Shape IDs remain global: the full model's body bindings collide the shared state.
            kwargs["shape_pairs_filtered"] = self.native.view(self.cfg.outer_contact_entry).shape_contact_pairs
        return super().create_collision_pipeline(**kwargs)

    def reset(self, state: State, world_mask: wp.array) -> None:
        """Reset every entry for masked worlds, promoting a selected single MPM world to the full-reset path."""
        solver = self.native
        has_mpm_entry = any(isinstance(entry.solver_cfg, MPMSolverCfg) for entry in self.cfg.entries)
        if solver.model.world_count == 1 and has_mpm_entry:
            selected = world_mask.numpy()
            if not selected.any():
                return
            if selected[0] and not selected[-1]:
                solver.reset(state, world_mask=None, flags=0)
                return
        solver.reset(state, world_mask=world_mask, flags=0)

    def check_step(self) -> None:
        """Raise mandatory asynchronous failures from every entry's solver."""
        for entry in self.entries.values():
            entry.check_step()


def _coupled_entry(
    entry: _ResolvedEntry,
    mode: wp.DeterministicMode,
    env_template: str | None,
    drivers: dict[str, NewtonSolver],
) -> SolverCoupled.Entry:
    """Describe a resolved entry to Newton; its solver is built on the entry's model view and kept in ``drivers``."""
    entry_cfg = entry.config
    solver_cfg = entry_cfg.solver_cfg

    def build(view: Model) -> SolverBase:
        driver = drivers[entry_cfg.name] = instantiate(solver_cfg, view, mode, env_template)
        return driver.native

    return SolverCoupled.Entry(
        name=entry_cfg.name,
        solver=build,
        bodies=entry.bodies,
        particles=entry.particles,
        joints=entry.joints,
        shapes=entry.shapes,
        substeps=entry_cfg.substeps,
        in_place=entry_cfg.in_place,
    )
