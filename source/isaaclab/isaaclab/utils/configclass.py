# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration dataclasses and construction of their selected implementations."""

import dataclasses
import inspect
import re
import sys
import types
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from copy import copy, deepcopy
from dataclasses import MISSING, Field, dataclass, field
from enum import Enum
from functools import partial
from typing import Any, ClassVar, TypeVar, dataclass_transform

import warp as wp

from .dict import to_dict, update_from_dict
from .string import ResolvableString

_ConfigT = TypeVar("_ConfigT")

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_CALLABLE_STR_RE = re.compile(rf"^(?:\{{DIR\}}|{_NAME})(?:\.{_NAME})*:{_NAME}(?:\.{_NAME})*$")
"""Matches ``module.path:Callable`` or ``{DIR}.module:Callable``; the callable part may be dotted."""

_CONFIGCLASS_METHODS = ["to_dict", "from_dict", "replace", "copy", "validate"]
"""List of class methods added at runtime to dataclass."""

"""
Wrapper around dataclass.
"""


@dataclass_transform(field_specifiers=(field,))
def configclass(cls: type[_ConfigT], **kwargs: Any) -> type[_ConfigT]:
    """Wrapper around `dataclass` functionality to add extra checks and utilities.

    As of Python 3.7, the standard dataclasses have two main issues which makes them non-generic for
    configuration use-cases. These include:

    1. Requiring a type annotation for all its members.
    2. Requiring explicit usage of :meth:`field(default_factory=...)` to reinitialize mutable variables.

    This function provides a decorator that wraps around Python's `dataclass`_ utility to deal with
    the above two issues. It also provides additional helper functions for dictionary <-> class
    conversion and easily copying class instances.

    Fields declared with ``field(metadata={"copy": False})`` retain their supplied value by reference
    during construction, :func:`clone`, and :func:`replace`. Use this for borrowed native inputs that
    must not be duplicated; ordinary configuration fields remain independently copied.

    Usage:

    .. code-block:: python

        from dataclasses import MISSING

        from isaaclab.utils import clone, configclass, replace, to_dict


        @configclass
        class ViewerCfg:
            eye: list = [7.5, 7.5, 7.5]  # field missing on purpose
            lookat: list = field(default_factory=[0.0, 0.0, 0.0])


        @configclass
        class EnvCfg:
            num_envs: int = MISSING
            episode_length: int = 2000
            viewer: ViewerCfg = ViewerCfg()


        # create configuration instance
        env_cfg = EnvCfg(num_envs=24)

        # print information as a dictionary
        print(to_dict(env_cfg))

        # create a copy of the configuration
        env_cfg_copy = clone(env_cfg)

        # replace arbitrary fields using keyword arguments
        env_cfg_copy = replace(env_cfg_copy, num_envs=32)

    Args:
        cls: The class to wrap around.
        **kwargs: Additional arguments to pass to :func:`dataclass`.

    Returns:
        The wrapped class.

    .. _dataclass: https://docs.python.org/3/library/dataclasses.html
    """
    # snapshot field names declared in *this* class body before configclass
    # merges parent fields — used by _field_module_dir to resolve {DIR} correctly.
    _own_ann = set(_own_annotations(cls).keys())
    _own_body = {k for k in cls.__dict__ if not k.startswith("__")}
    cls.__configclass_own_fields__ = frozenset(_own_ann | _own_body)
    # add type annotations
    _add_annotation_types(cls)
    # add field factory
    _process_mutable_types(cls)
    # An inherited configclass hook already finalizes all fields, including subclass fields.
    owner = next((base for base in cls.__mro__ if "__post_init__" in vars(base)), None)
    if owner is None:
        cls.__post_init__ = _custom_post_init
    elif owner is cls or "__configclass_own_fields__" not in vars(owner):
        hook = cls.__post_init__

        def __post_init__(self):
            hook(self)
            _custom_post_init(self)

        cls.__post_init__ = __post_init__
    # add helper functions for dictionary conversion
    setattr(cls, "to_dict", to_dict)
    setattr(cls, "from_dict", update_from_dict)
    setattr(cls, "replace", replace)
    setattr(cls, "copy", clone)
    setattr(cls, "validate", _validate)
    # wrap around dataclass
    cls = dataclass(cls, **kwargs)
    # return wrapped class
    return cls


def instantiate(cfg: Any, *args: Any, **kwargs: Any) -> Any:
    """Construct ``cfg.class_type`` with the configuration as its first argument.

    Args:
        cfg: Configuration declaring a callable ``class_type``, including a lazy
            :class:`~isaaclab.utils.string.ResolvableString` supplied by :func:`configclass`.
        *args: Additional positional constructor arguments.
        **kwargs: Additional keyword constructor arguments.

    Returns:
        The constructed instance. Configuration and arguments are passed through without copying.
    """
    return cfg.class_type(cfg, *args, **kwargs)


def replace(cfg: _ConfigT, /, **changes: Any) -> _ConfigT:
    """Copy a configuration with selected fields replaced.

    Ordinary fields are independently copied by :func:`configclass`. Fields with
    ``metadata={"copy": False}`` retain their supplied values by reference.

    Args:
        cfg: Configuration to copy.
        **changes: Field names and their replacement values.

    Returns:
        A new configuration of the same type. The original is unchanged.
    """
    return dataclasses.replace(cfg, **changes)


def clone(cfg: _ConfigT) -> _ConfigT:
    """Copy a configuration using the same field-copying rules as :func:`replace`.

    Args:
        cfg: Configuration to copy.

    Returns:
        A new configuration of the same type, equivalent to ``cfg.copy()``.
    """
    return dataclasses.replace(cfg)


_SCALAR_VALUES = (str, int, float, bool, bytes, type(None), ResolvableString)
_SCALARS = (*_SCALAR_VALUES, type(MISSING))


def config_items(cfg: Any) -> Iterable[tuple[Any, Any]]:
    """Yield config children by field name, mapping key or sequence index.

    Python and Warp routines are implementation references. Callable instances
    can carry configuration just like other data objects.

    Args:
        cfg: A mapping, sequence, configuration object or leaf.

    Returns:
        An iterable of key-value pairs. Leaves have no children.
    """
    if type(cfg) in _SCALARS:
        return ()
    if isinstance(cfg, (list, tuple)):
        return enumerate(cfg)
    if isinstance(cfg, Mapping):
        return cfg.items()
    if not hasattr(cfg, "__dict__"):
        if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
            return ((f.name, getattr(cfg, f.name)) for f in dataclasses.fields(cfg))
        return ()
    if isinstance(cfg, (type, types.ModuleType, Enum, wp.Function, wp.Kernel)) or (
        callable(cfg) and inspect.isroutine(cfg)
    ):
        return ()
    declared = getattr(type(cfg), "__dataclass_fields__", ())
    return ((k, v) for k, v in vars(cfg).items() if not k.startswith("_") or k in declared)


def walk_config(
    cfg: Any,
    path: str | tuple = "",
    *,
    children: Callable[[Any], Iterable[tuple[Any, Any]]] = config_items,
    every_path: bool = False,
    child_path: Callable[[Any, Any, Any], Any] | None = None,
) -> Iterable[tuple[Any, Any]]:
    """Yield (path, value) pairs children first, skipping references back to ancestors.

    Args:
        cfg: Root configuration.
        path: Path of the root.
        children: Select the fields owned by the caller.
        child_path: Custom path for a parent path, parent object and child key.
        every_path: Follow every path to shared objects. By default each object is visited once.

    Returns:
        An iterable of paths and values, including scalar leaves at each occurrence.
    """
    visited = set()

    def visit(node: Any, path: Any) -> Iterable[tuple[Any, Any]]:
        key = id(node)
        if key in visited:
            return
        visited.add(key)
        sequence = isinstance(node, (list, tuple))
        for name, child in children(node):
            if child_path is not None:
                location = child_path(path, node, name)
            elif sequence:
                location = f"{path}[{name}]"
            else:
                location = f"{path}.{name}" if path else str(name)
            if type(child) in _SCALARS:
                yield location, child
            else:
                yield from visit(child, location)
        if every_path:
            visited.remove(key)
        yield path, node

    return visit(cfg, path)


def map_config_children(cfg: Any, transform: Callable[[Any, Any], Any]) -> Any:
    """Replace changed children in place, rebuilding tuples only on change.

    Args:
        cfg: Configuration or container to update.
        transform: Function accepting a child value and its key.

    Returns:
        The updated object or a replacement tuple.
    """
    if isinstance(cfg, tuple):
        values = tuple(transform(value, i) for i, value in enumerate(cfg))
        return cfg if all(a is b for a, b in zip(cfg, values)) else values
    for name, value in config_items(cfg):
        replacement = transform(value, name)
        if replacement is not value:
            if isinstance(cfg, (Mapping, list)):
                cfg[name] = replacement
            else:
                setattr(cfg, name, replacement)
    return cfg


class ConfigGraph:
    """Index a configuration for repeated substitutions without modifying the template.

    A branch is an object with named alternatives. Only active branches participate
    in a selection. Equivalent selections share a key, including the alias topology
    of mutable nodes. Keep the template unchanged while using this index.
    """

    def __init__(self, root: Any, alternatives: Callable[[Any], Mapping | None]):
        """Index the template. The alternatives callback returns a mapping for a branch and None otherwise."""
        self.root = root
        self.branches = {}
        self._children = {}
        self._shapes = {}
        self._shared = set()
        shapes, visited = {}, {}

        def index(node):
            key = id(node)
            if key in visited:
                if not isinstance(node, tuple):
                    self._shared.add(key)
                return visited[key]
            options = alternatives(node)
            if options is not None:
                visited[key] = None
                self.branches[key] = options
                for value in options.values():
                    self._shapes[id(value)] = index(value)
                return None
            if type(node) in _SCALAR_VALUES:
                return type(node), repr(node)
            items = config_items(node)
            if isinstance(node, Mapping):
                if not isinstance(node, MutableMapping):
                    return type(node), key
            elif not items:
                return type(node), key

            # Back edges compare by identity. Completed nodes share a structural key.
            visited[key] = (type(node), key)
            fields, links = [], []
            self._children[key] = links
            for name, value in items:
                shape = index(value)
                fields.append((type(name), name, shape))
                if shape is None or id(value) in self._children:
                    links.append((name, value))
            if not links and isinstance(node, tuple):
                del self._children[key]
            # Private state may affect validation even when it isn't selectable.
            if hasattr(node, "__dict__"):
                for name, value in vars(node).items():
                    if name.startswith("_") and name not in getattr(type(node), "__dataclass_fields__", ()):
                        fields.append((name, type(value), id(value)))
            visited[key] = shapes.setdefault((type(node), tuple(fields)), len(shapes))
            return visited[key]

        index(root)
        # Only branch points and aliases can change the selection key.
        self._routes = {}
        for key, links in reversed(self._children.items()):
            route = [
                (k, v) for k, v in links if id(v) in self.branches or id(v) in self._shared or id(v) in self._routes
            ]
            if route:
                self._routes[key] = route

    def select(self, pick: Callable[[Any, str, Mapping], Any], path: str = "") -> tuple[tuple, dict[int, Any]]:
        """Return a structural key and substitutions chosen by pick(node, path, alternatives)."""
        choices, seen, signature = {}, {}, []
        active = set()

        def visit(value, path):
            key = id(value)
            if key in self.branches:
                if key in active:
                    raise ValueError(f"Cyclic choice at '{path}'.")
                active.add(key)
                choice = choices[key] = pick(value, path, self.branches[key])
                signature.append(self._shapes[id(choice)])
                visit(choice, path)
                active.remove(key)
                return
            if key in self._shared:
                if key in seen:
                    signature.append((path, seen[key]))
                    return
                seen[key] = path
            for name, child in self._routes.get(key, ()):
                visit(child, f"{path}.{name}" if path else str(name))

        visit(self.root, path)
        return tuple(signature), choices

    def materialize(self, choices: Mapping[int, Any]) -> Any:
        """Isolate mutable state once per unique selection, preserving aliases."""
        copies = {}

        def build(value):
            while id(value) in choices:
                value = choices[id(value)]
            key = id(value)
            if key not in self._children:
                return value
            if key in copies:
                return copies[key]
            if isinstance(value, tuple):
                items = tuple(build(child) for child in value)
                return copies.setdefault(key, items)
            result = copies[key] = copy(value)
            for name, child in self._children[key]:
                if isinstance(result, (MutableMapping, list)):
                    result[name] = build(child)
                else:  # Also sets the fields of frozen and slotted dataclasses.
                    object.__setattr__(result, name, build(child))
            return result

        return build(self.root)


def validate(cfg: Any) -> Any:
    """Run configuration validation, preserving custom ``validate`` implementations.

    Args:
        cfg: Configuration to validate.

    Returns:
        The result of ``cfg.validate()``; configclasses return an empty list on success.

    Raises:
        TypeError: If required fields are missing.
        ValueError: If a configuration's validation hook rejects its values.
    """
    return cfg.validate()


def _field_module_dir(obj: Any, key: str) -> str | None:
    """Resolve {DIR} relative to the nearest declaration, before inherited fields were copied."""
    cls = type(obj)
    for base in cls.__mro__:
        namespace = vars(base)
        if key in namespace.get("__configclass_own_fields__", namespace):
            cls = base
            break
    module_name = getattr(cls, "__module__", "")
    return module_name.rsplit(".", 1)[0] if "." in module_name else (module_name or None)


def _wrap_resolvable_strings(value: Any, owner: Any, field_name: str, _memo: dict | None = None) -> Any:
    """Recursively wrap callable-like strings with :class:`ResolvableString`."""
    if type(value) is ResolvableString:
        return value
    if isinstance(value, str) and ":" in value and _CALLABLE_STR_RE.match(value):
        if "{DIR}" in value:
            module_dir = _field_module_dir(owner, field_name)
            if module_dir is None:
                raise ValueError(f"Cannot resolve '{{DIR}}' in '{value}' because no module context is available.")
            value = value.replace("{DIR}", module_dir)
        return ResolvableString(value)
    if type(value) in _SCALARS:
        return value
    container = isinstance(value, (list, tuple, dict))
    if not container and not (hasattr(value, "__dataclass_fields__") and hasattr(value, "__dict__")):
        return value
    if _memo is None:
        _memo = {}
    # Containers inherit the declaring module. A nested dataclass owns its own fields.
    memo_key = (id(value), _field_module_dir(owner, field_name)) if container else id(value)
    if memo_key in _memo:
        return _memo[memo_key]
    _memo[memo_key] = value
    result = value
    # containers are rebuilt only when one of their items was wrapped, so untouched values keep their identity
    if isinstance(value, (list, tuple)):
        wrapped = [_wrap_resolvable_strings(item, owner, field_name, _memo) for item in value]
        if any(new_item is not old_item for new_item, old_item in zip(wrapped, value)):
            result = wrapped if isinstance(value, list) else tuple(wrapped)
    elif isinstance(value, dict):
        wrapped = {key: _wrap_resolvable_strings(item, owner, field_name, _memo) for key, item in value.items()}
        if any(wrapped[key] is not value[key] for key in value):
            result = wrapped
    else:
        changes = {}
        for key, item in value.__dict__.items():
            wrapped = _wrap_resolvable_strings(item, value, key, _memo)
            if wrapped is not item:
                changes[key] = wrapped
        # frozen dataclasses are rebuilt and returned, so the caller keeps the replacement
        if changes and value.__dataclass_params__.frozen:
            result = dataclasses.replace(value, **changes)
        else:
            for key, wrapped in changes.items():
                setattr(value, key, wrapped)
    _memo[memo_key] = result
    return result


"""
Private helper functions.
"""


def _own_annotations(cls: type) -> dict[str, Any]:
    """Return the annotations declared in the body of ``cls``, excluding its bases.

    Python 3.14 evaluates annotations lazily (PEP 649), so they are no longer stored in
    ``cls.__dict__["__annotations__"]`` and reading the class dictionary returns nothing.
    Forward references are kept unresolved, matching the pre-3.14 behavior.
    """
    if sys.version_info >= (3, 14):
        import annotationlib

        return annotationlib.get_annotations(cls, format=annotationlib.Format.FORWARDREF)
    return cls.__dict__.get("__annotations__", {})


def _add_annotation_types(cls):
    """Add annotations to all elements in the dataclass.

    By definition in Python, a field is defined as a class variable that has a type annotation.

    In case type annotations are not provided, dataclass ignores those members when :func:`__dict__()` is called.
    This function adds these annotations to the class variable to prevent any issues in case the user forgets to
    specify the type annotation.

    This makes the following a feasible operation:

    @dataclass
    class State:
        pos = (0.0, 0.0, 0.0)
           ^^
           If the function is NOT used, the following type-error is returned:
           TypeError: 'pos' is a field but has no type annotation
    """
    # get type hints
    hints = {}
    # iterate over class inheritance
    # we add annotations from base classes first
    for base in reversed(cls.__mro__):
        # check if base is object
        if base is object:
            continue
        # get base class annotations
        ann = _own_annotations(base)
        # iterate over base class members
        # Note: Do not change this to dir(base) since it orders the members alphabetically.
        #   This is not desirable since the order of the members is important in some cases.
        # Note: We add annotated members while iterating over the class members (instead of
        #   bulk-adding all annotations beforehand) to preserve the declaration order when
        #   only some members have type annotations. Otherwise, annotated members would jump
        #   ahead of non-annotated ones in the resulting field order.
        for key in base.__dict__:
            # get class member
            value = getattr(base, key)
            # skip members
            if _skippable_class_member(key, value, hints):
                continue
            # add type annotations for members that have explicit type annotations
            if key in ann:
                hints[key] = ann[key]
            # add type annotations for members that don't have explicit type annotations
            # for these, we deduce the type from the default value
            elif not isinstance(value, type):
                if key not in hints:
                    # check if var type is not MISSING
                    # we cannot deduce type from MISSING!
                    if value is MISSING:
                        raise TypeError(
                            f"Missing type annotation for '{key}' in class '{cls.__name__}'."
                            " Please add a type annotation or set a default value."
                        )
                    # add type annotation
                    hints[key] = type(value)
            elif key != value.__name__:
                # note: we don't want to add type annotations for nested configclass. Thus, we check if
                #   the name of the type matches the name of the variable.
                # since Python 3.10, type hints are stored as strings
                hints[key] = f"type[{value.__name__}]"
        # add remaining annotations that do not have a corresponding class member (e.g. annotation-only
        # declarations) or whose member was skipped above. For keys already present in the hints,
        # this only refreshes the type and keeps their original position.
        hints.update(ann)

    # Note: assign (not update) so that inherited annotations are not mutated in place.
    cls.__annotations__ = hints


def _validate(obj: object, prefix: str = "") -> list[str]:
    """Report the first path to each incomplete object before running hooks children first.

    A nonempty prefix requests a list of qualified missing paths without running hooks.
    """

    def children(node: Any) -> Iterable[tuple[Any, Any]]:
        if isinstance(node, type):
            return ((name, value) for name, value in vars(node).items() if not name.startswith("__"))
        return ((key, value) for key, value in config_items(node) if type(value) not in _SCALAR_VALUES)

    missing = []
    validators = []
    for path, node in walk_config(obj, prefix, children=children):
        if type(node) is type(MISSING):
            missing.append(path)
        elif getattr(type(node), "validate", None) is _validate:
            hook = getattr(node, "validate_config", None)
            if callable(hook):
                validators.append(hook)

    if prefix:
        return missing
    if missing:
        paths = "\n".join(f"  - {path}" for path in missing)
        raise TypeError(
            f"Missing values detected in object {obj.__class__.__name__} for the following fields:\n{paths}\n"
        )
    for hook in validators:
        hook()
    return []


def _process_mutable_types(cls):
    """Initialize all mutable elements through :obj:`dataclasses.Field` to avoid unnecessary complaints.

    By default, dataclass requires usage of :obj:`field(default_factory=...)` to reinitialize mutable objects
    every time a new class instance is created. If a member has a mutable type and it is created without
    specifying the `field(default_factory=...)`, then Python throws an error requiring the usage of `default_factory`.

    Additionally, Python only explicitly checks for field specification when the type is a list, set or dict.
    This misses the use-case where the type is class itself. Thus, the code silently carries a bug with it which
    can lead to undesirable effects.

    This function deals with this issue

    This makes the following a feasible operation:

    @dataclass
    class State:
        pos: list = [0.0, 0.0, 0.0]
           ^^
           If the function is NOT used, the following value-error is returned:
           ValueError: mutable default <class 'list'> for field pos is not allowed: use default_factory
    """
    # note: Need to set this up in the same order as annotations. Otherwise, it
    #   complains about missing positional arguments.
    ann = _own_annotations(cls)

    # iterate over all class members and store them in a dictionary
    class_members = {}
    for base in reversed(cls.__mro__):
        # check if base is object
        if base is object:
            continue
        # iterate over base class members
        for key in base.__dict__:
            # get class member
            f = getattr(base, key)
            # skip members
            if _skippable_class_member(key, f):
                continue
            # store class member if it is not a type or if it is already present in annotations
            if not isinstance(f, type) or key in ann:
                class_members[key] = f
        # iterate over base class data fields
        # in previous call, things that became a dataclass field were removed from class members
        # so we need to add them back here as a dataclass field directly
        for key, f in base.__dict__.get("__dataclass_fields__", {}).items():
            # store class member
            if not isinstance(f, type):
                class_members[key] = f

    # check that all annotations are present in class members
    # note: mainly for debugging purposes
    if len(class_members) != len(ann):
        raise ValueError(
            f"In class '{cls.__name__}', number of annotations ({len(ann)}) does not match number of class members"
            f" ({len(class_members)}). Please check that all class members have type annotations and/or a default"
            " value. If you don't want to specify a default value, please use the literal `dataclasses.MISSING`."
        )
    # iterate over annotations and add field factory for mutable types
    for key in ann:
        # find matching field in class
        value = class_members.get(key, MISSING)
        # check if key belongs to ClassVar -- in that case, we cannot use default_factory!
        # ``from __future__ import annotations`` turns annotations into strings, so we
        # also detect the string form (``"ClassVar[...]"``) for files using PEP 563.
        ann_value = ann[key]
        if isinstance(ann_value, str) and ann_value.startswith(("ClassVar", "typing.ClassVar")):
            continue
        origin = getattr(ann_value, "__origin__", None)
        if origin is ClassVar:
            continue
        if isinstance(value, Field):
            setattr(cls, key, value)
        elif not isinstance(value, type):
            # create field factory for mutable types
            value = field(default_factory=partial(deepcopy, value))
            setattr(cls, key, value)


def _custom_post_init(obj):
    """Deepcopy all elements to avoid shared memory issues for mutable objects in dataclasses initialization.

    This function is called explicitly instead of as a part of :func:`_process_mutable_types()` to prevent mapping
    proxy type i.e. a read only proxy for mapping objects. The error is thrown when using hierarchical data-classes
    for configuration.
    """
    # Instance values include fields added by user hooks. Class variables and descriptors are not configuration.
    for key, value in vars(obj).items():
        field = obj.__dataclass_fields__.get(key)
        if field is not None and field.metadata.get("copy") is False:
            continue
        if callable(value) or (type(value) in _SCALARS and type(value) is not str):
            continue
        setattr(obj, key, _wrap_resolvable_strings(deepcopy(value), obj, key))


"""
Helper functions
"""


def _skippable_class_member(key: str, value: Any, hints: dict | None = None) -> bool:
    """Check if the class member should be skipped in configclass processing.

    The following members are skipped:

    * Dunder members: ``__name__``, ``__module__``, ``__qualname__``, ``__annotations__``, ``__dict__``.
    * Manually-added special class functions: From :obj:`_CONFIGCLASS_METHODS`.
    * Members that are already present in the type annotations.
    * Functions bounded to class object or class.
    * Properties bounded to class object.

    Args:
        key: The class member name.
        value: The class member value.
        hints: The type hints for the class. Defaults to None, in which case, the
            members existence in type hints are not checked.

    Returns:
        True if the class member should be skipped, False otherwise.
    """
    # skip dunder members
    if key.startswith("__"):
        return True
    # skip manually-added special class functions
    if key in _CONFIGCLASS_METHODS:
        return True
    # check if key is already present
    if hints is not None and key in hints:
        return True
    # skip functions bounded to class
    if inspect.isroutine(value) or isinstance(value, type):
        # FIXME: This doesn't yet work for static methods because they are essentially seen as function types.
        # check for class methods
        if isinstance(value, types.MethodType):
            return True

        if "CollisionAPI" in value.__name__:
            return False

        # check for instance methods
        signature = inspect.signature(value)
        if "self" in signature.parameters or "cls" in signature.parameters:
            return True

    # skip property methods
    if isinstance(value, property):
        return True
    # Otherwise, don't skip
    return False


def checked_apply(src: Any, target: Any) -> None:
    """Forward every declared field on ``src`` (a dataclass) onto ``target``.

    Used by Isaac Lab configclasses that mirror an upstream/external dataclass
    (for example, Newton's ``ShapeConfig``): declare the overridable fields
    once on the wrapper, then forward them to the upstream object via this
    helper instead of writing ``setattr`` lines per field.

    Raises :class:`AttributeError` if ``target`` is missing a field declared
    on ``src``. The two structures must match — the check guards against
    silent no-ops when the upstream API drifts (the bug class PR #5289 fixed
    for Newton ``ShapeConfig.contact_margin`` → ``margin``).

    Args:
        src: Dataclass instance whose declared fields will be forwarded.
            Field names live here; this is the single source of truth.
        target: Object to receive the field values. Must already expose
            an attribute for every declared field on ``src``.

    Raises:
        AttributeError: If ``target`` does not already have an attribute
            matching one of ``src``'s declared field names.
    """
    if not hasattr(src, "__dataclass_fields__"):
        raise TypeError(f"checked_apply: src must be a dataclass, got {type(src).__name__}")
    for f in dataclasses.fields(src):
        if not hasattr(target, f.name):
            target_path = f"{type(target).__module__}.{type(target).__name__}"
            raise AttributeError(
                f"{target_path} has no attribute `{f.name}`. {type(src).__name__} is out of sync with target."
            )
        setattr(target, f.name, getattr(src, f.name))


class _CallableModule(types.ModuleType):
    """Module type that makes :mod:`isaaclab.utils.configclass` usable as the decorator it defines.

    This sub-module and the :func:`configclass` decorator share a name, so ``isaaclab.utils.configclass``
    can only resolve to one object. Making the module callable lets it be both: ``@configclass`` works
    on the value exported by :mod:`isaaclab.utils`, and the module's own members stay reachable through
    ``import isaaclab.utils.configclass as ...`` and dotted attribute access.
    """

    def __call__(self, cls: type) -> type:
        """Apply the :func:`configclass` decorator to ``cls``."""
        return configclass(cls)


sys.modules[__name__].__class__ = _CallableModule
