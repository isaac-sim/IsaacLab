# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import gc
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import MISSING, asdict, field
from dataclasses import dataclass as plain_dataclass
from functools import wraps
from types import ModuleType
from typing import Any, ClassVar

import pytest
import torch

from isaaclab.utils import clone, configclass, instantiate, replace, to_dict, update_from_dict, validate
from isaaclab.utils.configclass import ConfigGraph, config_items, walk_config
from isaaclab.utils.io import dump_yaml, load_yaml
from isaaclab.utils.string import ResolvableString

pytestmark = [pytest.mark.unit, pytest.mark.windows_ci]

"""
Mock classes and functions.
"""


def dummy_function1() -> int:
    """Dummy function 1."""
    return 1


def dummy_function2() -> int:
    """Dummy function 2."""
    return 2


def dummy_wrapper(func):
    """Decorator for wrapping function."""

    @wraps(func)
    def wrapper():
        return func() + 1

    return wrapper


@dummy_wrapper
def wrapped_dummy_function3():
    """Dummy function 3."""
    return 3


@dummy_wrapper
def wrapped_dummy_function4():
    """Dummy function 4."""
    return 4


class DummyClass:
    """Dummy class."""

    def __init__(self):
        """Initialize dummy class."""
        self.a = 1
        self.b = 2


"""
Dummy configuration: Basic
"""


def double(x):
    """Dummy function."""
    return 2 * x


@configclass
class TensorProcessorCfg:
    params: dict[str, Any] = {"A": 1, "B": 2}


@configclass
class ViewerCfg:
    eye: list = [7.5, 7.5, 7.5]  # field missing on purpose
    lookat: list = field(default_factory=lambda: [0.0, 0.0, 0.0])


@configclass
class EnvCfg:
    num_envs: int = double(28)  # uses function for assignment
    episode_length: int = 2000
    viewer: ViewerCfg = ViewerCfg()


@configclass
class RobotDefaultStateCfg:
    pos = (0.0, 0.0, 0.0)  # type annotation missing on purpose (immutable)
    rot: tuple = (0.0, 0.0, 0.0, 1.0)  # xyzw format
    dof_pos: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dof_vel = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # type annotation missing on purpose (mutable)


@configclass
class BasicDemoCfg:
    """Dummy configuration class."""

    device_id: int = 0
    env: EnvCfg = EnvCfg()
    robot_default_state: RobotDefaultStateCfg = RobotDefaultStateCfg()
    list_config = [TensorProcessorCfg(), TensorProcessorCfg(params={"A": 3, "B": 4})]


@configclass
class BasicDemoPostInitCfg:
    """Dummy configuration class."""

    device_id: int = 0
    env: EnvCfg = EnvCfg()
    robot_default_state: RobotDefaultStateCfg = RobotDefaultStateCfg()

    def __post_init__(self):
        self.device_id = 1
        self.add_variable = 3


@configclass
class BasicDemoTorchCfg:
    """Dummy configuration class with a torch tensor ."""

    some_number: int = 0
    some_tensor: torch.Tensor = torch.Tensor([1, 2, 3])


"""
Dummy configuration to check type annotations ordering.
"""


@configclass
class TypeAnnotationOrderingDemoCfg:
    """Config class with type annotations."""

    anymal: RobotDefaultStateCfg = RobotDefaultStateCfg()
    unitree: RobotDefaultStateCfg = RobotDefaultStateCfg()
    franka: RobotDefaultStateCfg = RobotDefaultStateCfg()


@configclass
class NonTypeAnnotationOrderingDemoCfg:
    """Config class without type annotations."""

    anymal = RobotDefaultStateCfg()
    unitree = RobotDefaultStateCfg()
    franka = RobotDefaultStateCfg()


@configclass
class InheritedNonTypeAnnotationOrderingDemoCfg(NonTypeAnnotationOrderingDemoCfg):
    """Inherited config class without type annotations."""

    pass


@configclass
class MixedAnnotationOrderingDemoCfg:
    """Config class with type annotations on only some attributes."""

    plane = RobotDefaultStateCfg()
    robot = RobotDefaultStateCfg()
    peg: RobotDefaultStateCfg = RobotDefaultStateCfg()
    hole: RobotDefaultStateCfg = RobotDefaultStateCfg()
    camera = RobotDefaultStateCfg()
    light = RobotDefaultStateCfg()


@configclass
class InheritedMixedAnnotationOrderingDemoCfg(MixedAnnotationOrderingDemoCfg):
    """Inherited config class with type annotations on only some attributes."""

    table = RobotDefaultStateCfg()
    sensor: RobotDefaultStateCfg = RobotDefaultStateCfg()
    marker = RobotDefaultStateCfg()


"""
Dummy configuration: Inheritance
"""


@configclass
class ParentDemoCfg:
    """Dummy parent configuration with missing fields."""

    a: int = MISSING  # add new missing field
    b = 2  # type annotation missing on purpose
    c: RobotDefaultStateCfg = MISSING  # add new missing field
    m: RobotDefaultStateCfg = RobotDefaultStateCfg()  # Add class type with defaults
    j: list[str] = MISSING  # add new missing field
    i: list[str] = MISSING  # add new missing field
    func: Callable = MISSING  # add new missing field


@configclass
class ChildADemoCfg(ParentDemoCfg):
    """Dummy child configuration with missing fields."""

    func = dummy_function1  # set default value for missing field
    c = RobotDefaultStateCfg()  # set default value for missing field

    func_2: Callable = MISSING  # add new missing field
    d: int = MISSING  # add new missing field
    k: list[str] = ["c", "d"]
    e: ViewerCfg = MISSING  # add new missing field

    dummy_class = DummyClass

    def __post_init__(self):
        self.b = 3  # change value of existing field
        self.m.rot = (0.0, 0.0, 0.0, 2.0)  # change value of default (xyzw format)
        self.i = ["a", "b"]  # change value of existing field


@configclass
class ChildBDemoCfg(ParentDemoCfg):
    """Dummy child configuration to test inheritance across instances."""

    a = 100  # set default value for missing field
    j = ["3", "4"]  # set default value for missing field

    def __post_init__(self):
        self.b = 8  # change value of existing field
        self.i = ["1", "2"]  # change value of existing field


@configclass
class ChildChildDemoCfg(ChildADemoCfg):
    """Dummy child configuration with missing fields."""

    func_2 = dummy_function2
    d = 2  # set default value for missing field

    def __post_init__(self):
        """Post initialization function."""
        super().__post_init__()
        self.b = 4  # set default value for missing field
        self.f = "new"  # add new missing field


"""
Configuration with class inside.
"""


@configclass
class DummyClassCfg:
    """Dummy class configuration with class type."""

    class_name_1: type = DummyClass
    class_name_2: type[DummyClass] = DummyClass
    class_name_3 = DummyClass
    class_name_4: ClassVar[type[DummyClass]] = DummyClass

    b: str = "dummy"


"""
Configuration with nested classes.
"""


@configclass
class OutsideClassCfg:
    """Outermost dummy configuration."""

    @configclass
    class InsideClassCfg:
        """Inner dummy configuration."""

        @configclass
        class InsideInsideClassCfg:
            """Dummy configuration with class type."""

            u: list[int] = [1, 2, 3]

        class_type: type = DummyClass
        b: str = "dummy"

    inside: InsideClassCfg = InsideClassCfg()
    x: int = 20

    def __post_init__(self):
        self.inside.b = "dummy_changed"


"""
Dummy configuration: Functions
"""


@configclass
class FunctionsDemoCfg:
    """Dummy configuration class with functions as attributes."""

    func = dummy_function1
    wrapped_func = wrapped_dummy_function3
    func_in_dict = {"func": dummy_function1}


@configclass
class FunctionImplementedDemoCfg:
    """Dummy configuration class with functions as attributes."""

    func = dummy_function1
    a: int = 5
    k = 100.0

    def set_a(self, a: int):
        self.a = a


@configclass
class ClassFunctionImplementedDemoCfg:
    """Dummy configuration class with function members defined in the class."""

    a: int = 5

    @property
    def a_proxy(self) -> int:
        return self.a

    @a_proxy.setter
    def a_proxy(self, value: int):
        self.a = value

    @property
    def unread_at_construction(self) -> int:
        raise AssertionError("construction must not read properties")

    def instance_method(self):
        print("Value of a: ", self.a)

    @classmethod
    def class_method(cls, value: int) -> ClassFunctionImplementedDemoCfg:
        return cls(a=value)


@configclass
class ClassFunctionImplementedChildDemoCfg(ClassFunctionImplementedDemoCfg):
    """Dummy configuration class inheriting the read-only property of its parent."""


"""
Dummy configuration: Nested dictionaries
"""


@configclass
class NestedDictAndListCfg:
    """Dummy configuration class with nested dictionaries and lists."""

    dict_1: dict = {"dict_2": {"func": dummy_function1}}
    list_1: list[EnvCfg] = [EnvCfg(), EnvCfg()]


"""
Dummy configuration: Missing attributes
"""


@configclass
class MissingParentDemoCfg:
    """Dummy parent configuration with missing fields."""

    a: int = MISSING

    @configclass
    class InsideClassCfg:
        """Inner dummy configuration."""

        @configclass
        class InsideInsideClassCfg:
            """Inner inner dummy configuration."""

            a: str = MISSING

        inside: str = MISSING
        inside_dict = {"a": MISSING}
        inside_nested_dict = {"a": {"b": "hello", "c": MISSING, "d": InsideInsideClassCfg()}}
        inside_tuple = (10, MISSING, 20)
        inside_list = [MISSING, MISSING, 2]

    b: InsideClassCfg = InsideClassCfg()


@configclass
class MissingChildDemoCfg(MissingParentDemoCfg):
    """Dummy child configuration with missing fields."""

    c: Callable = MISSING
    d: int | None = None
    e: dict = {}


"""
Test solutions: Basic
"""

basic_demo_cfg_correct = {
    "env": {"num_envs": 56, "episode_length": 2000, "viewer": {"eye": [7.5, 7.5, 7.5], "lookat": [0.0, 0.0, 0.0]}},
    "robot_default_state": {
        "pos": (0.0, 0.0, 0.0),
        "rot": (0.0, 0.0, 0.0, 1.0),
        "dof_pos": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "dof_vel": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    },
    "device_id": 0,
    "list_config": [{"params": {"A": 1, "B": 2}}, {"params": {"A": 3, "B": 4}}],
}

basic_demo_cfg_change_correct = {
    "env": {"num_envs": 22, "episode_length": 2000, "viewer": {"eye": (2.0, 2.0, 2.0), "lookat": [0.0, 0.0, 0.0]}},
    "robot_default_state": {
        "pos": (0.0, 0.0, 0.0),
        "rot": (0.0, 0.0, 0.0, 1.0),
        "dof_pos": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "dof_vel": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    },
    "device_id": 0,
    "list_config": [{"params": {"A": 1, "B": 2}}, {"params": {"A": 3, "B": 4}}],
}

basic_demo_cfg_change_with_none_correct = {
    "env": {"num_envs": 22, "episode_length": 2000, "viewer": None},
    "robot_default_state": {
        "pos": (0.0, 0.0, 0.0),
        "rot": (0.0, 0.0, 0.0, 1.0),
        "dof_pos": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "dof_vel": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    },
    "device_id": 0,
    "list_config": [{"params": {"A": 1, "B": 2}}, {"params": {"A": 3, "B": 4}}],
}

basic_demo_cfg_change_with_tuple_correct = {
    "env": {"num_envs": 56, "episode_length": 2000, "viewer": {"eye": [7.5, 7.5, 7.5], "lookat": [0.0, 0.0, 0.0]}},
    "robot_default_state": {
        "pos": (0.0, 0.0, 0.0),
        "rot": (0.0, 0.0, 0.0, 1.0),
        "dof_pos": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "dof_vel": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    },
    "device_id": 0,
    "list_config": [{"params": {"A": -1, "B": -2}}, {"params": {"A": -3, "B": -4}}],
}

basic_demo_cfg_nested_dict_and_list = {
    "dict_1": {
        "dict_2": {"func": "test_configclass:dummy_function2"},
    },
    "list_1": [
        {"num_envs": 23, "episode_length": 3000, "viewer": {"eye": [5.0, 5.0, 5.0], "lookat": [0.0, 0.0, 0.0]}},
        {"num_envs": 24, "episode_length": 2000, "viewer": {"eye": [6.0, 6.0, 6.0], "lookat": [0.0, 0.0, 0.0]}},
    ],
}

basic_demo_post_init_cfg_correct = {
    "env": {"num_envs": 56, "episode_length": 2000, "viewer": {"eye": [7.5, 7.5, 7.5], "lookat": [0.0, 0.0, 0.0]}},
    "robot_default_state": {
        "pos": (0.0, 0.0, 0.0),
        "rot": (0.0, 0.0, 0.0, 1.0),
        "dof_pos": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "dof_vel": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    },
    "device_id": 1,
    "add_variable": 3,
}

"""
Test solutions: Functions
"""

functions_demo_cfg_correct = {
    "func": "test_configclass:dummy_function1",
    "wrapped_func": "test_configclass:wrapped_dummy_function3",
    "func_in_dict": {"func": "test_configclass:dummy_function1"},
}

functions_demo_cfg_for_updating = {
    "func": "test_configclass:dummy_function2",
    "wrapped_func": "test_configclass:wrapped_dummy_function4",
    "func_in_dict": {"func": "test_configclass:dummy_function2"},
}

"""
Test solutions: Missing attributes
"""

validity_expected_fields = [
    "a",
    "b.inside",
    "b.inside_dict.a",
    "b.inside_nested_dict.a.c",
    "b.inside_nested_dict.a.d.a",
    "b.inside_tuple[1]",
    "b.inside_list[0]",
    "b.inside_list[1]",
    "c",
]

"""
Test fixtures.
"""


def test_dict_conversion():
    """Test dictionary conversion of configclass instance."""
    cfg = BasicDemoCfg()
    # dataclass function
    assert asdict(cfg) == basic_demo_cfg_correct
    assert asdict(cfg.env) == basic_demo_cfg_correct["env"]
    # utility function
    assert to_dict(cfg) == basic_demo_cfg_correct
    assert to_dict(cfg.env) == basic_demo_cfg_correct["env"]
    # internal function
    assert cfg.to_dict() == basic_demo_cfg_correct
    assert cfg.env.to_dict() == basic_demo_cfg_correct["env"]

    torch_cfg = BasicDemoTorchCfg()
    torch_cfg_dict = torch_cfg.to_dict()
    # We have to do a manual check because torch.Tensor does not work with assertDictEqual.
    assert torch_cfg_dict["some_number"] == 0
    assert torch.all(torch_cfg_dict["some_tensor"] == torch.tensor([1, 2, 3]))


def test_dict_conversion_order():
    """Tests that order is conserved when converting to dictionary."""
    true_outer_order = ["device_id", "env", "robot_default_state", "list_config"]
    true_env_order = ["num_envs", "episode_length", "viewer"]
    # create config
    cfg = BasicDemoCfg()
    # check ordering
    assert list(cfg.__dict__.keys()) == true_outer_order
    assert list(cfg.env.__dict__.keys()) == true_env_order
    # convert config to dictionary
    cfg_dict = to_dict(cfg)
    # check ordering
    assert list(cfg_dict.keys()) == true_outer_order
    assert list(cfg_dict["env"].keys()) == true_env_order


def test_config_update_via_constructor():
    """Test updating configclass through initialization."""
    cfg = BasicDemoCfg(env=EnvCfg(num_envs=22, viewer=ViewerCfg(eye=(2.0, 2.0, 2.0))))
    assert asdict(cfg) == basic_demo_cfg_change_correct


def test_config_update_dict():
    """Test updating configclass using dictionary."""
    cfg = BasicDemoCfg()
    cfg_dict = {"env": {"num_envs": 22, "viewer": {"eye": (2.0, 2.0, 2.0)}}}
    update_from_dict(cfg, cfg_dict)
    assert asdict(cfg) == basic_demo_cfg_change_correct

    # check types are also correct
    assert isinstance(cfg.env.viewer, ViewerCfg)
    assert isinstance(cfg.env.viewer.eye, tuple)

    # the configclass method applies the same update
    cfg2 = BasicDemoCfg()
    cfg2.from_dict(cfg_dict)
    assert cfg2.to_dict() == basic_demo_cfg_change_correct


def test_config_update_dict_replaces_scalar_types():
    """Scalar overrides do not infer a schema from stored values or annotations."""

    @configclass
    class ScalarCfg:
        seed: int | None = None
        mode: int | str = 1
        count: int = 1

    cfg = ScalarCfg()
    update_from_dict(cfg, {"seed": 42, "mode": "auto", "count": "unchecked"})

    assert cfg.seed == 42
    assert cfg.mode == "auto"
    assert cfg.count == "unchecked"


def test_config_update_dict_with_none():
    """Test updating configclass using a dictionary that contains None."""
    cfg = BasicDemoCfg()
    cfg_dict = {"env": {"num_envs": 22, "viewer": None}}
    update_from_dict(cfg, cfg_dict)
    assert asdict(cfg) == basic_demo_cfg_change_with_none_correct


@pytest.mark.parametrize("container_type", [list, tuple])
def test_config_update_dict_tuple(container_type):
    """Sequence updates preserve config objects and apply scalar changes for lists and tuples."""
    cfg = BasicDemoCfg()
    original_configs = list(cfg.list_config)
    cfg.list_config = container_type([*original_configs, 1])
    cfg_dict = {"list_config": [{"params": {"A": -1, "B": -2}}, {"params": {"A": -3, "B": -4}}, 9]}
    cfg.from_dict(cfg_dict)
    expected = {
        **basic_demo_cfg_change_with_tuple_correct,
        "list_config": container_type([*basic_demo_cfg_change_with_tuple_correct["list_config"], 9]),
    }
    assert asdict(cfg) == expected
    assert isinstance(cfg.list_config, container_type)
    assert all(actual is original for actual, original in zip(cfg.list_config, original_configs))


def test_config_update_nested_dict():
    """Test updating configclass with sub-dictionaries."""
    cfg = NestedDictAndListCfg()
    cfg_dict = {
        "dict_1": {"dict_2": {"func": "test_configclass:dummy_function2"}},
        "list_1": [
            {"num_envs": 23, "episode_length": 3000, "viewer": {"eye": [5.0, 5.0, 5.0]}},
            {"num_envs": 24, "viewer": {"eye": [6.0, 6.0, 6.0]}},
        ],
    }
    update_from_dict(cfg, cfg_dict)
    assert asdict(cfg) == basic_demo_cfg_nested_dict_and_list

    # check types are also correct
    assert isinstance(cfg.list_1[0], EnvCfg)
    assert isinstance(cfg.list_1[1], EnvCfg)
    assert isinstance(cfg.list_1[0].viewer, ViewerCfg)
    assert isinstance(cfg.list_1[1].viewer, ViewerCfg)


def test_wrap_resolvable_strings_handles_cyclic_containers():
    """Cyclic container graphs in config values should not recurse forever."""

    @configclass
    class CyclicContainerCfg:
        payload: dict[str, Any] = field(default_factory=dict)

        def __post_init__(self):
            cycle = {}
            cycle["self"] = cycle
            cycle["tuple"] = (cycle, {"back": cycle})
            self.payload = cycle

    cfg = CyclicContainerCfg()

    assert cfg.payload["self"] is cfg.payload
    assert cfg.payload["tuple"][0] is cfg.payload
    assert cfg.payload["tuple"][1]["back"] is cfg.payload


def test_frozen_dataclass_fields_are_accepted():
    """Frozen dataclasses are accepted and rebuilt when a callable string is wrapped; plain ones are updated."""

    @plain_dataclass(frozen=True)
    class Point:
        x: float

    @plain_dataclass
    class Target:
        func: str = "math:sqrt"

    @plain_dataclass(frozen=True)
    class FrozenOptions:
        callback: str = "collections:Counter.update"

    @configclass
    class HoldsDataclassesCfg:
        value: Any = None
        values: list[Any] = field(default_factory=list)
        named: dict[str, Any] = field(default_factory=dict)

    options = FrozenOptions()
    cfg = HoldsDataclassesCfg(
        value=Point(1.0), values=[Point(2.0), options, options], named={"a": Point(3.0), "b": Target(), "c": options}
    )

    assert cfg.value == Point(1.0)
    assert cfg.values[0] == Point(2.0)
    assert cfg.named["a"] == Point(3.0)
    assert isinstance(cfg.named["b"].func, ResolvableString)
    assert isinstance(cfg.values[1].callback, ResolvableString)
    assert cfg.values[1] is cfg.values[2]
    assert isinstance(cfg.named["c"].callback, ResolvableString)
    assert type(options.callback) is str


@pytest.mark.parametrize("decorate", [configclass, plain_dataclass])
def test_dir_resolution_uses_declaring_class_for_inherited_field(decorate):
    """{DIR} expansion should use the field declaring class, not subclass module."""

    @decorate
    class _BaseCfg:
        class_type: type | str = "{DIR}.base_mod:BaseSymbol"

    @decorate
    class _ChildCfg(_BaseCfg):
        extra: type | str = "{DIR}.child_mod:ChildSymbol"

    # Simulate subclass declared in a different package than the parent config.
    _BaseCfg.__module__ = "test_pkg.parent.base_cfg"
    _ChildCfg.__module__ = "other_pkg.child.child_cfg"

    @configclass
    class HolderCfg:
        value: Any = None

    cfg = HolderCfg(value=_ChildCfg()).value

    assert isinstance(cfg.class_type, ResolvableString)
    assert str(cfg.class_type) == "test_pkg.parent.base_mod:BaseSymbol"
    # a field declared on the subclass resolves against the subclass module
    assert str(cfg.extra) == "other_pkg.child.child_mod:ChildSymbol"

    shared = ["{DIR}.handlers:run"]
    cfg = HolderCfg(value=_ChildCfg(class_type=shared, extra=shared)).value
    assert str(cfg.class_type[0]) == "test_pkg.parent.handlers:run"
    assert str(cfg.extra[0]) == "other_pkg.child.handlers:run"

    # an undecorated subclass still resolves against the declarers
    class _PlainCfg(_ChildCfg):
        pass

    _PlainCfg.__module__ = "__main__"
    plain_cfg = HolderCfg(value=_PlainCfg()).value
    assert str(plain_cfg.class_type) == "test_pkg.parent.base_mod:BaseSymbol"
    assert str(plain_cfg.extra) == "other_pkg.child.child_mod:ChildSymbol"


def test_config_update_different_iterable_lengths():
    """Iterables are whole replaced, even if their lengths are different."""

    # original cfg has length-6 tuple and list
    cfg = RobotDefaultStateCfg()
    assert cfg.dof_pos == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert cfg.dof_vel == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    # patch uses different lengths
    patch = {
        "dof_pos": (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),  # longer tuple
        "dof_vel": [9.0, 8.0, 7.0],  # shorter list
    }

    # should not raise
    update_from_dict(cfg, patch)

    # whole sequences are replaced
    assert cfg.dof_pos == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
    assert cfg.dof_vel == [9.0, 8.0, 7.0]


def test_config_update_dict_using_post_init():
    cfg = BasicDemoPostInitCfg()
    assert cfg.to_dict() == basic_demo_post_init_cfg_correct


def test_invalid_update_key():
    """Test invalid key update."""
    cfg = BasicDemoCfg()
    cfg_dict = {"env": {"num_envs": 22, "viewer": {"pos": (2.0, 2.0, 2.0)}}}
    with pytest.raises(KeyError):
        update_from_dict(cfg, cfg_dict)


def test_alter_values_multiple_instances():
    """Test alterations in multiple instances of the same configclass."""
    # create two config instances
    cfg1 = BasicDemoCfg()
    cfg2 = BasicDemoCfg()

    # alter configurations
    cfg1.env.num_envs = 22  # immutable data: int
    cfg1.env.viewer.eye[0] = 1.0  # mutable data: list
    cfg1.env.viewer.lookat[2] = 12.0  # mutable data: list
    cfg1.robot_default_state.dof_vel[0] = 3.0  # mutable data: list in a nested config

    # check variables
    # values should be different
    assert cfg1.env.num_envs != cfg2.env.num_envs
    assert cfg1.env.viewer.eye != cfg2.env.viewer.eye
    assert cfg1.env.viewer.lookat != cfg2.env.viewer.lookat
    assert cfg2.robot_default_state.dof_vel == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    # mutable -- variables are different ids
    assert id(cfg1.env.viewer.eye) != id(cfg2.env.viewer.eye)
    assert id(cfg1.env.viewer.lookat) != id(cfg2.env.viewer.lookat)
    # immutable -- altered variables are different ids
    assert id(cfg1.env.num_envs) != id(cfg2.env.num_envs)


def test_borrowed_field_preserves_identity_without_changing_ordinary_copying():
    @configclass
    class NativeCfg(ViewerCfg):
        handle: object = field(kw_only=True, metadata={"copy": False})
        cfg: int = 0

    handle = object()
    cfg = NativeCfg(handle=handle)
    assert cfg.handle is handle
    for copied in (cfg.copy(), clone(cfg), cfg.replace(eye=[1.0, 2.0, 3.0]), replace(cfg, eye=[1.0, 2.0, 3.0])):
        assert type(copied) is NativeCfg
        assert copied.handle is handle
        assert copied.eye is not cfg.eye
        assert copied.lookat is not cfg.lookat
    assert replace(cfg, cfg=1).cfg == 1
    assert cfg.cfg == 0


@pytest.mark.parametrize(
    "copy_cfg", [replace, lambda cfg, **changes: cfg.replace(**changes)], ids=["function", "method"]
)
def test_alter_values_multiple_instances_wth_replace(copy_cfg):
    """Test alterations in multiple instances through replace function."""
    # create two config instances
    cfg1 = BasicDemoCfg()
    cfg2 = copy_cfg(cfg1, device_id=1)
    assert cfg2.to_dict() == {**cfg1.to_dict(), "device_id": 1}

    # alter configurations
    cfg1.env.num_envs = 22  # immutable data: int
    cfg1.env.viewer.eye[0] = 1.0  # mutable data: list
    cfg1.env.viewer.lookat[2] = 12.0  # mutable data: list

    # check variables
    # values should be different
    assert cfg1.env.num_envs != cfg2.env.num_envs
    assert cfg1.env.viewer.eye != cfg2.env.viewer.eye
    assert cfg1.env.viewer.lookat != cfg2.env.viewer.lookat
    # mutable -- variables are different ids
    assert id(cfg1.env.viewer.eye) != id(cfg2.env.viewer.eye)
    assert id(cfg1.env.viewer.lookat) != id(cfg2.env.viewer.lookat)
    # immutable -- altered variables are different ids
    assert id(cfg1.env.num_envs) != id(cfg2.env.num_envs)
    assert id(cfg1.device_id) != id(cfg2.device_id)


def test_configclass_mixed_type_annotations_ordering():
    """Checks that declaration order is preserved when only some attributes have type annotations.

    Reference: https://github.com/isaac-sim/IsaacLab/issues/1949
    """
    cfg = MixedAnnotationOrderingDemoCfg()
    expected_order = ["plane", "robot", "peg", "hole", "camera", "light"]

    # check ordering of attributes and dictionary conversion
    assert list(cfg.__dict__.keys()) == expected_order
    assert list(cfg.to_dict().keys()) == expected_order

    # check ordering with inheritance: parent fields first, then child fields in declaration order
    cfg_inherited = InheritedMixedAnnotationOrderingDemoCfg()
    expected_inherited_order = expected_order + ["table", "sensor", "marker"]

    assert list(cfg_inherited.__dict__.keys()) == expected_inherited_order
    assert list(cfg_inherited.to_dict().keys()) == expected_inherited_order

    # all-annotated, unannotated, and inherited unannotated declarations keep the same order
    for cfg_cls in (
        TypeAnnotationOrderingDemoCfg,
        NonTypeAnnotationOrderingDemoCfg,
        InheritedNonTypeAnnotationOrderingDemoCfg,
    ):
        assert list(cfg_cls().__dict__.keys()) == ["anymal", "unitree", "franka"]


def test_functions_config():
    """Tests having functions as values in the configuration instance."""
    cfg = FunctionsDemoCfg()
    # check types
    assert type(cfg).__annotations__["func"] is type(dummy_function1)
    assert type(cfg).__annotations__["wrapped_func"] is type(wrapped_dummy_function3)
    assert type(cfg).__annotations__["func_in_dict"] is dict
    # check calling
    assert cfg.func() == 1
    assert cfg.wrapped_func() == 4
    assert cfg.func_in_dict["func"]() == 1

    cfg = FunctionsDemoCfg(func="collections:Counter.update")
    assert isinstance(cfg.func, ResolvableString)
    counter = Counter()
    cfg.func(counter, {"value": 2})
    assert counter["value"] == 2


def test_class_function_impl_config():
    """Tests having class function defined in the class instance."""
    cfg = ClassFunctionImplementedDemoCfg()

    # check that the annotations are correct
    assert type(cfg).__annotations__ == {"a": "int"}

    # check value is correct and settable through the property
    assert cfg.a == 5
    assert cfg.a_proxy == 5
    cfg.a_proxy = 10
    assert cfg.a == 10
    assert cfg.a_proxy == 10
    assert ClassFunctionImplementedChildDemoCfg(a=4).a == 4

    function_cfg = FunctionImplementedDemoCfg()
    assert function_cfg.a == 5
    function_cfg.set_a(10)
    assert function_cfg.a == 10

    # class methods survive the post-init copy
    assert cfg.class_method(20).a == 20


def test_native_callable_defaults_round_trip():
    """Native functions and classes work as configurable operations both directly and inside a pipeline."""

    @configclass
    class TransformCfg:
        transform = torch.sin
        dtype = int
        steps = [(torch.sin, int)]

    cfg = TransformCfg()
    data = TransformCfg(transform=torch.cos, dtype=float, steps=[(torch.cos, float), (0.5, None)]).to_dict()
    assert data["steps"][0] == (data["transform"], data["dtype"])
    assert all(isinstance(ref, str) for ref in data["steps"][0])
    cfg.from_dict(data)
    transform, dtype = cfg.steps[0]
    assert transform(torch.tensor(0.0)) == cfg.transform(torch.tensor(0.0)) == 1.0
    assert dtype("1.5") == cfg.dtype("1.5") == 1.5

    cfg.from_dict({"steps": [(None, 0.5), ("torch:sin", "cuda:0")]})
    assert cfg.steps[0] == (None, 0.5)
    assert cfg.steps[1][0](torch.tensor(0.0)) == 0 and type(cfg.steps[1][1]) is str


def test_dict_conversion_functions_config():
    """Tests conversion of config with functions into dictionary."""
    cfg = FunctionsDemoCfg()
    cfg_dict = to_dict(cfg)
    assert cfg_dict["func"] == functions_demo_cfg_correct["func"]
    assert cfg_dict["wrapped_func"] == functions_demo_cfg_correct["wrapped_func"]
    assert cfg_dict["func_in_dict"]["func"] == functions_demo_cfg_correct["func_in_dict"]["func"]


def test_update_functions_config_with_functions():
    """Tests updating config with functions."""
    cfg = FunctionsDemoCfg()
    # update config
    update_from_dict(cfg, functions_demo_cfg_for_updating)
    # check calling
    assert cfg.func() == 2
    assert cfg.wrapped_func() == 5
    assert cfg.func_in_dict["func"]() == 2


def test_missing_type_in_config():
    """Tests missing type annotation in config.

    Should complain that 'c' is missing type annotation since it cannot be inferred
    from 'MISSING' value.
    """
    with pytest.raises(TypeError):

        @configclass
        class MissingTypeDemoCfg:
            a: int = 1
            b = 2
            c = MISSING


def test_missing_default_value_in_config():
    """Tests missing default value in config.

    Should complain that 'a' is missing default value since it cannot be inferred
    from type annotation.
    """
    with pytest.raises(ValueError):

        @configclass
        class MissingTypeDemoCfg:
            a: int
            b = 2


def test_config_inheritance_independence():
    """Tests that subclass instantions have fully unique members,
    rather than references to members of the parent class"""
    # instantiate two classes which inherit from a shared parent,
    # but which will differently modify their members in their
    # __init__ and  __post_init__
    cfg_a = ChildADemoCfg()
    cfg_b = ChildBDemoCfg()

    # Test various combinations of initialization
    # and defaults across inherited members in
    # instances to verify independence between the subclasses
    assert isinstance(cfg_a.a, type(MISSING))
    assert cfg_b.a == 100
    assert cfg_a.b == 3
    assert cfg_b.b == 8
    assert cfg_a.c == RobotDefaultStateCfg()
    assert isinstance(cfg_b.c, type(MISSING))
    assert cfg_a.m.rot == (0.0, 0.0, 0.0, 2.0)
    assert cfg_b.m.rot == (0.0, 0.0, 0.0, 1.0)
    assert isinstance(cfg_a.j, type(MISSING))
    assert cfg_b.j == ["3", "4"]
    assert cfg_a.i == ["a", "b"]
    assert cfg_b.i == ["1", "2"]
    assert cfg_a.func == dummy_function1
    assert isinstance(cfg_b.func, type(MISSING))

    # Explicitly assert that members are not the same object
    # for different levels and kinds of data types
    assert cfg_a.m != cfg_b.m
    assert cfg_a.m.rot != cfg_b.m.rot
    assert cfg_a.i != cfg_b.i
    assert cfg_a.b != cfg_b.b


def test_inherited_hook_isolates_input_once():
    """Adding config subclasses must not repeatedly copy an already isolated input."""

    class Payload:
        copies = 0

        def __deepcopy__(self, memo):
            result = Payload()
            result.copies = self.copies + 1
            return result

    class Base:
        def __post_init__(self):
            self.callback = "math:sqrt"

    @configclass
    class Parent(Base):
        payload: Payload = None

    @configclass
    class Child(Parent):
        pass

    original = Payload()
    cfg = Child(payload=original)
    assert cfg.payload is not original
    assert cfg.payload.copies == 1
    assert cfg.callback(9) == 3


def test_config_double_inheritance():
    """Tests that inheritance works properly when inheriting twice."""
    # check variables
    cfg = ChildChildDemoCfg(a=20, d=3, e=ViewerCfg(), j=["c", "d"])

    assert cfg.func == dummy_function1
    assert cfg.func_2 == dummy_function2
    assert cfg.a == 20
    assert cfg.d == 3
    assert cfg.j == ["c", "d"]

    # check post init
    assert cfg.b == 4
    assert cfg.f == "new"
    assert cfg.i == ["a", "b"]


def test_config_with_class_type(monkeypatch):
    """Tests that configclass works properly with class type."""

    cfg = DummyClassCfg()

    # since python 3.10, annotations are stored as strings
    annotations = {k: eval(v) if isinstance(v, str) else v for k, v in type(cfg).__annotations__.items()}
    # check types
    assert annotations["class_name_1"] is type
    assert annotations["class_name_2"] == type[DummyClass]
    assert annotations["class_name_3"] == type[DummyClass]
    assert annotations["class_name_4"] is ClassVar[type[DummyClass]]
    # check values
    assert cfg.class_name_1 == DummyClass
    assert cfg.class_name_2 == DummyClass
    assert cfg.class_name_3 == DummyClass
    assert cfg.class_name_4 == DummyClass
    assert cfg.b == "dummy"

    monkeypatch.setattr(DummyClass, "required", MISSING, raising=False)
    with pytest.raises(TypeError, match=r"class_name_1\.required"):
        cfg.validate()


@pytest.mark.parametrize("lazy", [False, True])
def test_instantiate(monkeypatch, lazy):
    """Construction forwards the original cfg and arguments, including lazy class references."""

    class Component:
        def __init__(self, cfg, dependency, *, value):
            self.cfg, self.dependency, self.value = cfg, dependency, value

    monkeypatch.setattr(sys.modules[__name__], "Component", Component, raising=False)

    @configclass
    class ComponentCfg:
        class_type: type | str = f"{__name__}:Component" if lazy else Component

    cfg, dependency = ComponentCfg(), object()
    instance = instantiate(cfg, dependency, value=42)
    assert isinstance(instance, Component)
    assert instance.cfg is cfg and instance.dependency is dependency
    assert instance.value == 42
    with pytest.raises(TypeError):
        instantiate(cfg)


def test_nested_config_class_declarations():
    """Tests that configclass works properly with nested class class declarations."""

    cfg = OutsideClassCfg()

    # check types
    assert "InsideClassCfg" not in OutsideClassCfg.__annotations__
    assert "InsideInsideClassCfg" not in OutsideClassCfg.InsideClassCfg.__annotations__
    # check values
    assert cfg.inside.class_type == DummyClass
    assert cfg.inside.b == "dummy_changed"
    assert cfg.x == 20


def test_config_dumping(tmp_path):
    """Check that config dumping works properly."""

    # file for dumping
    filename = os.path.join(tmp_path, "configclass", "test_config.yaml")

    # create config
    cfg = ChildADemoCfg(a=20, d=3, e=ViewerCfg(), j=["c", "d"])

    # save config
    dump_yaml(filename, cfg)
    # load config
    cfg_loaded = load_yaml(filename)
    # check dictionaries are the same
    assert list(cfg.to_dict().keys()) == list(cfg_loaded.keys())
    assert cfg.to_dict() == cfg_loaded

    # save config with sorted order won't work!
    # save config
    dump_yaml(filename, cfg, sort_keys=True)
    # load config
    cfg_loaded = load_yaml(filename)
    # check dictionaries are the same
    assert list(cfg.to_dict().keys()) != list(cfg_loaded.keys())
    assert cfg.to_dict() == cfg_loaded


@pytest.mark.parametrize("validate_cfg", [validate, lambda cfg: cfg.validate()], ids=["function", "method"])
def test_validity(validate_cfg):
    """Check that invalid configurations raise errors."""

    cfg = MissingChildDemoCfg()

    with pytest.raises(TypeError) as context:
        validate_cfg(cfg)

    # check that the expected missing fields are in the error message
    error_message = str(context.value)
    for elem in validity_expected_fields:
        assert elem in error_message

    # check that no more than the expected missing fields are in the error message
    assert len(error_message.split("\n")) - 2 == len(validity_expected_fields)


@pytest.mark.parametrize("validate_cfg", [validate, lambda cfg: cfg.validate()], ids=["function", "method"])
def test_nested_configclass_custom_validation(validate_cfg):
    """Nested configclasses run their validation hooks even when callable."""

    @configclass
    class ChildCfg:
        value: int = 0

        def __call__(self) -> int:
            return self.value

        def validate_config(self) -> None:
            if self.value == 0:
                raise ValueError("nested validation ran")

    @configclass
    class ParentCfg:
        child: ChildCfg = ChildCfg()

    with pytest.raises(ValueError, match="nested validation ran"):
        validate_cfg(ParentCfg())


def test_nested_non_configclass_custom_validation_is_not_called():
    """Stateful callables hold configuration data but do not own configclass hooks."""

    class Child:
        def __init__(self):
            self.path = MISSING

        def __call__(self) -> str:
            return self.path

        def validate_config(self) -> None:
            raise ValueError("must not run")

    @configclass
    class ParentCfg:
        child: Child = Child()

    cfg = ParentCfg()
    with pytest.raises(TypeError, match=r"child\.path"):
        validate(cfg)
    cfg.child.path = "states.pt"
    assert validate(cfg) == []


def test_validation_enters_objects_that_refer_to_themselves_once(monkeypatch):
    """Visit cyclic data once and leave callable implementation state opaque."""
    monkeypatch.setattr(dummy_function1, "module", {"internal": MISSING}, raising=False)

    class Node:
        def __init__(self):
            self.node = self

    @configclass
    class ParentCfg:
        node: Node = Node()
        compute: Callable = dummy_function1

    cfg = ParentCfg()
    cfg.node._runtime = MISSING
    cfg.node.module = ModuleType("runtime")
    cfg.node.module.internal = MISSING
    shared = []
    cfg.node.children = {"left": shared, "right": shared}
    shared.append(cfg.node.children)
    assert validate(cfg) == []
    shared.append(MISSING)
    with pytest.raises(TypeError) as error:
        validate(cfg)
    assert "node.children.left[1]" in str(error.value)
    assert "node.children.right[1]" not in str(error.value)


@pytest.mark.skipif(sys.implementation.name != "cpython", reason="Measures CPython allocation counts")
def test_config_items_limits_retained_allocations_for_fresh_config_types():
    """Traversing fresh non-mapping types should avoid per-type allocation growth."""
    configs = [type(f"Config{index}", (), {})() for index in range(256)]
    for cfg in configs:
        vars(cfg)["value"] = 1

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        before = gc.get_count()[0]
        total = sum(value for cfg in configs for _, value in config_items(cfg))
        retained = gc.get_count()[0] - before
    finally:
        if gc_was_enabled:
            gc.enable()

    assert total == len(configs)
    assert retained < len(configs), f"Config traversal retained {retained} allocations for {len(configs)} types"


def test_walk_config_traverses_registered_mapping_with_dynamic_items():
    class VirtualMapping:
        def __init__(self, values):
            self._values = values

        def __getitem__(self, key):
            return self._values[key]

        def __iter__(self):
            return iter(self._values)

        def __len__(self):
            return len(self._values)

        def __getattr__(self, name):
            return getattr(self._values, name)

    Mapping.register(VirtualMapping)
    cfg = VirtualMapping({"child": 3})

    assert list(walk_config(cfg)) == [("child", 3), ("", cfg)]


def test_walk_config_ignores_items_property_on_non_mapping():
    class Config:
        child = 0

        @property
        def items(self):
            raise AssertionError("Config traversal must not evaluate this property")

    cfg = Config()
    cfg.child = 3

    assert list(walk_config(cfg)) == [("child", 3), ("", cfg)]


def test_config_graph_preserves_aliases_and_cycles_across_selections():
    """Equal values with different sharing must not reuse a validation result."""
    branch = object()
    shared = []
    options = {"shared": [shared, shared], "distinct": [[], []], "same": [[], []]}
    root = {"values": branch}
    root["back"] = root
    graph = ConfigGraph(root, lambda node: options if node is branch else None)

    def select(name):
        return graph.select(lambda node, path, fields: fields[name])

    key, choices = select("shared")
    assert key != select("distinct")[0] == select("same")[0]
    first = graph.materialize(choices)
    second = graph.materialize(choices)
    first["values"][0].append(1)
    assert first["back"] is first
    assert first["values"][1] == [1]
    assert second["values"] == [[], []]
    assert shared == []


def test_validation_does_not_expand_aliases_of_complete_subgraphs():
    """Shared subgraphs must not multiply the work of validating a complete config."""

    class Values(dict):
        reads = 0

        def items(self):
            self.reads += 1
            return super().items()

    @configclass
    class Root:
        branches: dict = {}

    cfg = Root()
    leaf = Values()
    shared = leaf
    for _ in range(8):
        shared = [shared, shared]
    cfg.branches["complete"] = shared
    assert cfg.validate() == []
    assert leaf.reads == 1

    cfg.branches["missing"] = MISSING
    with pytest.raises(TypeError, match=r"branches\.missing"):
        cfg.validate()
    assert leaf.reads == 2


def test_missing_fields_precede_nested_custom_validation():
    """Missing-field reporting remains the first validation phase for the whole tree."""

    @configclass
    class ChildCfg:
        def validate_config(self) -> None:
            raise ValueError("must run only after missing-field checks")

    @configclass
    class ParentCfg:
        child: ChildCfg = ChildCfg()
        _required: int = MISSING

    cfg = ParentCfg()
    assert cfg.validate(prefix="env") == ["env._required"]
    with pytest.raises(TypeError, match="_required"):
        validate(cfg)


# =============================================================================
# Tests: checked_apply
# =============================================================================


def test_checked_apply_forwards_all_fields():
    """checked_apply forwards every declared field on src onto target."""
    from isaaclab.utils import checked_apply

    @configclass
    class WrapperCfg:
        gap: float = 0.01
        margin: float = 0.0

    @plain_dataclass
    class UpstreamLike:
        gap: float = 99.0
        margin: float = 99.0
        unrelated: str = "keep me"

    src = WrapperCfg(margin=0.005)
    target = UpstreamLike()
    checked_apply(src, target)

    assert target.gap == 0.01
    assert target.margin == 0.005
    # fields not declared on src are not touched
    assert target.unrelated == "keep me"


def test_checked_apply_raises_on_missing_target_field():
    """checked_apply fails loudly when target lacks a declared field."""
    from isaaclab.utils import checked_apply

    @configclass
    class WrapperCfg:
        margin: float = 0.01
        renamed_in_upstream: float = 0.0

    @plain_dataclass
    class UpstreamMissingField:
        margin: float = 0.0
        # 'renamed_in_upstream' was renamed/removed upstream

    with pytest.raises(AttributeError, match="renamed_in_upstream"):
        checked_apply(WrapperCfg(), UpstreamMissingField())


def test_checked_apply_rejects_non_dataclass_src():
    """checked_apply requires src to be a dataclass."""
    from isaaclab.utils import checked_apply

    class NotADataclass:
        margin = 0.01

    with pytest.raises(TypeError, match="must be a dataclass"):
        checked_apply(NotADataclass(), object())


@pytest.mark.parametrize("import_first", ["sub-module", "decorator"])
def test_configclass_name_works_for_every_import_form(import_first):
    """``isaaclab.utils.configclass`` serves both the decorator and the sub-module, in either order.

    The name belongs to a sub-module and to the decorator that sub-module defines, so whichever was
    imported first used to decide which one the other import forms got. A fresh interpreter is
    required because that is settled on the very first import.
    """
    prologue = {
        "sub-module": "import isaaclab.utils.configclass",
        "decorator": "from isaaclab.utils import configclass",
    }[import_first]
    script = f"""
{prologue}

import isaaclab.utils.configclass as configclass_module
assert configclass_module.checked_apply is not None

import isaaclab.utils
assert isaaclab.utils.configclass._field_module_dir is not None

from isaaclab.utils import configclass

@configclass
class DemoCfg:
    value: int = 1

assert DemoCfg().to_dict() == {{"value": 1}}
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
