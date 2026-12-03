# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import enum
from collections import namedtuple
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch

import isaaclab.utils.dict as dict_utils
import isaaclab.utils.string as string_utils

pytestmark = [pytest.mark.unit, pytest.mark.windows_ci]


def _test_function(x):
    """Test function for string <-> callable conversion."""
    return x**2


def _test_lambda_function(x):
    """Test function for string <-> callable conversion."""
    return x**2


def test_print_dict(capsys):
    """Test printing of dictionary."""
    # create a complex nested dictionary
    test_dict = {
        "a": 1,
        "c": {"d": 3, "f": {"g": 5}},
        "j": lambda x: x**2,  # noqa: E731
        "k": dict_utils.class_to_dict,
    }
    # print the dictionary
    dict_utils.print_dict(test_dict)
    # nested keys are indented by four spaces and callables are printed as strings
    expected = "a: 1\nc: \n    d: 3\n    f: \n        g: 5\nj: lambda x: x**2\nk: isaaclab.utils.dict:class_to_dict\n"
    assert capsys.readouterr().out == expected


def test_string_callable_function_with_lambda_in_name_conversion():
    """Test string <-> callable conversion for function which has lambda in its name."""

    # convert function to string
    test_string = dict_utils.callable_to_string(_test_lambda_function)
    # convert string to function
    test_function_2 = string_utils.string_to_callable(test_string)
    # check that the string resolves to the same function
    assert test_function_2 is _test_lambda_function


def test_string_callable_lambda_conversion():
    """Test string <-> callable conversion for lambda expression."""

    # create lambda function
    func = lambda x: x**2  # noqa: E731
    # convert function to string
    test_string = dict_utils.callable_to_string(func)
    # convert string to function
    func_2 = string_utils.string_to_callable(test_string)
    # check that functions are the same
    assert test_string == "lambda x: x**2"
    assert func(2) == func_2(2)


def test_dict_to_md5():
    """Test MD5 hash generation for dictionary."""
    # create a complex nested dictionary
    test_dict = {
        "a": 1,
        "b": 2,
        "c": {"d": 3, "e": 4, "f": {"g": 5, "h": 6}},
        "i": 0.5,
        "k": dict_utils.callable_to_string(dict_utils.class_to_dict),
    }
    # an independently built dictionary with a different key order has the same hash
    reordered_dict = {
        "k": "isaaclab.utils.dict:class_to_dict",
        "i": 0.5,
        "c": {"f": {"h": 6, "g": 5}, "e": 4, "d": 3},
        "b": 2,
        "a": 1,
    }
    assert dict_utils.dict_to_md5_hash(test_dict) == dict_utils.dict_to_md5_hash(reordered_dict)
    # changing a nested value changes the hash
    reordered_dict["c"]["f"]["g"] = 7
    assert dict_utils.dict_to_md5_hash(test_dict) != dict_utils.dict_to_md5_hash(reordered_dict)


class _CallableCfg:
    class_type = _test_function


def test_update_class_from_dict_keeps_callable_string_lazy():
    """Callable-string updates should remain lazy via ResolvableString."""
    cfg = _CallableCfg()
    dict_utils.update_class_from_dict(cfg, {"class_type": "math:sin"})

    assert isinstance(cfg.class_type, string_utils.ResolvableString)
    # Dunder probing should not force resolution/import side effects.
    assert hasattr(cfg.class_type, "__dataclass_fields__") is False
    # Runtime use still resolves correctly.
    assert pytest.approx(cfg.class_type(0.0), rel=0.0, abs=1e-9) == 0.0


def test_update_class_from_dict_does_not_rewrap_resolvable_string():
    """Existing ResolvableString should be preserved, not re-wrapped."""
    cfg = _CallableCfg()
    existing = string_utils.ResolvableString("math:sin")
    dict_utils.update_class_from_dict(cfg, {"class_type": existing})

    assert cfg.class_type is existing


class _Flavor(enum.StrEnum):
    VANILLA = "vanilla"


class _Level(enum.IntEnum):
    LOW = 1


class _Flavors(enum.StrEnum):
    CHOCOLATE = "chocolate"
    STRAWBERRY = "strawberry"


class _EnumCfg:
    """Config holding enum members, which carry a ``__dict__`` of enum internals."""

    flavor: _Flavor = _Flavor.VANILLA
    level: _Level = _Level.LOW
    scoops: list[_Flavors] = [_Flavors.CHOCOLATE]
    cone: tuple[_Flavors, ...] = (_Flavors.STRAWBERRY,)

    def __init__(self):
        self.flavor = _Flavor.VANILLA
        self.level = _Level.LOW
        self.scoops = [_Flavors.CHOCOLATE]
        self.cone = (_Flavors.STRAWBERRY,)


def test_class_to_dict_serializes_enums_as_values():
    """Enum members should serialize to the value they stand for, not to their internals."""
    data = dict_utils.class_to_dict(_EnumCfg())

    assert data["flavor"] == "vanilla"
    assert data["level"] == 1
    # the enum internals must not leak into the output
    assert not isinstance(data["flavor"], dict)
    assert not isinstance(data["level"], dict)


class _Source:
    """A callable config object without a name, such as a reset state source."""

    def __init__(self, path: str = "states.pt"):
        self.path = path

    def __call__(self):
        pass


def test_callable_instances_round_trip_through_their_dump():
    """A callable instance dumps as its type and fields, which update the instance it was dumped from, and its
    ``_type`` must match it."""
    cfg = {"source": _Source()}
    data = dict_utils.class_to_dict({"source": _Source("other.pt")})
    assert data == {"source": {"_type": dict_utils.callable_to_string(_Source), "path": "other.pt"}}

    dict_utils.update_class_from_dict(cfg, data)
    assert isinstance(cfg["source"], _Source) and cfg["source"].path == "other.pt"

    data["source"]["_type"] = dict_utils.callable_to_string(dict)
    with pytest.raises(ValueError, match="_type"):
        dict_utils.update_class_from_dict(cfg, data)


def test_update_class_from_dict_restores_enums_from_values():
    """Serializing and reloading a config should hand back enum members, not raw scalars."""
    cfg = _EnumCfg()

    dict_utils.update_class_from_dict(cfg, dict_utils.class_to_dict(_EnumCfg()))

    assert cfg.flavor is _Flavor.VANILLA
    assert cfg.level is _Level.LOW
    # members inside a list or tuple survive the round trip too: the flat-iterable path
    # replaces the container wholesale, so it has to rebuild them itself
    assert cfg.scoops == [_Flavors.CHOCOLATE]
    assert all(isinstance(el, _Flavors) for el in cfg.scoops)
    assert cfg.cone == (_Flavors.STRAWBERRY,)
    assert all(isinstance(el, _Flavors) for el in cfg.cone)


def test_update_class_from_dict_rebuilds_nested_frozen_dataclasses():
    """Frozen members round-trip in attributes and containers without mutating shared defaults."""

    @dataclass(frozen=True)
    class Label:
        kind: _Flavor = _Flavor.VANILLA
        name: str = "original"

    @dataclass(frozen=True)
    class Descriptor:
        label: Label
        scale: float = 2.0

    original = Descriptor(Label())
    cfg = SimpleNamespace(direct=original, items=[original, None], pair=(original,), mapping={"named": original})
    serialized = dict_utils.class_to_dict(cfg)
    dict_utils.update_class_from_dict(cfg, serialized)

    assert isinstance(cfg.items, list)
    assert isinstance(cfg.pair, tuple)
    for member in (cfg.direct, cfg.items[0], cfg.pair[0], cfg.mapping["named"]):
        assert isinstance(member, Descriptor)
        assert isinstance(member.label, Label)
        assert member.label.kind is _Flavor.VANILLA
        assert member == original
        assert member is not original
    assert cfg.items[1] is None

    dict_utils.update_class_from_dict(cfg, {"direct": {"label": {"name": "updated"}}})
    assert cfg.direct.label.name == "updated"
    assert cfg.direct.scale == 2.0
    assert original.label.name == "original"
    with pytest.raises(KeyError, match="unknown"):
        dict_utils.update_class_from_dict(cfg, {"direct": {"unknown": 1}})


@pytest.mark.parametrize("type_selection", [tuple, iter], ids=["tuple", "iterator"])
def test_nested_conversion_preserves_requested_backend(type_selection):
    """Every branch must use the caller's original conversion selection."""
    data = {
        "values": np.array([1.0], dtype=np.float32),
        "outer": {"values": np.array([2.0], dtype=np.float32)},
        "sibling": {"inner": {"values": np.array([3.0], dtype=np.float32)}},
    }

    converted = dict_utils.convert_dict_to_backend(data, backend="torch", array_types=type_selection(("numpy",)))

    for value, expected in (
        (converted["values"], 1.0),
        (converted["outer"]["values"], 2.0),
        (converted["sibling"]["inner"]["values"], 3.0),
    ):
        assert isinstance(value, torch.Tensor)
        torch.testing.assert_close(value, torch.tensor([expected]))


def test_conversion_rejects_unknown_type_before_advancing_iterator() -> None:
    """An invalid selection must raise ValueError before reading later entries."""

    def selections():
        yield "unknown"
        raise AssertionError("Invalid selection should stop iteration")

    with pytest.raises(ValueError, match="Unknown array type"):
        dict_utils.convert_dict_to_backend({}, array_types=selections())


def test_update_dict_replaces_non_mapping_with_mapping() -> None:
    """Nested overrides can enable or replace a previously non-mapping option."""
    original = {"options": {"sensor": None, "unchanged": 3}}
    replacement = {"options": {"sensor": {"rate": 10, "nested": {"enabled": True}}}}
    expected = {"options": {"sensor": {"rate": 10, "nested": {"enabled": True}}, "unchanged": 3}}

    assert dict_utils.update_dict(original, replacement) is original
    assert original == expected
    assert replacement == {"options": {"sensor": {"rate": 10, "nested": {"enabled": True}}}}


def test_update_dict_merges_existing_nested_dict() -> None:
    """Nested dictionary updates retain unrelated keys and preserve the destination dictionary."""
    nested = {"unchanged": 1, "replace": 2}
    original = {"options": nested}
    assert dict_utils.update_dict(original, {"options": {"replace": 3, "new": 4}}) is original
    assert original["options"] is nested
    assert nested == {"unchanged": 1, "replace": 3, "new": 4}


def test_update_dict_read_only_mapping() -> None:
    """Nonempty updates copy a read-only mapping; empty updates leave it intact."""
    backing = {"unchanged": 1, "replace": 2}
    nested = MappingProxyType(backing)
    original = {"options": nested}
    assert dict_utils.update_dict(original, {"options": {}}) is original
    assert original["options"] is nested

    assert dict_utils.update_dict(original, {"options": {"replace": 3, "new": 4}}) is original
    assert original["options"] == {"unchanged": 1, "replace": 3, "new": 4}
    assert backing == {"unchanged": 1, "replace": 2}


def test_slice_round_trip_preserves_tuple_containers():
    """Slices nested in tuples should serialize and deserialize without changing container types."""
    data = {
        "selectors": (
            slice(None, 4, 2),
            [slice(1, None, None)],
            ("unchanged", slice(-3, -1, 1)),
        )
    }

    serialized = dict_utils.replace_slices_with_strings(data)

    assert isinstance(serialized["selectors"], tuple)
    assert isinstance(serialized["selectors"][1], list)
    assert isinstance(serialized["selectors"][2], tuple)
    assert serialized["selectors"][0] == "slice(None,4,2)"
    assert serialized["selectors"][1][0] == "slice(1,None,None)"
    assert serialized["selectors"][2][1] == "slice(-3,-1,1)"

    restored = dict_utils.replace_strings_with_slices(serialized)

    assert restored == data
    assert isinstance(restored["selectors"], tuple)
    assert isinstance(restored["selectors"][1], list)
    assert isinstance(restored["selectors"][2], tuple)


def test_slice_conversion_leaves_tuple_subclasses_unchanged():
    """Tuple subclasses that previously passed through should not be reconstructed
    through an incompatible constructor.
    """
    Pair = namedtuple("Pair", ["selector", "label"])
    data = {"pair": Pair(slice(1, 3), "value")}

    serialized = dict_utils.replace_slices_with_strings(data)
    restored = dict_utils.replace_strings_with_slices(serialized)

    assert serialized["pair"] is data["pair"]
    assert restored["pair"] is data["pair"]


@pytest.mark.kitless
def test_class_to_dict_preserves_nonstring_keys() -> None:
    """Nested configuration maps may be indexed by integer IDs or tuple coordinates."""
    cfg = {"envs": {0: {"gain": 2.0, "__internal": 1}, (1, 2): _Flavor.VANILLA}}
    assert dict_utils.class_to_dict(cfg) == {"envs": {0: {"gain": 2.0}, (1, 2): "vanilla"}}


@pytest.mark.kitless
@pytest.mark.parametrize("container", [list, tuple])
def test_update_class_from_dict_preserves_iterator_values(container: type[list] | type[tuple]) -> None:
    cfg = {"values": container([1, 2])}
    dict_utils.update_class_from_dict(cfg, {"values": iter([3, 4, 5])})
    assert cfg["values"] == container([3, 4, 5])


@pytest.mark.kitless
def test_update_class_from_dict_merges_iterator_mappings() -> None:
    first = {"gain": 1}
    last = {"gain": 2}
    values = [first, "old", last]
    cfg = {"values": values}
    dict_utils.update_class_from_dict(cfg, {"values": iter([{"gain": 3}, "new", {"gain": 4}])})
    assert cfg["values"] is values
    assert cfg["values"] == [{"gain": 3}, "new", {"gain": 4}]
    assert values[0] is first
    assert values[2] is last


@pytest.mark.kitless
def test_update_class_from_dict_iterator_length_mismatch() -> None:
    cfg = {"values": [{"gain": 1}, {"gain": 2}]}
    with pytest.raises(ValueError, match="Incorrect length"):
        dict_utils.update_class_from_dict(cfg, {"values": iter([{"gain": 3}])})
    assert cfg["values"] == [{"gain": 1}, {"gain": 2}]


@pytest.mark.kitless
def test_update_class_from_dict_restores_enum_iterator_values() -> None:
    cfg = _EnumCfg()
    dict_utils.update_class_from_dict(cfg, {"scoops": iter(["strawberry", "chocolate"])})
    assert cfg.scoops == [_Flavors.STRAWBERRY, _Flavors.CHOCOLATE]
    assert all(isinstance(el, _Flavors) for el in cfg.scoops)
