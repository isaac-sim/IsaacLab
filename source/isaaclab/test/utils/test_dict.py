# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import enum
from collections import UserDict, UserList, namedtuple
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
    # Runtime use still resolves correctly.
    assert pytest.approx(cfg.class_type(0.0), rel=0.0, abs=1e-9) == 0.0
    existing = string_utils.ResolvableString("math:cos")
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


class _Source:
    """A callable config object without a name, such as a reset state source."""

    def __init__(self, path: str = "states.pt"):
        self.path = path

    def __call__(self):
        pass


def test_callable_instances_round_trip_through_their_dump():
    """A serialized callable updates the matching instance at its position in a pipeline."""
    source = _Source()
    cfg = {"pipeline": [(source,)]}
    data = dict_utils.class_to_dict({"pipeline": [(_Source("other.pt"),)]})
    encoded = data["pipeline"][0][0]
    assert encoded == {"_type": dict_utils.callable_to_string(_Source), "path": "other.pt"}

    dict_utils.update_class_from_dict(cfg, {"pipeline": UserList(data["pipeline"])})
    assert cfg["pipeline"][0][0] is source and source.path == "other.pt"
    with pytest.raises(ValueError, match="/pipeline"):
        dict_utils.update_class_from_dict({"pipeline": []}, data)

    encoded["_type"] = dict_utils.callable_to_string(dict)
    with pytest.raises(ValueError, match="_type"):
        dict_utils.update_class_from_dict(cfg, data)


def test_atomic_values_replace_sequences_intact():
    """Atomic values can replace a sequence and be replaced by one without iterating the payload."""
    payloads = {
        "scalar": torch.tensor(1),
        "array": np.array(1),
        "vector": torch.arange(3),
        "raw": b"abc",
    }
    cfg = dict.fromkeys(payloads, ())
    dict_utils.update_class_from_dict(cfg, dict_utils.class_to_dict(payloads))
    assert all(cfg[key] is value for key, value in payloads.items())
    replacements = {key: [1, 2] for key in cfg}
    dict_utils.update_class_from_dict(cfg, replacements)
    assert cfg == replacements


def test_container_updates_preserve_value_and_object_boundaries():
    """Mappings keep their objects. Replacing nested coordinates leaves other references unchanged."""
    pair = namedtuple("Pair", "x y")(1, 2)
    points = [(1, 2)]
    cfg = {"options": UserDict({"gain": 1}), "points": points, "pair": pair, "axes": ()}
    data = dict_utils.class_to_dict(cfg)
    dict_utils.update_class_from_dict(cfg, {**data, "points": [[3, 4]], "axes": range(3)})
    assert cfg["options"] == {"gain": 1} and cfg["pair"] is pair
    assert cfg["points"] == [[3, 4]] and points == [(1, 2)]
    assert cfg["axes"] == (0, 1, 2)


def test_enums_round_trip_as_values():
    """Enum members dump as the value they stand for, not their internals, and reload as members, also in containers."""
    data = dict_utils.class_to_dict(_EnumCfg())
    assert data == {"flavor": "vanilla", "level": 1, "scoops": ["chocolate"], "cone": ("strawberry",)}

    cfg = _EnumCfg()
    dict_utils.update_class_from_dict(cfg, data)
    assert cfg.flavor is _Flavor.VANILLA
    assert cfg.level is _Level.LOW
    assert cfg.scoops == [_Flavors.CHOCOLATE] and cfg.scoops[0] is _Flavors.CHOCOLATE
    assert cfg.cone == (_Flavors.STRAWBERRY,) and cfg.cone[0] is _Flavors.STRAWBERRY

    order = {"items": [_Flavors.CHOCOLATE, 1]}
    dict_utils.update_class_from_dict(order, {"items": ["strawberry", 2]})
    flavor, count = order["items"]
    assert flavor is _Flavors.STRAWBERRY and count == 2


def test_update_class_from_dict_rebuilds_frozen_dataclasses():
    """Frozen members, alone or inside lists and tuples, are rebuilt with the update and the original is untouched."""

    @dataclass
    class Label:
        name: str = "original"
        metadata: dict | None = None

    @dataclass(frozen=True)
    class Descriptor:
        label: Label
        scale: float = 2.0

    original = Descriptor(Label(metadata={}))
    cfg = SimpleNamespace(direct=original, items=[original], pair=(original,))
    dict_utils.update_class_from_dict(
        cfg, {"direct": {"label": {"name": "updated"}}, "items": [{"scale": 3.0}], "pair": [{"scale": 4.0}]}
    )

    assert cfg.direct.label.name == "updated"
    assert cfg.direct.label.metadata is original.label.metadata
    assert cfg.items == [Descriptor(original.label, 3.0)]
    assert cfg.pair == (Descriptor(original.label, 4.0),)
    assert original == Descriptor(Label(metadata={}))


def test_update_class_from_dict_consumes_iterators_once():
    """Iterator values are replaced or merged in full, not drained by the mapping check."""
    nested = {"gain": 1}
    original = [1, 2, 3]
    cfg = {"flat": original, "merged": [nested, "old"]}
    dict_utils.update_class_from_dict(cfg, {"flat": iter([3, 4, 5]), "merged": iter([{"gain": 3}, "new"])})

    assert cfg["flat"] == [3, 4, 5]
    assert original == [1, 2, 3]
    assert cfg["merged"] == [{"gain": 3}, "new"]
    assert cfg["merged"][0] is nested


def test_nonstring_keys_round_trip():
    """Nested maps may be keyed by integer IDs or tuples; only dunder string keys are dropped."""
    cfg = {"envs": {0: {"gain": 2.0, "__internal": 1}, (1, 2): _Flavor.VANILLA}}
    assert dict_utils.class_to_dict(cfg) == {"envs": {0: {"gain": 2.0}, (1, 2): "vanilla"}}

    dict_utils.update_class_from_dict(cfg, {"envs": {0: {"gain": 3.0}, (1, 2): "vanilla"}})
    assert cfg["envs"][0]["gain"] == 3.0
    assert cfg["envs"][(1, 2)] is _Flavor.VANILLA


def test_nested_conversion_preserves_requested_backend():
    """Nested dictionaries use the caller's selection, even when it is given as an iterator."""
    data = {"outer": {"values": np.array([1.0, 2.0, 3.0], dtype=np.float32)}}

    converted = dict_utils.convert_dict_to_backend(data, backend="torch", array_types=iter(["numpy"]))

    assert isinstance(converted["outer"]["values"], torch.Tensor)
    torch.testing.assert_close(converted["outer"]["values"], torch.tensor([1.0, 2.0, 3.0]))


def test_update_dict_merges_nested_mappings():
    """Nested updates merge into existing dicts, replace non-mapping values, and copy read-only mappings."""
    nested = {"unchanged": 1, "replace": 2}
    read_only = MappingProxyType({"kept": 1})
    original = {"options": nested, "sensor": None, "frozen": read_only}

    dict_utils.update_dict(original, {"options": {"replace": 3}, "sensor": {"rate": 10}, "frozen": {"new": 2}})

    assert original["options"] is nested
    assert original == {
        "options": {"unchanged": 1, "replace": 3},
        "sensor": {"rate": 10},
        "frozen": {"kept": 1, "new": 2},
    }
    assert read_only == {"kept": 1}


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
