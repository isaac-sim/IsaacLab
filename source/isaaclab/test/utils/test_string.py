# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import random
from collections import Counter, OrderedDict

import pytest

import isaaclab.utils.string as string_utils
from isaaclab.utils.string import _resolve_matching_names_impl

pytestmark = pytest.mark.unit


def _make_exported_local_callable():
    def exported_local_callable():
        return "ok"

    return exported_local_callable


exported_local_callable = _make_exported_local_callable()


def test_resolvable_string_metadata_is_non_eager():
    """Test metadata access on ResolvableString without triggering import/resolve."""
    ref = string_utils.ResolvableString("package.subpkg.module:Outer.InnerCallable")
    assert ref.__module__ == "package.subpkg.module"
    assert ref.__qualname__ == "Outer.InnerCallable"
    assert ref.__name__ == "InnerCallable"


def test_resolvable_string_metadata_stable_after_resolution():
    """Test metadata before/after resolution remains consistent."""
    ref = string_utils.ResolvableString("math:sin")
    assert ref.__module__ == "math"
    assert ref.__qualname__ == "sin"
    assert ref.__name__ == "sin"
    # Force resolution.
    assert pytest.approx(ref(0.0), rel=0.0, abs=1e-9) == 0.0
    # Metadata should remain identical after resolution cache is populated.
    assert ref.__module__ == "math"
    assert ref.__qualname__ == "sin"
    assert ref.__name__ == "sin"


def test_resolvable_string_dunder_introspection_stays_lazy():
    """Test dunder probing doesn't force resolution for invalid references."""
    ref = string_utils.ResolvableString("not_a_real_module.path:Nope")
    # dunder attribute probe should not attempt import/resolve
    assert hasattr(ref, "__dataclass_fields__") is False
    # runtime use should still attempt resolve and fail
    with pytest.raises(ModuleNotFoundError) as error:
        ref()
    assert error.value.name == "not_a_real_module"


def test_case_conversion():
    """Test case conversion between camel case and snake case."""
    # test camel case to snake case
    assert string_utils.to_snake_case("CamelCase") == "camel_case"
    assert string_utils.to_snake_case("camelCase") == "camel_case"
    assert string_utils.to_snake_case("CamelCaseString") == "camel_case_string"
    # test snake case to camel case
    assert string_utils.to_camel_case("snake_case", to="CC") == "SnakeCase"
    assert string_utils.to_camel_case("snake_case_string", to="CC") == "SnakeCaseString"
    assert string_utils.to_camel_case("snake_case_string", to="cC") == "snakeCaseString"


@pytest.mark.kitless
def test_string_to_slice_round_trip() -> None:
    """Python's slice representation and compact serialized slices must both round-trip."""
    value = slice(None, -3, None)
    assert string_utils.string_to_slice(repr(value)) == value
    assert string_utils.string_to_slice("slice(None,-3,None)") == value


@pytest.mark.kitless
def test_string_to_slice_rejects_trailing_text() -> None:
    with pytest.raises(ValueError, match="Invalid slice string format"):
        string_utils.string_to_slice("slice(0,2,1)garbage")


_COMMA_LAMBDA_MAPPING = {
    "pair": lambda x: (x, x + 1),
}


def test_callable_to_string_handles_lambda_mapping_fragment():
    """Comma-containing lambdas embedded in mappings should serialize and round-trip."""
    serialized = string_utils.callable_to_string(_COMMA_LAMBDA_MAPPING["pair"])

    assert serialized == "lambda x: (x, x + 1)"
    assert string_utils.string_to_callable(serialized)(3) == (3, 4)


def test_string_to_callable_allows_safe_lambdas():
    """Test that simple lambda expressions and module references resolve to callables."""
    assert string_utils.string_to_callable("lambda x: x + 1")(5) == 6
    assert string_utils.string_to_callable("lambda x: x**2")(3) == 9
    assert string_utils.string_to_callable("lambda x: x[0] if x else 0")([7, 8]) == 7
    assert string_utils.string_to_callable("lambda x: x > 0 and x < 10")(5) is True
    assert string_utils.string_to_callable("math:sqrt") is math.sqrt


@pytest.mark.parametrize(
    ("value", "reference"),
    [
        (Counter.update, "collections:Counter.update"),
        (OrderedDict.fromkeys, "collections:OrderedDict.fromkeys"),
    ],
)
def test_dotted_callable_reference_round_trips(value, reference):
    """Nested callables, including class-bound methods, should serialize and resolve through dotted paths."""
    assert string_utils.callable_to_string(value) == reference
    assert string_utils.string_to_callable(reference) == value


def test_exported_local_callable_serialization_falls_back_to_resolvable_name():
    """Exported local aliases should retain the module-level resolvable name."""
    reference = string_utils.callable_to_string(exported_local_callable)
    assert reference == f"{__name__}:exported_local_callable"
    assert string_utils.string_to_callable(reference) is exported_local_callable


def test_instance_bound_method_preserves_legacy_simple_name():
    """Instance-bound methods should not serialize as a different unbound callable."""
    counter = Counter()
    assert string_utils.callable_to_string(counter.update) == "collections:update"


@pytest.mark.parametrize(
    "payload",
    [
        'lambda x: __import__("os").system("id")',
        'lambda x: eval("1")',
        "lambda x: (lambda: 1)()",
        "lambda x: x.__class__",
        "lambda x: __builtins__",
        "lambda x: (y := 1)",
    ],
)
def test_string_to_callable_blocks_unsafe_lambdas(payload):
    """Test that lambda strings cannot execute code or traverse Python internals."""
    with pytest.raises(ValueError, match="Unsafe lambda expression"):
        string_utils.string_to_callable(payload)


def test_resolve_matching_names_with_basic_strings():
    """Test resolving matching names with a basic expression."""
    # list of strings
    target_names = ["a", "b", "c", "d", "e"]
    # test matching names
    query_names = ["a|c", "b"]
    index_list, names_list = string_utils.resolve_matching_names(query_names, target_names)
    assert index_list == [0, 1, 2]
    assert names_list == ["a", "b", "c"]
    # test matching names with regex
    query_names = ["a.*", "b"]
    index_list, names_list = string_utils.resolve_matching_names(query_names, target_names)
    assert index_list == [0, 1]
    assert names_list == ["a", "b"]
    # test duplicate names
    query_names = ["a|c", "b", "a|c"]
    with pytest.raises(ValueError):
        _ = string_utils.resolve_matching_names(query_names, target_names)
    # test no regex match
    query_names = ["a|c", "b", "f"]
    with pytest.raises(ValueError):
        _ = string_utils.resolve_matching_names(query_names, target_names)


def test_resolve_matching_names_with_joint_name_strings():
    """Test resolving matching names with joint names."""
    # list of strings
    robot_joint_names = []
    for i in ["hip", "thigh", "calf"]:
        for j in ["FL", "FR", "RL", "RR"]:
            robot_joint_names.append(f"{j}_{i}_joint")
    # test matching names
    index_list, names_list = string_utils.resolve_matching_names(".*", robot_joint_names)
    assert index_list == list(range(len(robot_joint_names)))
    assert names_list == robot_joint_names
    # test matching names with regex
    index_list, names_list = string_utils.resolve_matching_names(".*_joint", robot_joint_names)
    assert index_list == list(range(len(robot_joint_names)))
    assert names_list == robot_joint_names
    # test matching names with regex
    index_list, names_list = string_utils.resolve_matching_names(["FL.*", "FR.*"], robot_joint_names)
    ground_truth_index_list = [0, 1, 4, 5, 8, 9]
    assert index_list == ground_truth_index_list
    assert names_list == [robot_joint_names[i] for i in ground_truth_index_list]
    # test matching names with regex
    query_list = [
        "FL_hip_joint",
        "FL_thigh_joint",
        "FR_hip_joint",
        "FR_thigh_joint",
        "FL_calf_joint",
        "FR_calf_joint",
    ]
    index_list, names_list = string_utils.resolve_matching_names(query_list, robot_joint_names)
    ground_truth_index_list = [0, 1, 4, 5, 8, 9]
    assert names_list != query_list
    assert index_list == ground_truth_index_list
    assert names_list == [robot_joint_names[i] for i in ground_truth_index_list]
    # test matching names with regex but shuffled
    # randomize order of previous query list
    rng = random.Random(0)
    rng.shuffle(query_list)
    index_list, names_list = string_utils.resolve_matching_names(query_list, robot_joint_names)
    ground_truth_index_list = [0, 1, 4, 5, 8, 9]
    assert names_list != query_list
    assert index_list == ground_truth_index_list
    assert names_list == [robot_joint_names[i] for i in ground_truth_index_list]


def test_resolve_matching_names_with_preserved_order():
    """Test resolving matching names with preserved order."""
    # list of strings and query list
    robot_joint_names = []
    for i in ["hip", "thigh", "calf"]:
        for j in ["FL", "FR", "RL", "RR"]:
            robot_joint_names.append(f"{j}_{i}_joint")
    query_list = [
        "FL_hip_joint",
        "FL_thigh_joint",
        "FR_hip_joint",
        "FR_thigh_joint",
        "FL_calf_joint",
        "FR_calf_joint",
    ]
    # test return in target ordering with sublist
    query_list.reverse()
    index_list, names_list = string_utils.resolve_matching_names(query_list, robot_joint_names, preserve_order=True)
    ground_truth_index_list = [9, 8, 5, 1, 4, 0]
    assert names_list == query_list
    assert index_list == ground_truth_index_list
    # test return in target ordering with regex expression
    index_list, names_list = string_utils.resolve_matching_names(
        ["FR.*", "FL.*"], robot_joint_names, preserve_order=True
    )
    ground_truth_index_list = [1, 5, 9, 0, 4, 8]
    assert index_list == ground_truth_index_list
    assert names_list == [robot_joint_names[i] for i in ground_truth_index_list]
    # test return in target ordering with a mix of regex and non-regex expression
    index_list, names_list = string_utils.resolve_matching_names(
        ["FR.*", "FL_calf_joint", "FL_thigh_joint", "FL_hip_joint"], robot_joint_names, preserve_order=True
    )
    ground_truth_index_list = [1, 5, 9, 8, 4, 0]
    assert index_list == ground_truth_index_list
    assert names_list == [robot_joint_names[i] for i in ground_truth_index_list]


def test_resolve_matching_names_values_with_basic_strings():
    """Test resolving matching names with a basic expression."""
    # list of strings
    target_names = ["a", "b", "c", "d", "e"]
    # test matching names
    data = {"a|c": 1, "b": 2}
    index_list, names_list, values_list = string_utils.resolve_matching_names_values(data, target_names)
    assert index_list == [0, 1, 2]
    assert names_list == ["a", "b", "c"]
    assert values_list == [1, 2, 1]
    # test matching names with regex
    data = {"a|d|e": 1, "b|c": 2}
    index_list, names_list, values_list = string_utils.resolve_matching_names_values(data, target_names)
    assert index_list == [0, 1, 2, 3, 4]
    assert names_list == ["a", "b", "c", "d", "e"]
    assert values_list == [1, 2, 2, 1, 1]

    class ReverseIterationDict(dict):
        def __iter__(self):
            return iter(reversed(list(super().keys())))

    data = ReverseIterationDict({"a": 1, "b": 2})
    assert string_utils.resolve_matching_names_values(data, ["a", "b"]) == ([0, 1], ["a", "b"], [1, 2])

    # test matching names with regex
    data = {"a|d|e|b": 1, "b|c": 2}
    with pytest.raises(ValueError):
        _ = string_utils.resolve_matching_names_values(data, target_names)
    # test no regex match
    query_names = {"a|c": 1, "b": 0, "f": 2}
    with pytest.raises(ValueError):
        _ = string_utils.resolve_matching_names_values(query_names, target_names)


def test_resolve_matching_names_values_with_strict_false():
    """Test resolving matching names with strict=False parameter."""
    # list of strings
    target_names = ["a", "b", "c", "d", "e"]
    # test strict=False
    data = {"a|c": 1, "b": 2, "f": 3}
    index_list, names_list, values_list = string_utils.resolve_matching_names_values(data, target_names, strict=False)
    assert index_list == [0, 1, 2]
    assert names_list == ["a", "b", "c"]
    assert values_list == [1, 2, 1]

    # test failure case: multiple matches for a string (should still raise ValueError even with strict=False)
    data = {"a|c": 1, "a": 2, "b": 3}
    with pytest.raises(ValueError, match="Multiple matches for 'a':"):
        _ = string_utils.resolve_matching_names_values(data, target_names, strict=False)

    # test failure case: invalid input type (should still raise TypeError even with strict=False)
    with pytest.raises(TypeError, match="Input argument `data` should be a dictionary"):
        _ = string_utils.resolve_matching_names_values("not_a_dict", target_names, strict=False)


def test_resolve_matching_names_values_with_basic_strings_and_preserved_order():
    """Test resolving matching names with a basic expression."""
    # list of strings
    target_names = ["a", "b", "c", "d", "e"]
    # test matching names
    data = {"a|c": 1, "b": 2}
    index_list, names_list, values_list = string_utils.resolve_matching_names_values(
        data, target_names, preserve_order=True
    )
    assert index_list == [0, 2, 1]
    assert names_list == ["a", "c", "b"]
    assert values_list == [1, 1, 2]
    # test matching names with regex
    data = {"a|d|e": 1, "b|c": 2}
    index_list, names_list, values_list = string_utils.resolve_matching_names_values(
        data, target_names, preserve_order=True
    )
    assert index_list == [0, 3, 4, 1, 2]
    assert names_list == ["a", "d", "e", "b", "c"]
    assert values_list == [1, 1, 1, 2, 2]
    # test matching names with regex
    data = {"a|d|e|b": 1, "b|c": 2}
    with pytest.raises(ValueError):
        _ = string_utils.resolve_matching_names_values(data, target_names, preserve_order=True)
    # test no regex match
    query_names = {"a|c": 1, "b": 0, "f": 2}
    with pytest.raises(ValueError):
        _ = string_utils.resolve_matching_names_values(query_names, target_names, preserve_order=True)


def test_clear_resolve_matching_names_cache():
    """Clearing the cache discards previously cached entries."""
    target_names = ["a", "b", "c"]
    # Populate the cache
    string_utils.resolve_matching_names("a", target_names)
    info_before = _resolve_matching_names_impl.cache_info()
    assert info_before.currsize > 0

    # Clear the cache
    string_utils.clear_resolve_matching_names_cache()
    info_after = _resolve_matching_names_impl.cache_info()
    assert info_after.currsize == 0

    # Results are still correct after clearing
    idx, names = string_utils.resolve_matching_names("a", target_names)
    assert idx == [0]
    assert names == ["a"]


@pytest.mark.kitless
@pytest.mark.parametrize("preserve_order", [False, True])
def test_empty_regex_counts_as_a_match(preserve_order: bool) -> None:
    """An empty pattern matches the empty string and must count as occupied."""
    assert string_utils.resolve_matching_names("", [""], preserve_order=preserve_order) == ([0], [""])
    with pytest.raises(ValueError, match="Multiple matches"):
        string_utils.resolve_matching_names(["", ".*"], [""], preserve_order=preserve_order)
    with pytest.raises(ValueError, match="Multiple matches"):
        string_utils.resolve_matching_names_values({"": 1, ".*": 2}, [""], preserve_order=preserve_order, strict=False)


@pytest.mark.kitless
@pytest.mark.parametrize(
    "component", [r"env_\d", "env_0+", "env_0?", "env_(0)", "env_0{2}", "env_.", "env_0$", "env_[01]"]
)
def test_find_root_prim_path_detects_regex_components(component):
    assert string_utils.find_root_prim_path_from_regex(f"/World/envs/{component}/Robot") == ("/World/envs", 3)


@pytest.mark.kitless
def test_find_root_prim_path_preserves_literal_paths():
    assert string_utils.find_root_prim_path_from_regex("/World/envs/env_0/Robot") == (None, None)
    assert string_utils.find_root_prim_path_from_regex("/World/envs/env_.*") == ("/World/envs", 3)
