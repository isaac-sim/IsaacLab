# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module containing utilities for transforming strings and regular expressions."""

import ast
import functools
import importlib
import inspect
import re
import sys
from collections.abc import Callable, Sequence
from typing import Any

"""
String formatting.
"""


def to_camel_case(snake_str: str, to: str = "cC") -> str:
    """Converts a string from snake case to camel case.

    Args:
        snake_str: A string in snake case (i.e. with '_')
        to: Convention to convert string to. Defaults to "cC".

    Raises:
        ValueError: Invalid input argument `to`, i.e. not "cC" or "CC".

    Returns:
        A string in camel-case format.
    """
    # check input is correct
    if to not in ["cC", "CC"]:
        msg = "to_camel_case(): Choose a valid `to` argument (CC or cC)"
        raise ValueError(msg)
    # convert string to lower case and split
    components = snake_str.lower().split("_")
    if to == "cC":
        # We capitalize the first letter of each component except the first one
        # with the 'title' method and join them together.
        return components[0] + "".join(x.title() for x in components[1:])
    else:
        # Capitalize first letter in all the components
        return "".join(x.title() for x in components)


def to_snake_case(camel_str: str) -> str:
    """Converts a string from camel case to snake case.

    Args:
        camel_str: A string in camel case.

    Returns:
        A string in snake case (i.e. with '_')
    """
    camel_str = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", camel_str)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", camel_str).lower()


def string_to_slice(s: str):
    """Convert a string representation of a slice to a slice object.

    Args:
        s: The string representation of the slice.

    Returns:
        The slice object.
    """
    text = s.strip()
    if not (text.startswith("slice(") and text.endswith(")")) or "\n" in text:
        raise ValueError(f"Invalid slice string format: {s}")

    # Split at most three times so an extra field is detected without splitting the entire input.
    parts = text[6:-1].split(",", 3)
    if len(parts) != 3:
        raise ValueError(f"Invalid slice string format: {s}")
    start_str, stop_str, step_str = (part.strip() for part in parts)

    # convert 'None' to None and other strings to integers
    start = None if start_str == "None" else int(start_str)
    stop = None if stop_str == "None" else int(stop_str)
    step = None if step_str == "None" else int(step_str)

    # create and return the slice object
    return slice(start, stop, step)


"""
String <-> Callable operations.
"""

_FORBIDDEN_LAMBDA_NODES = (ast.Call, ast.Attribute, ast.NamedExpr)


def is_lambda_expression(name: str) -> bool:
    """Checks if the input string is a lambda expression.

    Args:
        name: The input string.

    Returns:
        Whether the input string is a lambda expression.
    """
    try:
        tree = ast.parse(name, mode="eval")
        return isinstance(tree.body, ast.Lambda)
    except SyntaxError:
        return False


def _validate_lambda_expression(name: str) -> None:
    """Validate that a lambda expression string cannot execute arbitrary code."""
    tree = ast.parse(name, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_LAMBDA_NODES):
            raise ValueError(f"Unsafe lambda expression '{name}': disallowed syntax '{type(node).__name__}'.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Unsafe lambda expression '{name}': dunder name '{node.id}' is not allowed.")


def callable_to_string(value: Callable, separator: str = ":") -> str:
    """Converts a callable object to a string.

    Args:
        value: A callable object.
        separator: The separator between the module path and the function name. Defaults to ":".

    Raises:
        ValueError: When the input argument is not a callable object, or a lambda's source cannot be located.

    Returns:
        A string representation of the callable object.
    """
    # check if callable
    if not callable(value):
        raise ValueError(f"The input argument is not callable: {value}.")
    # read a lazy reference's metadata, since resolving it would import its module
    if isinstance(value, ResolvableString):
        return str(value) if is_lambda_expression(value) else f"{value.__module__}{separator}{value.__qualname__}"
    if value.__name__ == "<lambda>":
        return _lambda_source(value)
    module_name, name = value.__module__, value.__name__
    qualname = getattr(value, "__qualname__", name)
    owner = getattr(value, "__self__", None)
    if isinstance(owner, type):
        # name a classmethod through the class it is bound to, which may be a subclass
        module_name, qualname = owner.__module__, f"{owner.__qualname__}.{name}"
    if qualname != name:
        # use the dotted path only if it leads back to the callable (not for local or instance-bound ones)
        target = sys.modules.get(module_name)
        for attr in qualname.split("."):
            target = getattr(target, attr, None)
        if target == value:
            name = qualname
    return f"{module_name}{separator}{name}"


def string_to_callable(name: str, separator: str = ":") -> Callable:
    """Resolves the module and function names to return the function.

    Args:
        name: The function name. The format should be 'module:attribute_name' or a
            lambda expression of format: 'lambda x: x'. Attribute names may contain
            dots to resolve callables nested under classes or other module attributes.
        separator: The separator between the module path and the function name. Defaults to ":".

    Raises:
        ValueError: If the reference is malformed or the lambda expression is unsafe.
        ModuleNotFoundError: If the module or one of its dependencies cannot be found.
        AttributeError: If the attribute is missing or is not callable.

    Returns:
        Callable: The function loaded from the module.
    """
    if is_lambda_expression(name):
        _validate_lambda_expression(name)
        return eval(name, {"__builtins__": {}}, {})
    mod_name, attr_name = name.rsplit(separator, 1)
    callable_object = importlib.import_module(mod_name)
    for attr in attr_name.split("."):
        callable_object = getattr(callable_object, attr)
    if not callable(callable_object):
        raise AttributeError(f"The imported object is not callable: '{name}'")
    return callable_object


_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
CALLABLE_STR_RE = re.compile(rf"^(?:\{{DIR\}}|{_NAME})(?:\.{_NAME})*:{_NAME}(?:\.{_NAME})*$")
"""Matches ``module.path:Callable`` or ``{DIR}.module:Callable``; the callable part may be dotted."""


class ResolvableString(str):
    """String subtype that lazily resolves ``module.path:Callable`` values.

    The object stays string-compatible for serialization and display, while also allowing callable
    use and attribute access on the resolved callable/class.
    """

    __slots__ = ("_resolved_callable", "_resolve_error")

    def __new__(cls, value: str):
        obj = super().__new__(cls, value)
        obj._resolved_callable = None
        obj._resolve_error = None
        return obj

    def _resolve(self) -> Callable:
        if self._resolved_callable is not None:
            return self._resolved_callable
        if self._resolve_error is not None:
            raise self._resolve_error
        try:
            resolved = string_to_callable(str(self))
        except (ImportError, AttributeError, ValueError) as error:
            self._resolve_error = error
            raise
        self._resolved_callable = resolved
        return resolved

    def __call__(self, *args, **kwargs):
        return self._resolve()(*args, **kwargs)

    def _split_ref(self) -> tuple[str | None, str]:
        """Parse ``module:attribute`` reference without importing."""
        value = str(self)
        if ":" not in value:
            return None, value
        module_name, attr_path = value.split(":", 1)
        return module_name, attr_path

    def __getattribute__(self, item: str):
        # Provide callable metadata without forcing import/resolution.
        if item == "__name__":
            _, attr_path = object.__getattribute__(self, "_split_ref")()
            return attr_path.rsplit(".", 1)[-1]
        if item == "__qualname__":
            _, attr_path = object.__getattribute__(self, "_split_ref")()
            return attr_path
        if item == "__module__":
            module_name, _ = object.__getattribute__(self, "_split_ref")()
            if module_name is None:
                return str.__module__
            return module_name
        return super().__getattribute__(item)

    def __getattr__(self, item: str):
        # Keep generic dunder probing (e.g. hasattr(..., "__dataclass_fields__"))
        # lazy and side-effect free. Metadata dunders are handled in __getattribute__.
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return getattr(self._resolve(), item)

    def __copy__(self):
        """Return self because strings are immutable."""
        return self

    def __deepcopy__(self, memo):
        """Return self so deepcopy doesn't trigger lazy resolution."""
        return self


"""
Regex operations.
"""


@functools.cache
def _resolve_matching_names_impl(
    keys: tuple[str, ...],
    list_of_strings: tuple[str, ...],
    preserve_order: bool,
    raise_when_no_match: bool,
    paths: tuple[str, ...] | None,
) -> tuple[tuple[int, ...], tuple[str, ...], tuple[int, ...], bool]:
    """Cached implementation shared by :func:`resolve_matching_names` and :func:`resolve_matching_names_values`.

    All arguments are hashable so that ``functools.cache`` can store results. Returns immutable tuples
    (matched indices, matched names, index of the key each match came from, whether every key matched)
    to protect the cached data from mutation; the public wrappers convert these back to fresh lists.
    """
    index_list: list[int] = []
    names_list: list[str] = []
    key_idx_list: list[int] = []
    # book-keeping to check that we always have a one-to-one mapping
    # i.e. each target string should match only one regular expression
    target_strings_match_found: list[str | None] = [None] * len(list_of_strings)
    keys_match_found: list[list[str]] = [[] for _ in keys]
    for target_index, potential_match_string in enumerate(list_of_strings):
        for key_index, re_key in enumerate(keys):
            if re.fullmatch(re_key, potential_match_string) or (
                paths is not None and "/" in re_key and re.fullmatch(re_key, paths[target_index])
            ):
                if target_strings_match_found[target_index] is not None:
                    raise ValueError(
                        f"Multiple matches for '{potential_match_string}':"
                        f" '{target_strings_match_found[target_index]}' and '{re_key}'!"
                    )
                target_strings_match_found[target_index] = re_key
                index_list.append(target_index)
                names_list.append(potential_match_string)
                key_idx_list.append(key_index)
                keys_match_found[key_index].append(potential_match_string)
    # matches are collected in target order; a stable sort by key groups them in query order instead
    if preserve_order:
        order = sorted(range(len(index_list)), key=key_idx_list.__getitem__)
        index_list = [index_list[i] for i in order]
        names_list = [names_list[i] for i in order]
        key_idx_list = [key_idx_list[i] for i in order]
    all_matched = all(keys_match_found)
    if not all_matched and raise_when_no_match:
        # make this print nicely aligned for debugging
        msg = "\n"
        for key, value in zip(keys, keys_match_found):
            msg += f"\t{key}: {value}\n"
        msg += f"Available strings: {list(list_of_strings)}\n"
        raise ValueError(
            f"Not all regular expressions are matched! Please check that the regular expressions are correct: {msg}"
        )
    return tuple(index_list), tuple(names_list), tuple(key_idx_list), all_matched


def resolve_matching_names(
    keys: str | Sequence[str],
    list_of_strings: Sequence[str],
    preserve_order: bool = False,
    *,
    raise_when_no_match: bool = True,
    paths: Sequence[str] | None = None,
) -> tuple[list[int], list[str]]:
    """Match a list of query regular expressions against a list of strings and return the matched indices and names.

    When a list of query regular expressions is provided, the function checks each target string against each
    query regular expression and returns the indices of the matched strings and the matched strings.

    If the :attr:`preserve_order` is False, the ordering of the matched indices and names is the same as the order
    of the provided list of strings. This means that the ordering is dictated by the order of the target strings
    and not the order of the query regular expressions.

    If the :attr:`preserve_order` is True, the ordering of the matched indices and names is the same as the order
    of the provided list of query regular expressions.

    For example, consider the list of strings is ['a', 'b', 'c', 'd', 'e'] and the regular expressions are ['a|c', 'b'].
    If :attr:`preserve_order` is False, then the function will return the indices of the matched strings and the
    strings as: ([0, 1, 2], ['a', 'b', 'c']). When :attr:`preserve_order` is True, it will return them as:
    ([0, 2, 1], ['a', 'c', 'b']).

    Results are cached internally — repeated calls with the same arguments avoid redundant regex matching.

    Note:
        The function does not sort the indices. It returns the indices in the order they are found.

    Args:
        keys: A regular expression or a list of regular expressions to match the strings in the list.
        list_of_strings: A list of strings to match.
        preserve_order: Whether to preserve the order of the query keys in the returned values. Defaults to False.
        raise_when_no_match: Whether to raise a ``ValueError`` when not all regular expressions are matched.
            Defaults to True. When False, returns empty lists instead of raising.
        paths: Optional path per name. Patterns containing ``/`` also match these paths.
            The returned strings are always the original names.

    Returns:
        A tuple of lists containing the matched indices and names.

    Raises:
        ValueError: When multiple matches are found for a string in the list.
        ValueError: When not all regular expressions are matched and :attr:`raise_when_no_match` is True.
    """
    _keys = (keys,) if isinstance(keys, str) else tuple(keys)
    if paths is not None and len(paths) != len(list_of_strings):
        raise ValueError("Expected one path per name.")
    idx, names, _, all_matched = _resolve_matching_names_impl(
        _keys, tuple(list_of_strings), preserve_order, raise_when_no_match, None if paths is None else tuple(paths)
    )
    if not all_matched:
        return [], []
    return list(idx), list(names)


def clear_resolve_matching_names_cache() -> None:
    """Discard cached results shared by the name and name-value resolvers.

    Call this when the simulation scene is torn down so that cached
    entries from :func:`resolve_matching_names` and :func:`resolve_matching_names_values` do not accumulate
    across scene rebuilds in long-lived processes.
    """
    _resolve_matching_names_impl.cache_clear()


def resolve_matching_names_values(
    data: dict[str, Any],
    list_of_strings: Sequence[str],
    preserve_order: bool = False,
    strict: bool = True,
) -> tuple[list[int], list[str], list[Any]]:
    """Match a list of regular expressions in a dictionary against a list of strings and return
    the matched indices, names, and values.

    Regex matching results are cached, but values are read from ``data`` on every call. Use
    :func:`clear_resolve_matching_names_cache` to discard the cached matching results.

    If the :attr:`preserve_order` is False, the ordering of the matched indices and names is the same as the order
    of the provided list of strings. This means that the ordering is dictated by the order of the target strings
    and not the order of the query regular expressions.

    If the :attr:`preserve_order` is True, the ordering of the matched indices and names is the same as the order
    of the provided list of query regular expressions.

    For example, consider the dictionary is {"a|d|e": 1, "b|c": 2}, the list of strings is ['a', 'b', 'c', 'd', 'e'].
    If :attr:`preserve_order` is False, then the function will return the indices of the matched strings, the
    matched strings, and the values as: ([0, 1, 2, 3, 4], ['a', 'b', 'c', 'd', 'e'], [1, 2, 2, 1, 1]). When
    :attr:`preserve_order` is True, it will return them as:
    ([0, 3, 4, 1, 2], ['a', 'd', 'e', 'b', 'c'], [1, 1, 1, 2, 2]).

    Args:
        data: A dictionary of regular expressions and values to match the strings in the list.
        list_of_strings: A list of strings to match.
        preserve_order: Whether to preserve the order of the query keys in the returned values. Defaults to False.
        strict: Whether to require that all keys in the dictionary get matched. Defaults to True.

    Returns:
        A tuple of lists containing the matched indices, names, and values.

    Raises:
        TypeError: When the input argument :attr:`data` is not a dictionary.
        ValueError: When multiple matches are found for a string in the dictionary.
        ValueError: When not all regular expressions in the data keys are matched (if strict is True).
    """
    if not isinstance(data, dict):
        raise TypeError(f"Input argument `data` should be a dictionary. Received: {data}")
    items = tuple(data.items())
    idx, names, key_idx, _ = _resolve_matching_names_impl(
        tuple(key for key, _ in items), tuple(list_of_strings), preserve_order, strict, None
    )
    values = [value for _, value in items]
    return list(idx), list(names), [values[i] for i in key_idx]


def _resolve_matching_values_dense(value: dict[str, float | int] | float | int, names: list[str]) -> tuple[float, ...]:
    """Expand a scalar or regex-keyed mapping into dense per-name float values.

    Scalars broadcast to every name. Mapping entries resolve through
    :func:`resolve_matching_names_values`; names not matched by any pattern
    resolve to zero. This zero fill is the shared contract for actuator
    configuration values across model parsing and alias comparison.
    """
    if isinstance(value, (float, int)):
        return (float(value),) * len(names)
    indices, _, values = resolve_matching_names_values(value, names)
    resolved_values = [0.0] * len(names)
    for index, resolved_value in zip(indices, values, strict=True):
        resolved_values[index] = float(resolved_value)
    return tuple(resolved_values)


def find_unique_string_name(initial_name: str, is_unique_fn: Callable[[str], bool]) -> str:
    """Find a unique string name based on the predicate function provided.

    The string is appended with "_N", where N is a natural number, until the resultant string is unique.

    Args:
        initial_name: The initial string name.
        is_unique_fn: The predicate function to validate against.

    Returns:
        A unique string based on input function.
    """
    if is_unique_fn(initial_name):
        return initial_name
    iterator = 1
    while not is_unique_fn(result := f"{initial_name}_{iterator}"):
        iterator += 1
    return result


def find_root_prim_path_from_regex(prim_path_regex: str) -> tuple[str | None, int | None]:
    """Find the first prim above the regex pattern prim and its position.

    Args:
        prim_path_regex: Full prim path including the regex pattern prim.

    Returns:
        The prim path to the parent of the regex prim and the level of the regex prim in the USD stage tree.
        Both are None when the path contains no regex pattern.
    """
    regex_chars = set(r".^$*+?{}[]\|()")
    prim_paths_list = str(prim_path_regex).split("/")
    for root_idx, prim_path in enumerate(prim_paths_list):
        if regex_chars.intersection(prim_path):
            return "/".join(prim_paths_list[:root_idx]), root_idx
    return None, None


def list_intersection(list1: list[Any], list2: list[Any] | None) -> list[Any]:
    """Return the intersection of two lists.

    The returned list has elements that are in both input lists.

    Args:
        list1: The first list.
        list2: The second list.

    Returns:
        A new list containing elements that are in both input lists.

    """
    if list2 is None:
        return list1
    set2 = set(list2)
    return [x for x in list1 if x in set2]


@functools.lru_cache(maxsize=16)
def _lambdas_by_line(source: str) -> dict[int, list[ast.Lambda]]:
    """Index the lambdas of a source file by line, parsing the file once."""
    index = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Lambda):
            index.setdefault(node.lineno, []).append(node)
    return index


def _lambda_source(value: Callable) -> str:
    """Extract a lambda expression from the source file that defines it."""
    code = value.__code__
    lines, _ = inspect.findsource(value)
    positions = {(line, col, end_line, end_col) for line, end_line, col, end_col in code.co_positions() if end_col}

    def contains_code(node: ast.Lambda) -> bool:
        span = (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)
        # an enclosing lambda's code creates this one with exactly its span; its own code lies strictly inside
        return span not in positions and all(span[:2] <= pos[:2] and pos[2:] <= span[2:] for pos in positions)

    candidates = _lambdas_by_line("".join(lines)).get(code.co_firstlineno, [])
    # without column positions (python -X no_debug_ranges) lambdas sharing a line cannot be told apart
    if not positions and len(candidates) > 1:
        raise ValueError(
            f"Could not locate the source of lambda {value}: line {code.co_firstlineno} of {code.co_filename} holds"
            " several lambdas and the interpreter recorded no column positions."
        )
    # several lambdas may share a line: the innermost one containing the code's positions is the source
    nodes = [node for node in candidates if contains_code(node)]
    if not nodes:
        raise ValueError(f"Could not locate the source of lambda: {value}.")
    node = nodes[-1]
    if node.lineno == node.end_lineno:
        # AST columns are UTF-8 byte offsets
        return lines[node.lineno - 1].encode()[node.col_offset : node.end_col_offset].decode()
    # a lambda spanning lines may rely on its enclosing brackets, so join it into one expression
    return ast.unparse(node)
