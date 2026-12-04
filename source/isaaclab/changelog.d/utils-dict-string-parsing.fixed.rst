* Fixed :func:`~isaaclab.utils.dict.update_class_from_dict` failing on frozen dataclass members, which are now
  rebuilt, and dropping values given as one-shot iterators.
* Fixed :func:`~isaaclab.utils.dict.class_to_dict` and :func:`~isaaclab.utils.dict.update_class_from_dict` failing on
  non-string dictionary keys.
* Fixed :func:`~isaaclab.utils.dict.convert_dict_to_backend` ignoring an iterator ``array_types`` in nested dictionaries.
* Fixed :func:`~isaaclab.utils.dict.update_dict` failing when a nested mapping replaces a non-mapping or read-only value.
* Fixed :func:`~isaaclab.utils.string.callable_to_string` truncating lambdas at the first comma or line end, and
  serializing callables nested under classes, such as ``collections:Counter.update`` or an inherited classmethod,
  to a reference that does not resolve.
* Fixed :func:`~isaaclab.utils.string.string_to_callable` and config strings not resolving dotted references
  such as ``module:Outer.Inner``.
* Fixed :func:`~isaaclab.utils.string.string_to_slice` rejecting ``repr`` output such as ``slice(None, -3, None)``
  and accepting trailing text.
* Fixed :func:`~isaaclab.utils.string.find_root_prim_path_from_regex` missing regex metacharacters such as
  ``.``, ``+`` and ``\d``.
* Fixed config construction failing on frozen dataclass members that hold callable strings. They are now rebuilt
  with the wrapped value instead of assigned in place.
