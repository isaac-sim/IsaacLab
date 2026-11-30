* Fixed :func:`~isaaclab.utils.dict.class_to_dict` failing on a callable object without a ``__name__``, such as a
  configured reset state source; it is now serialized as its type, under ``_type``, and its fields, so
  ``params/env.yaml`` can be saved.
