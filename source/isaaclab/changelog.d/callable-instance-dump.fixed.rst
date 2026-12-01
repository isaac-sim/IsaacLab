* Fixed :func:`~isaaclab.utils.dict.class_to_dict` failing on a callable object without a ``__name__``, such as a
  configured reset state source; it is now serialized as its type, under ``_type``, and its fields, so
  ``params/env.yaml`` can be saved. :func:`~isaaclab.utils.dict.update_class_from_dict` reads such a dump back into
  the instance, and rejects a ``_type`` that is not the instance's.
* Fixed :func:`~isaaclab.utils.io.dump_yaml` pickling tensors, which :func:`~isaaclab.utils.io.load_yaml` cannot read
  back; tensors are written as their shape and dtype.
