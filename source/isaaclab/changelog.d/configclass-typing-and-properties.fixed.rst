* Fixed :func:`~isaaclab.utils.configclass` on Python 3.14, where lazily evaluated annotations (PEP 649) are not
  stored in the class ``__dict__`` and config classes with fields failed with an annotation count mismatch.
* Fixed :func:`~isaaclab.utils.configclass` failing to construct a subclass whose base class defines a read-only
  property. Properties are no longer evaluated or assigned while copying members at construction.
* Fixed static type inference for :func:`~isaaclab.utils.configclass` by declaring it with
  :func:`typing.dataclass_transform`.
