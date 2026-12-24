* **Breaking:** Replaced backend ``launcher_type`` with ``runtime = RuntimeCfg(class_type=...)``.
  Update custom launcher constructors to accept ``(self, cfg, *, launcher_args)``.
* Reduced launch validation time by selecting physics and viewers during runtime discovery.
* **Breaking:** Tutorials and examples run without a GUI by default. Pass ``--viz newton`` to open a viewer.
