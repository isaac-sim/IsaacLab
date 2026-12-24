* **Breaking:** Replaced backend ``launcher_type`` with ``runtime = RuntimeCfg(class_type=...)``.
  Update custom launcher constructors to accept ``(self, cfg, *, launcher_args)``.
* Reduced launch validation time by selecting physics and viewers during runtime discovery.
* **Breaking:** Omit ``--viz`` to run headlessly, including demos. Remove ``--viz none`` from existing commands.
  Pass ``--viz newton`` to open a viewer and ``--video`` to record SONIC.
