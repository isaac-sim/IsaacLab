# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test that env_cfg construction does not import forbidden backend modules.

``load_cfg_from_registry`` runs BEFORE SimulationApp is launched to inspect
the physics backend and decide whether Kit is needed at all.  Config classes
are pure data — they must be constructable without any runtime dependencies
that conflict with Kit's internal ``fork()`` or that require a running
simulator.

Forbidden categories
--------------------
1. **Backend / simulator runtime** (``pxr``, ``omni``, ``carb``, ``isaacsim``)
   — require SimulationApp / Kit to be initialized first.
2. **SciPy** — loads OpenBLAS which registers ``atfork`` handlers that crash
   Kit's internal ``fork()`` during startup.

Remediation patterns
--------------------
* Use ``lazy_loader.attach_stub`` in ``__init__.py`` files with a
  corresponding ``.pyi`` stub so that implementation modules are only
  imported when first accessed.
* Guard annotation-only imports with ``TYPE_CHECKING``.
* Store ``class_type`` / ``func`` fields as fully-qualified strings
  (e.g. ``"isaaclab.assets.articulation:Articulation"``); ``cfg.validate()``
  resolves them to callables after Kit has launched.
* Use local ``# noqa: PLC0415`` imports inside functions for Kit-dependent
  symbols that cannot be imported at module level before Kit is running.

Performance note
----------------
All task checks run in a **single subprocess** so that ``import isaaclab_tasks``
is paid only once, and every offender is reported from one test.
"""

import subprocess
import sys
import textwrap

# Forbidden module prefixes -- these must NOT appear in sys.modules after
# config loading because they require SimulationApp / a specific physics
# backend to be started first, or because they are heavyweight runtime
# libraries that should never be needed to construct pure-data config objects.
_FORBIDDEN_PREFIXES = (
    # Backend / simulator runtime (require SimulationApp / Kit)
    "pxr",  # USD Python bindings
    "omni",  # Omniverse runtime
    "carb",  # Carbonite framework
    "isaacsim",  # Isaac Sim modules
    # SciPy loads OpenBLAS which crashes Kit's fork()
    "scipy",
)

# Runs in a fresh interpreter: the parent test process may already hold forbidden modules.
_CHECK_SCRIPT = textwrap.dedent(f"""\
    import builtins, traceback

    import gymnasium
    import isaaclab_tasks  # noqa: F401
    import isaaclab_tasks_experimental  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    FORBIDDEN = {_FORBIDDEN_PREFIXES!r}
    task_names = sorted(n for n in gymnasium.registry if n.startswith("Isaac-") or n == "IsaacContrib-NIST-Franka")
    assert task_names, "no tasks registered"
    original_import = builtins.__import__
    offenders = []

    for task_name in task_names:
        violations = {{}}

        def hook(name, *args, **kwargs):
            top = name.split(".")[0]
            if top in FORBIDDEN and top not in violations:
                violations[top] = "".join(traceback.format_stack(limit=12))
            return original_import(name, *args, **kwargs)

        # sys.modules is not cleaned between tasks: the hook sees every import statement, cached or not.
        builtins.__import__ = hook
        try:
            load_cfg_from_registry(task_name, "env_cfg_entry_point")
        except Exception as exc:
            offenders.append(f"{{task_name}}: config load crashed: {{exc!r}}")
        finally:
            builtins.__import__ = original_import
        for module, stack in sorted(violations.items()):
            offenders.append(f"{{task_name}}: imported {{module}}\\n{{stack}}")

    print(f"checked {{len(task_names)}} tasks")
    if offenders:
        raise SystemExit("\\n\\n".join(offenders))
""")


def test_config_load_does_not_import_backend_modules():
    """Loading any registered task config must not import forbidden runtime modules.

    Config classes are pure data. They must not pull in backend modules (pxr, omni, carb, isaacsim) or
    heavyweight libraries (scipy). Every offending task is reported.

    Fix: use lazy_loader.attach_stub with .pyi stubs in __init__.py files, TYPE_CHECKING guards for
    annotation-only imports, and string references for class_type/func fields in cfg files.
    """
    result = subprocess.run([sys.executable, "-c", _CHECK_SCRIPT], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, (
        f"Config loading imported forbidden backend modules {_FORBIDDEN_PREFIXES} or crashed:\n{result.stderr[-20000:]}"
    )
    assert "checked " in result.stdout


def test_teleop_configs_resolve_and_validate_without_teleop():
    """Configs with optional Isaac Teleop integrations must resolve and validate without the package."""
    script = textwrap.dedent("""\
        import builtins
        import importlib.util

        original_import = builtins.__import__
        original_find_spec = importlib.util.find_spec

        def block_teleop(name, *args, **kwargs):
            if name == "isaaclab_teleop" or name.startswith("isaaclab_teleop."):
                raise ModuleNotFoundError("No module named 'isaaclab_teleop'", name="isaaclab_teleop")
            return original_import(name, *args, **kwargs)

        def hide_teleop(name, *args, **kwargs):
            if name == "isaaclab_teleop" or name.startswith("isaaclab_teleop."):
                return None
            return original_find_spec(name, *args, **kwargs)

        builtins.__import__ = block_teleop
        importlib.util.find_spec = hide_teleop

        import gymnasium
        import isaaclab_tasks  # noqa: F401
        from isaaclab.utils import validate
        from isaaclab_tasks.utils import resolve_task_config

        locomanip_package = "isaaclab_tasks.contrib.locomanip_pick_place."
        teleop_task_packages = (
            "isaaclab_tasks.contrib.stack.",
            "isaaclab_tasks.contrib.pick_place.",
            locomanip_package,
        )
        task_names = []
        covered_packages = set()
        for task_name, task_spec in gymnasium.registry.items():
            entry_point = task_spec.kwargs.get("env_cfg_entry_point")
            if not isinstance(entry_point, str):
                continue
            for package in teleop_task_packages:
                if entry_point.startswith(package):
                    task_names.append(task_name)
                    covered_packages.add(package)
                    break

        task_names.sort()
        assert task_names
        assert covered_packages == set(teleop_task_packages)

        for task_name in task_names:
            cfg, _ = resolve_task_config(task_name, "")
            validate(cfg)
            assert cfg.xr is None
            assert cfg.isaac_teleop is None
            entry_point = gymnasium.registry[task_name].kwargs["env_cfg_entry_point"]
            if entry_point.startswith(locomanip_package):
                assert cfg.scene.left_hand_contact is not None
                assert cfg.scene.right_hand_contact is not None
                assert cfg.scene.robot.spawn.activate_contact_sensors
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"Subprocess failed:\n--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


def test_humanoid_standalone_preparation_without_teleop():
    """Registered humanoid tasks must prepare standalone physics without the Isaac Teleop package."""
    script = textwrap.dedent("""\
        import builtins
        import importlib.util

        original_import = builtins.__import__
        original_find_spec = importlib.util.find_spec

        def block_teleop(name, *args, **kwargs):
            if name == "isaaclab_teleop" or name.startswith("isaaclab_teleop."):
                raise ModuleNotFoundError("No module named 'isaaclab_teleop'", name="isaaclab_teleop")
            return original_import(name, *args, **kwargs)

        def hide_teleop(name, *args, **kwargs):
            if name == "isaaclab_teleop" or name.startswith("isaaclab_teleop."):
                return None
            return original_find_spec(name, *args, **kwargs)

        builtins.__import__ = block_teleop
        importlib.util.find_spec = hide_teleop

        import gymnasium
        import isaaclab_tasks  # noqa: F401
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.utils import validate
        from isaaclab_tasks.utils import resolve_task_config

        class ConstructionReached(Exception):
            pass

        def stop_before_simulation(self, cfg, *args, **kwargs):
            self._is_closed = True
            raise ConstructionReached

        ManagerBasedRLEnv.__init__ = stop_before_simulation

        standalone_tasks = (
            ("IsaacContrib-PickPlace-GR1T2-Abs", "ovphysx"),
            ("IsaacContrib-PickPlace-GR1T2-Abs", "newton_mjwarp"),
            ("IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs", "ovphysx"),
            ("IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs", "newton_mjwarp"),
            ("IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs", "newton_mjwarp"),
        )
        for task_name, physics in standalone_tasks:
            cfg, _ = resolve_task_config(task_name, "", overrides=[f"physics={physics}"])
            try:
                gymnasium.make(task_name, cfg=cfg)
            except ConstructionReached:
                pass
            else:
                raise AssertionError("Registered constructor did not reach the simulation boundary")
            validate(cfg)
            assert cfg.isaac_teleop is None
            assert cfg._prepared_physics_backend == physics
        # Launchers prepare before simulator startup, where these imports are unsafe.
        import sys
        loaded = sorted({name.split(".")[0] for name in sys.modules} & {"scipy", "pinocchio", "pink", "qpsolvers"})
        assert not loaded, f"preparation imported {loaded}"
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"Subprocess failed:\n--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
