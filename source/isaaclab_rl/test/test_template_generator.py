# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import ast
import importlib.util
import json
import pkgutil
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import gymnasium as gym
import pytest
import tomllib
import torch

from isaaclab.utils import editor as editor_utils

ROOT_DIR = Path(__file__).resolve().parents[3]
TEMPLATE_TOOL_DIR = ROOT_DIR / "tools" / "template"
sys.path.insert(0, str(TEMPLATE_TOOL_DIR))

import generator  # noqa: E402
from generator import generate, get_algorithms_per_rl_library  # noqa: E402

_SINGLE_AGENT_RL_LIBRARIES = [
    {"name": "rl_games", "algorithms": ["ppo"]},
    {"name": "rsl_rl", "algorithms": ["distillation", "ppo"]},
    {"name": "skrl", "algorithms": ["amp", "ppo"]},
    {"name": "sb3", "algorithms": ["ppo"]},
]

_MULTI_AGENT_RL_LIBRARIES = [
    {"name": "skrl", "algorithms": ["ippo", "mappo"]},
]


def _task_name(project_name: str, external: bool = False) -> str:
    """Return the generated task name stem for a project name."""
    if external:
        return "Balance"
    return "-".join(item.capitalize() for item in project_name.split("_"))


def _task_folder(project_name: str, workflow_type: str, external: bool = False) -> str:
    """Return the generated task folder name for a project name."""
    task_name = _task_name(project_name, external)
    if workflow_type == "multi-agent":
        task_name += "-Marl"
    return task_name.replace("-", "_").lower()


def _task_class(project_name: str, workflow_type: str, external: bool = False) -> str:
    """Return the generated task class stem for a project name."""
    task_name = _task_name(project_name, external)
    if workflow_type == "multi-agent":
        task_name += "-Marl"
    return task_name.replace("-", "")


def _task_id(project_name: str, workflow_name: str, workflow_type: str, external: bool) -> str:
    """Return the generated Gym task id."""
    prefix = "".join(item.capitalize() for item in project_name.split("_")) if external else "Isaac"
    task_name = _task_name(project_name, external)
    if workflow_type == "multi-agent":
        task_name += "-Marl"
    if external:
        task_name += "-Cartpole"
    if workflow_name == "direct":
        return f"{prefix}-{task_name}-Direct"
    return f"{prefix}-{task_name}"


def _task_dir(root_dir: Path, project_name: str, workflow_name: str, workflow_type: str, external: bool) -> Path:
    """Return the generated task directory."""
    tasks_dir = root_dir
    if external:
        tasks_dir = root_dir / project_name / "src" / project_name / "tasks"
    family = _task_folder(project_name, workflow_type, external)
    if workflow_name == "direct":
        family += "_direct"
    return tasks_dir / family / "config" / "cartpole"


def _load_registration_module(task_dir: Path, module_name: str) -> None:
    """Execute a generated task registration module without importing its parent package."""
    spec = importlib.util.spec_from_file_location(
        module_name, task_dir / "__init__.py", submodule_search_locations=[str(task_dir)]
    )
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        for name in list(sys.modules):
            if name == module_name or name.startswith(f"{module_name}."):
                sys.modules.pop(name, None)


def _unregister(task_id: str) -> None:
    """Remove a generated Gym task id from the process-local registry."""
    gym.envs.registration.registry.pop(task_id, None)


@pytest.mark.parametrize(
    ("single_agent", "multi_agent", "expected"),
    [
        (
            True,
            False,
            {
                "rl_games": ["PPO"],
                "rsl_rl": ["PPO", "DISTILLATION"],
                "skrl": ["PPO", "AMP"],
                "sb3": ["PPO"],
            },
        ),
        (
            False,
            True,
            {
                "rl_games": [],
                "rsl_rl": [],
                "skrl": ["IPPO", "MAPPO"],
                "sb3": [],
            },
        ),
        (
            True,
            True,
            {
                "rl_games": ["PPO"],
                "rsl_rl": ["PPO", "DISTILLATION"],
                "skrl": ["PPO", "AMP", "IPPO", "MAPPO"],
                "sb3": ["PPO"],
            },
        ),
    ],
)
def test_get_algorithms_per_rl_library_filters_by_workflow_type(single_agent, multi_agent, expected):
    """Check that the CLI-facing algorithm discovery matches supported workflow types."""
    assert get_algorithms_per_rl_library(single_agent=single_agent, multi_agent=multi_agent) == expected


@pytest.mark.parametrize("external", [False, True])
def test_generator_registers_single_agent_rl_config_entry_points_for_all_libraries(tmp_path, monkeypatch, external):
    """Generate single-agent tasks and verify every RL library gets the registry key its train script expects."""
    project_name = f"template_single_{'external' if external else 'internal'}"
    root_dir = tmp_path / ("external_root" if external else "internal_tasks")
    monkeypatch.setattr(generator, "_setup_git_repo", lambda project_dir: None)
    if not external:
        monkeypatch.setattr(generator, "TASKS_DIR", str(root_dir))

    specification = {
        "external": external,
        "name": project_name,
        "workflows": [
            {"name": "manager-based", "type": "single-agent"},
            {"name": "direct", "type": "single-agent"},
        ],
        "rl_libraries": _SINGLE_AGENT_RL_LIBRARIES,
    }
    if external:
        specification["path"] = str(root_dir)

    generate(specification)

    if not external:
        # generated internal task families are importable packages
        task_family = _task_folder(project_name, "single-agent")
        discovered = {info.name for info in pkgutil.iter_modules([str(root_dir)]) if info.ispkg}
        assert {task_family, f"{task_family}_direct"} <= discovered

    for workflow_name in ["manager-based", "direct"]:
        workflow_type = "single-agent"
        task_id = _task_id(project_name, workflow_name, workflow_type, external)
        task_dir = _task_dir(root_dir, project_name, workflow_name, workflow_type, external)
        module_name = f"_template_test_{project_name}_{workflow_name.replace('-', '_')}"
        _unregister(task_id)
        _load_registration_module(task_dir, module_name)

        spec = gym.spec(task_id)
        task_folder = _task_folder(project_name, workflow_type, external)
        task_class = _task_class(project_name, workflow_type, external)
        agents_module = f"{module_name}.agents"
        env_filename = "env" if external else f"{task_folder}_env"
        env_cfg_filename = "env_cfg" if external else f"{task_folder}_env_cfg"

        assert spec.entry_point == f"{module_name}.{env_filename}:{task_class}Env"

        assert spec.kwargs["env_cfg_entry_point"] == f"{module_name}.{env_cfg_filename}:{task_class}EnvCfg"
        assert spec.kwargs["rl_games_cfg_entry_point"] == f"{agents_module}:rl_games_ppo_cfg.yaml"
        assert (
            spec.kwargs["rsl_rl_distillation_cfg_entry_point"]
            == f"{agents_module}.rsl_rl_distillation_cfg:DistillationRunnerCfg"
        )
        assert spec.kwargs["rsl_rl_cfg_entry_point"] == f"{agents_module}.rsl_rl_ppo_cfg:PPORunnerCfg"
        assert spec.kwargs["skrl_amp_cfg_entry_point"] == f"{agents_module}:skrl_amp_cfg.yaml"
        assert spec.kwargs["skrl_cfg_entry_point"] == f"{agents_module}:skrl_ppo_cfg.yaml"
        assert spec.kwargs["sb3_cfg_entry_point"] == f"{agents_module}:sb3_ppo_cfg.yaml"
        assert "skrl_ppo_cfg_entry_point" not in spec.kwargs

        if workflow_name == "manager-based":
            env_source = (task_dir / f"{env_filename}.py").read_text()
            env_cfg_source = (task_dir / f"{env_cfg_filename}.py").read_text()
            assert "self.amp_observation_space = spaces.Box" in env_source
            assert "def collect_reference_motions(" in env_source
            assert f'step_fn = "{{DIR}}.{env_filename}:amp_step"' in env_cfg_source

        _unregister(task_id)


@pytest.mark.parametrize("initial_content", ["cartpole", "stubbed"])
def test_generated_manager_amp_environment_preserves_terminal_observations(tmp_path, initial_content):
    """AMP transitions must end with the terminal observation before same-step autoreset."""
    specification = {
        "external": True,
        "name": "test",
        "task_name": "test",
        "initial_content": initial_content,
        "workflows": [{"name": "manager-based", "type": "single-agent"}],
        "rl_libraries": [{"name": "skrl", "algorithms": ["amp"]}],
    }
    generated = generator._generate_tasks(specification, str(tmp_path))
    task = generated[0]["task"]
    env_source = (Path(task["dir"]) / f"{task['env_filename']}.py").read_text()
    module = ast.parse(env_source)
    step_node = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "amp_step")
    future_import = next(
        node for node in module.body if isinstance(node, ast.ImportFrom) and node.module == "__future__"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[future_import, step_node], type_ignores=[]), "<generated-env>", "exec"), namespace)
    terminated = torch.tensor([True, False])
    policy_observations = iter(
        [{"policy": torch.tensor([[3.0, 30.0], [4.0, 40.0]])}, {"policy": torch.tensor([[100.0, 1000.0], [4.0, 40.0]])}]
    )
    env = types.SimpleNamespace(
        cfg=types.SimpleNamespace(num_amp_observations=2, decimation=1, sim=types.SimpleNamespace(render_interval=1)),
        num_envs=2,
        device="cpu",
        amp_observation_size=4,
        amp_observation_buffer=torch.tensor([[[1.0, 10.0], [0.0, 9.0]], [[2.0, 20.0], [0.0, 19.0]]]),
        extras={},
        step_dt=0.1,
        physics_dt=0.1,
        render_enabled=False,
        has_rtx_sensors=False,
        video_recorders=[],
        _physics_handles_actions=True,
        _physics_handles_decimation=True,
        _sim_step_counter=0,
        common_step_counter=0,
        episode_length_buf=torch.zeros(2, dtype=torch.long),
        _reset_idx=lambda env_ids: None,
        action_manager=types.SimpleNamespace(process_action=lambda action: None),
        sim=types.SimpleNamespace(needs_visualization_step=False, step=lambda **kwargs: None, forward=lambda: None),
        scene=types.SimpleNamespace(update=lambda dt: None),
        termination_manager=types.SimpleNamespace(
            compute=lambda: terminated, terminated=terminated, time_outs=torch.tensor([False, False])
        ),
        reward_manager=types.SimpleNamespace(compute=lambda dt: torch.zeros(2)),
        command_manager=types.SimpleNamespace(compute=lambda dt: None),
        event_manager=types.SimpleNamespace(active_terms=[]),
        observation_manager=types.SimpleNamespace(compute=lambda **kwargs: next(policy_observations)),
    )

    _, _, _, _, returned_extras = namespace["amp_step"](env, torch.zeros((2, 1)))

    torch.testing.assert_close(
        returned_extras["amp_obs"], torch.tensor([[3.0, 30.0, 1.0, 10.0], [4.0, 40.0, 2.0, 20.0]])
    )
    torch.testing.assert_close(
        env.amp_observation_buffer,
        torch.tensor([[[100.0, 1000.0], [100.0, 1000.0]], [[4.0, 40.0], [2.0, 20.0]]]),
    )


@pytest.mark.parametrize("external", [False, True])
def test_generator_registers_multi_agent_skrl_config_entry_points(tmp_path, monkeypatch, external):
    """Mixed projects must register only the SKRL algorithms valid for each workflow."""
    project_name = f"template_multi_{'external' if external else 'internal'}"
    root_dir = tmp_path / ("external_root" if external else "internal_tasks")
    monkeypatch.setattr(generator, "_setup_git_repo", lambda project_dir: None)
    if not external:
        monkeypatch.setattr(generator, "TASKS_DIR", str(root_dir))

    specification = {
        "external": external,
        "name": project_name,
        "workflows": [
            {"name": "direct", "type": "single-agent"},
            {"name": "direct", "type": "multi-agent"},
        ],
        "rl_libraries": [{"name": "skrl", "algorithms": ["amp", "ppo", "ippo", "mappo"]}],
    }
    if external:
        specification["path"] = str(root_dir)

    generate(specification)

    if external:
        # generated VS Code launch configs select the matching skrl algorithm
        launch_config = (root_dir / project_name / ".vscode" / "tools" / "launch.template.json").read_text()
        assert '"module": "isaaclab"' in launch_config
        assert "scripts/skrl" not in launch_config
        for algorithm in ["AMP", "PPO", "IPPO", "MAPPO"]:
            assert f'"--algorithm", "{algorithm}"' in launch_config

    single_task_id = _task_id(project_name, "direct", "single-agent", external)
    single_task_dir = _task_dir(root_dir, project_name, "direct", "single-agent", external)
    _unregister(single_task_id)
    _load_registration_module(single_task_dir, f"_template_test_{project_name}_single")
    single_spec = gym.spec(single_task_id)
    assert single_spec.kwargs["default_agent"] == "skrl"
    assert single_spec.kwargs["skrl_cfg_entry_point"].endswith(":skrl_ppo_cfg.yaml")
    assert single_spec.kwargs["skrl_amp_cfg_entry_point"].endswith(":skrl_amp_cfg.yaml")
    assert "skrl_ippo_cfg_entry_point" not in single_spec.kwargs
    assert "skrl_mappo_cfg_entry_point" not in single_spec.kwargs
    assert {path.name for path in (single_task_dir / "agents").glob("skrl_*_cfg.yaml")} == {
        "skrl_amp_cfg.yaml",
        "skrl_ppo_cfg.yaml",
    }
    _unregister(single_task_id)

    task_id = _task_id(project_name, "direct", "multi-agent", external)
    task_dir = _task_dir(root_dir, project_name, "direct", "multi-agent", external)
    module_name = f"_template_test_{project_name}_direct"
    _unregister(task_id)
    _load_registration_module(task_dir, module_name)

    spec = gym.spec(task_id)
    task_folder = _task_folder(project_name, "multi-agent", external)
    task_class = _task_class(project_name, "multi-agent", external)
    agents_module = f"{module_name}.agents"
    env_filename = "env" if external else f"{task_folder}_env"
    env_cfg_filename = "env_cfg" if external else f"{task_folder}_env_cfg"

    assert spec.entry_point == f"{module_name}.{env_filename}:{task_class}Env"
    assert spec.kwargs["env_cfg_entry_point"] == f"{module_name}.{env_cfg_filename}:{task_class}EnvCfg"
    assert spec.kwargs["default_agent"] == "skrl"
    assert spec.kwargs["skrl_ippo_cfg_entry_point"] == f"{agents_module}:skrl_ippo_cfg.yaml"
    assert spec.kwargs["skrl_mappo_cfg_entry_point"] == f"{agents_module}:skrl_mappo_cfg.yaml"
    assert spec.kwargs["skrl_cfg_entry_point"] == spec.kwargs["skrl_mappo_cfg_entry_point"]
    assert "skrl_amp_cfg_entry_point" not in spec.kwargs
    assert {path.name for path in (task_dir / "agents").glob("skrl_*_cfg.yaml")} == {
        "skrl_ippo_cfg.yaml",
        "skrl_mappo_cfg.yaml",
    }

    _unregister(task_id)


@pytest.mark.parametrize(
    ("library", "requested_algorithm", "algorithm", "workflow_type"),
    [
        ("skrl", "AMP", "amp", "single-agent"),
        ("rsl_rl", "distillation", "distillation", "single-agent"),
        ("skrl", "ippo", "ippo", "multi-agent"),
    ],
)
def test_generator_registers_sole_non_ppo_algorithm_as_canonical(
    tmp_path, monkeypatch, library, requested_algorithm, algorithm, workflow_type
):
    """A generated task must remain runnable without an explicit algorithm selector."""
    project_name = f"template_canonical_{algorithm}"
    root_dir = tmp_path / "internal_tasks"
    monkeypatch.setattr(generator, "TASKS_DIR", str(root_dir))
    generate(
        {
            "external": False,
            "name": project_name,
            "workflows": [{"name": "direct", "type": workflow_type}],
            "rl_libraries": [{"name": library, "algorithms": [requested_algorithm]}],
        }
    )

    task_id = _task_id(project_name, "direct", workflow_type, external=False)
    task_dir = _task_dir(root_dir, project_name, "direct", workflow_type, external=False)
    _unregister(task_id)
    _load_registration_module(task_dir, f"_template_test_{project_name}")
    kwargs = gym.spec(task_id).kwargs
    assert kwargs["default_agent"] == library
    assert kwargs[f"{library}_cfg_entry_point"] == kwargs[f"{library}_{algorithm}_cfg_entry_point"]
    _unregister(task_id)


@pytest.mark.parametrize(
    ("workflow", "algorithm", "error"),
    [
        ("direct:single-agent", "bogus", "not supported by the selected workflows"),
        ("direct:single-agent", "ippo", "not supported by the selected workflows"),
        ("manager-based:multi-agent", "mappo", "Manager-based workflows only support single-agent tasks"),
    ],
)
def test_generator_rejects_unsupported_workflows_and_algorithms(tmp_path, monkeypatch, workflow, algorithm, error):
    """Unsupported selections must fail before generating unusable task files."""
    monkeypatch.setattr(generator, "TASKS_DIR", str(tmp_path))
    workflow_name, workflow_type = workflow.split(":")
    with pytest.raises(ValueError, match=error):
        generate(
            {
                "external": False,
                "name": "template_invalid_algorithm",
                "workflows": [{"name": workflow_name, "type": workflow_type}],
                "rl_libraries": [{"name": "skrl", "algorithms": [algorithm]}],
            }
        )
    assert not list(tmp_path.iterdir())


def test_external_project_uses_src_layout_and_installed_isaaclab_commands(tmp_path, monkeypatch):
    """Generated projects must expose an installable src package to the Isaac Lab CLI."""
    project_name = "template_uv_project"
    root_dir = tmp_path / "external_root"
    monkeypatch.setattr(generator, "_setup_git_repo", lambda project_dir: None)

    generate(
        {
            "external": True,
            "path": str(root_dir),
            "name": project_name,
            "workflows": [{"name": "direct", "type": "single-agent"}],
            "rl_libraries": [
                {"name": "rsl_rl", "algorithms": ["ppo"]},
                {"name": "skrl", "algorithms": ["ppo"]},
            ],
        }
    )

    project_dir = root_dir / project_name
    with (project_dir / "pyproject.toml").open("rb") as file:
        package = tomllib.load(file)

    assert package["build-system"] == {
        "requires": ["uv_build>=0.12.6,<0.13"],
        "build-backend": "uv_build",
    }
    assert package["project"]["dependencies"] == ["isaaclab[rsl-rl,skrl]"]
    assert package["tool"]["pyright"] == {
        "include": ["src", "scripts", "tests"],
        "exclude": ["**/__pycache__", "**/logs", ".git", ".venv", ".vscode"],
        "typeCheckingMode": "basic",
    }
    assert package["project"]["entry-points"]["isaaclab.tasks"] == {project_name: f"{project_name}.tasks"}
    assert package["tool"]["uv"]["build-backend"]["module-name"] == project_name
    assert (project_dir / "src" / project_name / "__init__.py").is_file()
    assert not (project_dir / "source").exists()
    assert {path.name for path in (project_dir / "scripts").iterdir()} == {"list_envs.py"}
    assert "pyrightconfig.json" in (project_dir / ".gitignore").read_text()
    assert (
        "python.analysis.extraPaths" not in (project_dir / ".vscode" / "tools" / "settings.template.json").read_text()
    )
    assert not (project_dir / ".vscode" / "tools" / "setup_vscode.py").exists()
    assert "uv run isaaclab --editor" in (project_dir / ".vscode" / "tasks.json").read_text()


def test_editor_setup_combines_simulator_local_and_installed_paths(tmp_path, monkeypatch):
    """The generated Pyright child config must preserve project policy and cover every installation mode."""
    project_dir = tmp_path / "project"
    (project_dir / "source" / "local_package").mkdir(parents=True)
    (project_dir / "src" / "generated_project").mkdir(parents=True)
    (project_dir / "pyproject.toml").write_text('[tool.pyright]\ntypeCheckingMode = "basic"\n')
    isaacsim_dir = tmp_path / "isaacsim"
    (isaacsim_dir / ".vscode").mkdir(parents=True)
    (isaacsim_dir / ".vscode" / "settings.json").write_text(
        '{"python.analysis.extraPaths": ["exts/isaacsim.core.api", "extscache/omni.kit.foo"]}'
    )
    installed_root = tmp_path / "editable" / "isaaclab"
    installed_root.mkdir(parents=True)

    monkeypatch.setattr(editor_utils, "find_isaaclab_package_paths", lambda: [installed_root])

    extra_paths = editor_utils.build_extra_paths(project_dir, isaacsim_dir)
    editor_utils.write_pyright_config(project_dir, extra_paths)
    config = json.loads((project_dir / "pyrightconfig.json").read_text())

    assert config["extends"] == "./pyproject.toml"
    assert config["extraPaths"] == [
        (isaacsim_dir / "exts" / "isaacsim.core.api").as_posix(),
        (isaacsim_dir / "extscache" / "omni.kit.foo").as_posix(),
        "source/local_package",
        "src",
        installed_root.as_posix(),
    ]


@pytest.mark.parametrize("interpreter", [sys.executable, r"C:\Users\me\.venv\Scripts\python.exe"])
def test_editor_setup_uses_workspace_templates(tmp_path, monkeypatch, interpreter):
    """Editor setup must generate valid workspace files without a project-local Python wrapper."""
    monkeypatch.setattr(sys, "executable", interpreter)
    project_dir = tmp_path / "project"
    tools_dir = project_dir / ".vscode" / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "settings.template.json").write_text('{"python.defaultInterpreterPath": ""}\n')
    (tools_dir / "launch.template.json").write_text('{"version": "0.2.0", "configurations": []}\n')
    isaacsim_dir = tmp_path / "isaacsim"
    (isaacsim_dir / ".vscode").mkdir(parents=True)
    (isaacsim_dir / ".vscode" / "settings.json").write_text('{"python.analysis.extraPaths": []}')
    monkeypatch.setattr(editor_utils, "find_isaaclab_package_paths", lambda: [])

    editor_utils.setup_editor(project_dir, isaac_path=str(isaacsim_dir))

    settings = (project_dir / ".vscode" / "settings.json").read_text()
    assert "automatically generated by `isaaclab --editor`" in settings
    settings_json = json.loads("".join(line for line in settings.splitlines() if not line.startswith("//")))
    assert settings_json["python.defaultInterpreterPath"] == Path(interpreter).as_posix()
    assert (project_dir / ".vscode" / "launch.json").is_file()
    assert not (tools_dir / "setup_vscode.py").exists()
    assert json.loads((project_dir / "pyrightconfig.json").read_text()) == {"extraPaths": []}


@pytest.mark.parametrize("path_exists", [False, True])
def test_editor_setup_rejects_invalid_explicit_isaac_sim_path(tmp_path, path_exists):
    """An invalid user-selected installation must not silently select a different Isaac Sim."""
    invalid_path = tmp_path / "invalid"
    if path_exists:
        invalid_path.mkdir()
    with pytest.raises(ValueError, match="Not an Isaac Sim directory"):
        editor_utils.resolve_isaacsim_dir(tmp_path, str(invalid_path))


def _all_libraries() -> list[dict]:
    """Every rl library with every algorithm it supports across both workflow types."""
    algorithms = get_algorithms_per_rl_library(single_agent=True, multi_agent=True)
    return [{"name": name, "algorithms": [a.lower() for a in algos]} for name, algos in algorithms.items() if algos]


# Backend runtime modules that must not be imported while a config is loaded (before SimulationApp); see PR #5826.
_FORBIDDEN_RUNTIME_MODULES = {"pxr", "omni", "carb", "isaacsim", "usdrt"}


def _top_level_imported_roots(source: str) -> set[str]:
    """Return root package names imported directly at module scope.

    Imports inside functions and ``TYPE_CHECKING`` blocks are ignored.
    """
    roots: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize(
    ("external", "initial_content", "amp_selected"),
    [
        (True, "cartpole", True),
        (False, "cartpole", True),
        (True, "stubbed", True),
        (True, "stubbed", False),
    ],
)
def test_generated_files_cover_requested_agents_and_compile(
    tmp_path, monkeypatch, external, initial_content, amp_selected
):
    """Generated workflows contain valid agent files and defer runtime imports.

    The external Cartpole case is also imported with ``omni``/``pxr`` blocked (NVBug 6251247): the generated package
    ``__init__`` must stay passive.
    """
    project_name = f"template_imports_{'external' if external else 'internal'}"
    root_dir = tmp_path / ("external_root" if external else "internal_tasks")
    monkeypatch.setattr(generator, "_setup_git_repo", lambda project_dir: None)
    if not external:
        monkeypatch.setattr(generator, "TASKS_DIR", str(root_dir))

    robot_name = "so101" if initial_content == "stubbed" else "cartpole"
    rl_libraries = _all_libraries()
    if not amp_selected:
        for library in rl_libraries:
            library["algorithms"] = [algorithm for algorithm in library["algorithms"] if algorithm != "amp"]

    specification = {
        "external": external,
        "name": project_name,
        "initial_content": initial_content,
        "workflows": [
            {"name": "direct", "type": "single-agent"},
            {"name": "manager-based", "type": "single-agent"},
            {"name": "direct", "type": "multi-agent"},
        ],
        "rl_libraries": rl_libraries,
    }
    if external:
        specification["path"] = str(root_dir)
        specification["robot_name"] = robot_name

    generate(specification)

    python_files = list(root_dir.rglob("*.py"))
    assert python_files, "generator produced no Python files"
    for path in python_files:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")
        if path.name in {"env.py", "env_cfg.py"} or path.name.endswith(("_env.py", "_env_cfg.py")):
            forbidden = _top_level_imported_roots(source) & _FORBIDDEN_RUNTIME_MODULES
            assert not forbidden, f"{path} imports {sorted(forbidden)} before SimulationApp"

    for workflow in specification["workflows"]:
        libraries = _MULTI_AGENT_RL_LIBRARIES if workflow["type"] == "multi-agent" else _SINGLE_AGENT_RL_LIBRARIES
        task_dir = _task_dir(root_dir, project_name, workflow["name"], workflow["type"], external).parent / robot_name
        filename = _task_folder(project_name, workflow["type"], external)
        env_cfg_filename = "env_cfg.py" if external else f"{filename}_env_cfg.py"
        env_filename = "env.py" if external else f"{filename}_env.py"
        assert (task_dir / "__init__.py").is_file()
        assert (task_dir / env_cfg_filename).is_file()
        assert (task_dir / env_filename).is_file() == (workflow["name"] == "direct" or amp_selected)
        if initial_content == "stubbed" and workflow["name"] == "manager-based":
            mdp_dir = task_dir.parents[1] / "mdp"
            assert all(
                (mdp_dir / f"{term}.py").is_file() for term in ("observations", "events", "rewards", "terminations")
            )
        agents_dir = task_dir / "agents"
        expected_files = set()
        for library in libraries:
            for algorithm in library["algorithms"]:
                if algorithm == "amp" and not amp_selected:
                    continue
                extension = ".py" if library["name"] == "rsl_rl" else ".yaml"
                expected_files.add(f"{library['name']}_{algorithm}_cfg{extension}")
        assert {path.name for path in agents_dir.glob("*_cfg.*")} == expected_files

    if not external or initial_content == "stubbed":
        return

    project_dir = root_dir / project_name
    # external direct environments reference their generated config module for type checking
    env_file = project_dir / "src" / project_name / "tasks" / "balance_direct" / "config" / "cartpole" / "env.py"
    type_checking_imports = [
        node.module
        for node in ast.walk(ast.parse(env_file.read_text()))
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is not None
    ]
    assert "env_cfg" in type_checking_imports
    assert (env_file.parent / "env_cfg.py").is_file()

    program = textwrap.dedent(
        f"""
        import sys

        class _Blocker:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("omni", "pxr"):
                    raise ImportError(f"BLOCKED eager import of {{name!r}} at package import time")
                return None

        sys.path.insert(0, {str(project_dir / "src")!r})
        sys.meta_path.insert(0, _Blocker())
        import {project_name}  # noqa: F401
        print("OK")
        """
    )
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert result.returncode == 0, (
        f"importing the generated package eagerly pulled omni/pxr:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_generated_manager_based_env_cfg_resolution_is_omni_and_pxr_free(tmp_path, monkeypatch):
    """NVBug 6251258/6257159: resolving a generated env config must not pull ``omni``/``pxr``.

    The training scripts use the deferred-launch pattern: ``resolve_task_config`` imports and
    instantiates the env config *before* ``launch_simulation`` starts Kit. If the env config (or an
    MDP term it references) eagerly loads ``pxr``, the USD plugins initialize out of order and Kit
    aborts with ``TfNotice ... has not been created yet``. We resolve the generated manager-based env
    config in a subprocess with ``omni``/``pxr`` blocked.
    """
    project_name = "template_env_safe"
    root_dir = tmp_path / "external_root"
    monkeypatch.setattr(generator, "_setup_git_repo", lambda project_dir: None)
    generate(
        {
            "external": True,
            "path": str(root_dir),
            "name": project_name,
            "workflows": [{"name": "manager-based", "type": "single-agent"}],
            "rl_libraries": [{"name": "skrl", "algorithms": ["ppo"]}],
        }
    )
    source_dir = root_dir / project_name / "src"
    task_folder = _task_folder(project_name, "single-agent", external=True)
    env_cfg_module = f"{project_name}.tasks.{task_folder}.config.cartpole.env_cfg"
    env_cfg_class = f"{_task_class(project_name, 'single-agent', external=True)}EnvCfg"

    program = textwrap.dedent(
        f"""
        import sys

        class _Blocker:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("omni", "pxr"):
                    raise ImportError(f"BLOCKED eager import of {{name!r}} before launch_simulation")
                return None

        sys.path.insert(0, {str(source_dir)!r})
        sys.meta_path.insert(0, _Blocker())

        import importlib

        cfg_module = importlib.import_module({env_cfg_module!r})
        getattr(cfg_module, {env_cfg_class!r})()  # instantiate to evaluate scene/mdp field defaults
        print("OK")
        """
    )
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert result.returncode == 0, (
        f"generated env config eagerly pulled omni/pxr:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


@pytest.mark.parametrize("initial_content", ["cartpole", "stubbed"])
def test_generated_external_project_registers_tasks_on_tasks_import(tmp_path, monkeypatch, initial_content):
    """A freshly generated external project must register all tasks when its task package is imported.

    The project root is intentionally passive; importing its task entry point performs registration.
    """
    project_name = "template_reg_import"
    root_dir = tmp_path / "external_root"
    monkeypatch.setattr(generator, "_setup_git_repo", lambda project_dir: None)
    generate(
        {
            "external": True,
            "path": str(root_dir),
            "name": project_name,
            "initial_content": initial_content,
            "workflows": [
                {"name": "manager-based", "type": "single-agent"},
                {"name": "direct", "type": "single-agent"},
                {"name": "direct", "type": "multi-agent"},
            ],
            "rl_libraries": [{"name": "skrl", "algorithms": ["ppo", "amp", "ippo", "mappo"]}],
        }
    )
    source_dir = root_dir / project_name / "src"
    expected = sorted(
        {
            _task_id(project_name, "manager-based", "single-agent", external=True),
            _task_id(project_name, "direct", "single-agent", external=True),
            _task_id(project_name, "direct", "multi-agent", external=True),
        }
    )
    multi_task = _task_id(project_name, "direct", "multi-agent", external=True)
    program = textwrap.dedent(
        f"""
        import sys

        sys.path.insert(0, {str(source_dir)!r})
        import {project_name}.tasks  # noqa: F401  (registration runs through the task entry point)
        import gymnasium as gym
        import importlib
        import pytest
        from isaaclab_tasks.utils import load_cfg_from_registry

        want = {expected!r}
        missing = [task_id for task_id in want if task_id not in gym.registry]
        assert not missing, f"not registered on import: {{missing}}"
        for task_id in want:
            spec = gym.spec(task_id)
            assert callable(gym.envs.registration.load_env_creator(spec.entry_point))
            if {initial_content!r} == "stubbed":
                with pytest.raises(NotImplementedError, match="Configure simulation"):
                    load_cfg_from_registry(task_id, "env_cfg_entry_point")
        if {initial_content!r} == "stubbed":
            from {project_name}.tasks.balance import mdp
            from isaaclab.envs.mdp import time_out

            assert mdp.time_out is time_out
            with pytest.raises(NotImplementedError, match="Implement the reward term"):
                mdp.reward(None)
        assert load_cfg_from_registry({multi_task!r}, "skrl_cfg_entry_point")["agent"]["class"] == "MAPPO"
        registration_tests = importlib.import_module("test_registration")
        registration_tests.test_task_registrations()
        print("OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, cwd=root_dir / project_name / "tests"
    )
    assert result.returncode == 0, (
        f"external project did not register tasks on import:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
