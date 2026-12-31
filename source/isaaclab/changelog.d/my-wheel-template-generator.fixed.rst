* Fixed ``isaaclab --new`` failing from an installed Isaac Lab wheel, which left out the project template's hidden
  files. Projects generated from a wheel now also get Isaac Lab's uv platforms, package indexes, dependency
  overrides and sources, as projects generated from a source checkout do. Without them ``uv sync`` could not
  resolve the project, and Windows would have received the CPU-only PyTorch build.
* Fixed generated projects failing their own ``pre-commit run --all-files``, because ``pyproject.toml`` ended
  with a blank line.
