<!--
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Changelog Fragment Examples

## Contents

- Patch fragment
- Minor fragment
- Skip fragment

## Patch Fragment

Use `source/isaaclab/changelog.d/<slug>.fixed.rst` for a bug fix:

```rst
* Fixed contact sensor reset behavior when environments are partially reset.
```

## Minor Fragment

Use `source/isaaclab/changelog.d/<slug>.added.rst` plus an empty `<slug>.minor` for a new public feature:

```rst
* Added :class:`~isaaclab.sensors.ExampleSensor` for configurable example sensing.
```

## Skip Fragment

Use an empty `source/isaaclab/changelog.d/<slug>.skip` when a `source/<package>/` change is test-only and has no user-facing release note.
