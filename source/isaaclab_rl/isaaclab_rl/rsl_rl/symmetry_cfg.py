# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from collections.abc import Callable

from isaaclab.utils import configclass


@configclass
class RslRlSymmetryCfg:
    """Configuration for the symmetry-augmentation in the training.

    When :meth:`use_data_augmentation` is True, the :meth:`data_augmentation_func` is used to generate
    augmented observations and actions. These are then used to train the model.

    When :meth:`use_mirror_loss` is True, the :meth:`mirror_loss_coeff` is used to weight the
    symmetry-mirror loss. This loss is directly added to the agent's loss function.

    If both :meth:`use_data_augmentation` and :meth:`use_mirror_loss` are False, then no symmetry-based
    training is enabled. However, the :meth:`data_augmentation_func` is called to compute and log
    symmetry metrics. This is useful for performing ablations.

    Without a :attr:`data_augmentation_func`, :func:`~isaaclab_rl.rsl_rl.compile_symmetry` builds it from the
    reflections and the data patterns of the environment's terms, whose vocabulary it documents.

    For more information, please check the work from :cite:`mittal2024symmetry`.
    """

    use_data_augmentation: bool = False
    """Whether to use symmetry-based data augmentation. Defaults to False."""

    use_mirror_loss: bool = False
    """Whether to use the symmetry-augmentation loss. Defaults to False."""

    data_augmentation_func: Callable | str | None = None
    """The symmetry data augmentation function, or None to compile :attr:`reflections`. Defaults to None.

    The function signature should be as follows:

    Args:

        env (VecEnv): The environment object. This is used to access the environment's properties.
        obs (tensordict.TensorDict | None): The observation tensor dictionary. If None, the observation is not used.
        action (torch.Tensor | None): The action tensor. If None, the action is not used.

    Returns:
        A tuple containing the augmented observation dictionary and action tensors. The tensors can be None,
        if their respective inputs are None.
    """

    mirror_loss_coeff: float = 0.0
    """The weight for the symmetry-mirror loss. Defaults to 0.0."""

    reflections: dict[str, dict[str, str]] = {}
    """Rules naming the mirror images of joints, bodies, and observation groups, per reflection plane normal."""

    observations: dict[str, tuple[str | float, ...]] = {}
    """Data pattern of each observation term, by term name."""

    actions: dict[str, tuple[str | float, ...]] = {}
    """Data pattern of each action term, by term name."""

    def validate_config(self) -> None:
        """Reject a configuration without reflections or an augmentation function, which has nothing to mirror."""
        if self.data_augmentation_func is None and not self.reflections:
            raise ValueError("A symmetry configuration needs reflections or a data_augmentation_func to augment with.")
