# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Rerun visualizer."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from isaaclab.utils import configclass
from isaaclab.visualizers.visualizer_cfg import VisualizerBackendCfg, VisualizerCfg

if TYPE_CHECKING:
    from .rerun_visualizer import RerunVisualizer


@configclass
class RerunBackendCfg(VisualizerBackendCfg):
    """Configuration for Rerun visualizer (web-based visualization).

    .. deprecated:: 3.1.0
        The Rerun visualizer will be removed in Isaac Lab 3.2. Use
        :class:`~isaaclab_visualizers.viser.ViserBackendCfg` instead.
    """

    class_type: type[RerunVisualizer] | str = "{DIR}.rerun_visualizer:RerunVisualizer"
    """Visualizer implementation class."""

    visualizer_type: str = "rerun"
    """Type identifier for Rerun visualizer."""

    cloning_contexts: ClassVar[tuple[type | str, ...]] = ("isaaclab_newton.cloner:NewtonReplicateContext",)

    app_id: str = "isaaclab-simulation"
    """Application identifier shown in viewer title."""

    web_port: int = 9090
    """Port of the local rerun web viewer whose URL is logged during initialization."""

    grpc_port: int = 9876
    """Port of the rerun gRPC server (used when serving web viewer externally)."""

    bind_address: str | None = "0.0.0.0"
    """Host used for endpoint formatting and reuse checks.

    Notes:
    - If an existing rerun server is reachable on ``grpc_port``, it is reused.
    - New server startup is managed by ``newton.viewer.ViewerRerun`` via the rerun Python SDK.
    - Local browser links normalize common loopback/wildcard hosts to ``127.0.0.1``.
    """

    open_browser: bool = False
    """Whether to attempt opening the rerun web viewer URL in a browser.

    The viewer URL is always logged during initialization. Set this to ``True`` to auto-launch it.
    """

    keep_historical_data: bool = False
    """Keep transform history for time scrubbing (False = constant memory for training)."""

    keep_scalar_history: bool = False
    """Accumulate scalars as a time-series in the Rerun timeline (True = live plot history, False = constant memory).

    When :attr:`~isaaclab.visualizers.VisualizerCfg.enable_live_plots` is ``True`` (the default),
    this is automatically forced to ``True`` so that scalar values accumulate as a time series in
    the Rerun viewer.  To keep constant memory, also set :attr:`~isaaclab.visualizers.VisualizerCfg.enable_live_plots`
    to ``False``, which disables live plot curves.
    """

    show_particles: bool = True
    """Whether to show model particles.

    Disable this option to reduce streaming overhead for large particle clouds.
    """

    record_to_rrd: str | None = None
    """Path to save .rrd recording file. None = no recording."""


@configclass
class RerunVisualizerCfg(RerunBackendCfg, VisualizerCfg):
    """Deprecated combined configuration; use ``VisualizerCfg(backend=RerunBackendCfg())``.

    Deprecated with the Rerun visualizer in 3.1 and removed with it in 3.2.

    Simulation launch translates this declaration before constructing visualizers.
    """

    backend: RerunBackendCfg = RerunBackendCfg()
