// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// The Isaac Sim viewer's renderer manifest with Isaac Lab's Controls tab, docked left of the viewport.
//
// Isaac Lab copies the viewer's app client, renames its own manifest to sim-viewer-manifest.js and puts this one in
// its place, so the app registers the panels through the framework's public panel API.

import base from './sim-viewer-manifest.js';
import { controlsPanel } from './isaaclab-controls.js';

const PAGES = [controlsPanel.id];

/**
 * The Newton viewer's docked workspace: the Controls tab left of a full-height viewport, and the Stage
 * (with Content as a tab behind it) above the Properties on the right. The viewport is about as square as Newton's, and Isaac Lab
 * declares its cameras at that shape (``_isaac_sim_viewport_size`` in ``sim_launcher.py``); keep the two in step.
 */
const NEWTON_LAYOUT = {
    type: 'split',
    direction: 'horizontal',
    children: [
        { type: 'tabs', panels: PAGES, active: 0, size: 0.225 },
        { panel: 'viewport:0', size: 0.625 },
        {
            type: 'split',
            direction: 'vertical',
            size: 0.15,
            children: [
                { type: 'tabs', panels: ['stage', 'content'], active: 0, size: 0.62 },
                { panel: 'property', size: 0.38 },
            ],
        },
    ],
};

/** Dock the Controls tab left of the first viewport. */
function withControls(node) {
    if (!node || typeof node !== 'object')
        return node;
    if (node.panel === 'viewport:0') {
        const split = {
            type: 'split',
            direction: 'horizontal',
            children: [
                { type: 'tabs', panels: PAGES, active: 0, size: 0.22 },
                { panel: 'viewport:0', size: 0.78 },
            ],
        };
        return node.size === undefined ? split : { ...split, size: node.size };
    }
    return node.children ? { ...node, children: node.children.map(withControls) } : node;
}

const workspaces = Object.fromEntries(Object.entries(base.workspaces).map(([name, workspace]) => [
    name,
    name === base.workspace ? { ...workspace, layout: NEWTON_LAYOUT }
        : workspace.layout ? { ...workspace, layout: withControls(workspace.layout) } : workspace,
]));

export default Object.freeze({
    ...base,
    // A namespace of its own, so a layout saved by the stock viewer (or an older Isaac Lab one) does not override
    // these tabs; bump the version when the default layout changes.
    id: `isaaclab-v7-${base.id}`,
    panels: Object.freeze([...base.panels, controlsPanel]),
    workspaces,
});
