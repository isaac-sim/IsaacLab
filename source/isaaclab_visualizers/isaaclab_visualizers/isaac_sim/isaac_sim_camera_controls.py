# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab's changes to the Isaac Sim 7 viewer client (experimental): camera controls and a rendering button.

The Isaac Sim client binds its camera as Kit does: Alt+left-drag orbits, middle-drag pans and right-drag looks, while a
plain left-drag selects. Isaac Lab's Newton viewer looks with the left button and orbits with the middle one. The
client has no setting for its bindings, so this builds a copy of the installed client (its Electron shell and shared
renderer) with the bindings in ``panes/viewport-camera.js`` changed. The host serves the copy's renderer to browsers,
and the desktop window starts from the copy, because Electron loads the renderer from its own files rather than from
the host:

* Left-drag looks; a left click without dragging still selects, and Shift, Ctrl or Cmd with the left button still
  select by region. Alt+left-drag still orbits.
* Middle-drag orbits, Shift+middle-drag pans and Ctrl+middle-drag dollies. The wheel dollies as before.
* Right-drag looks as before (Newton drags bodies with it, which this viewer does not support).
* WASD flies while either look drag is held. Always-on WASD would collide with the client's W/E/R transform tools.

Open point for the Isaac Sim team: configurable camera bindings in the client would replace this copy.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

_CAMERA_MODULE = Path("panes") / "viewport-camera.js"

_PATCHES = (
    # Newton-style buttons: left looks, middle orbits, Shift+middle pans, Ctrl+middle dollies.
    (
        """export function gestureFor(event) {
    if (event.button === 1)
        return 'pan';
    if (event.button === 0 && event.altKey)
        return 'orbit';
    if (event.button === 2)
        return event.altKey ? 'dolly' : 'look';
    return null;
}""",
        """export function gestureFor(event) {
    if (event.button === 1)
        return event.shiftKey ? 'pan' : event.ctrlKey ? 'dolly' : 'orbit';
    if (event.button === 0 && event.altKey)
        return 'orbit';
    if (event.button === 0 && !event.shiftKey && !event.ctrlKey && !event.metaKey)
        return 'look';
    if (event.button === 2)
        return event.altKey ? 'dolly' : 'look';
    return null;
}""",
    ),
    # A left click that did not drag still selects.
    (
        """    if (button !== 0 || gesture !== null)
        return 'navigate';""",
        """    if (button !== 0 || (gesture !== null && gesture !== 'look'))
        return 'navigate';""",
    ),
    (
        """        const mode = gesture ? null : marqueeMode(event, pickingEnabled);""",
        """        const leftLook = gesture === 'look' && event.button === 0;
        const mode = gesture && !leftLook ? null : marqueeMode(event, pickingEnabled);""",
    ),
    # Left-drag looks instead of drawing a selection rectangle.
    (
        """        if (mode && regionEnabled) {""",
        """        if (mode && regionEnabled && !leftLook) {""",
    ),
    # Flight ends with whichever look drag opened it.
    (
        """        if (finished.button === 2) {""",
        """        if (finished.gesture === 'look') {""",
    ),
)


_TOOLBAR_MODULE = Path("panes") / "toolbar.js"

RENDER_PAUSE_VERB = "renderpause"
"""Name of the viewer's rendering button, which the host advertises as a verb so that the client enables it."""

RENDER_PAUSE_ROUTE = "/isaaclab/renderpause"
"""Host route the rendering button posts to; it toggles whether the viewports are rendered."""

CONTACTS_VERB = "contacts"
"""Name of the viewer's contacts button, which shows or hides the contact arrows."""

CONTACTS_ROUTE = "/isaaclab/contacts"
"""Host route the contacts button posts to."""

_BUTTON_ROUTES = json.dumps({RENDER_PAUSE_VERB: RENDER_PAUSE_ROUTE, CONTACTS_VERB: CONTACTS_ROUTE})

_CLICK_HANDLER = """button.addEventListener('click', () => {
                const route = ROUTES[name];
                if (!route)
                    return run(name);
                // Isaac Lab's buttons are switches: show whether each is on
                const on = button.getAttribute('aria-pressed') !== 'true';
                button.setAttribute('aria-pressed', String(on));
                button.style.color = on ? '#a5d36a' : '';
                button.style.background = on ? '#39462e' : '';
                api.request(`${route}?session=${encodeURIComponent(api.session() || '')}`,
                    { method: 'POST', body: '{}' }).catch(() => {});
            });""".replace("ROUTES", _BUTTON_ROUTES)

_TOOLBAR_PATCHES = (
    (
        "import { run } from './../commands.js';",
        "import { run } from './../commands.js';\nimport * as api from './../api.js';",
    ),
    # The host runs only the simulation's own actions as verbs, so these buttons post to routes of Isaac Lab's.
    ("button.addEventListener('click', () => run(name));", _CLICK_HANDLER),
    # The first three buttons are the Newton viewer's Pause Simulation, Pause Rendering and Reset Episode: pausing
    # rendering sits right under the play/pause button, and Stop resets the environments. Contacts follow.
    (
        "        playpause.title = playing ? 'Pause (Space)' : 'Play (Space)';",
        "        playpause.title = playing ? 'Pause Simulation (Space)' : 'Resume Simulation (Space)';",
    ),
    (
        "    playpause: Object.freeze({ title: 'Play (Space)' }),\n",
        "    playpause: Object.freeze({ title: 'Play (Space)' }),\n"
        f"    {RENDER_PAUSE_VERB}: Object.freeze({{ title: 'Pause Rendering',"
        f" icon: '{RENDER_PAUSE_VERB}' }}),\n",
    ),
    (
        """    stop: Object.freeze({ title: 'Stop (Ctrl+.)', icon: 'stop' }),
});""",
        f"""    stop: Object.freeze({{ title: 'Reset Episode (Ctrl+.)', icon: 'stop' }}),
    {CONTACTS_VERB}: Object.freeze({{ title: 'Show or hide contacts', icon: '{CONTACTS_VERB}' }}),
}});""",
    ),
)

_ICONS_MODULE = Path("icons.js")

_ICON_PATCHES = (
    (
        "    // navigation\n",
        f"""    // Isaac Lab: a screen with a pause mark, and an arrow landing on a point
    {RENDER_PAUSE_VERB}: [
        ['rect', {{ x: 1.8, y: 2.8, width: 12.4, height: 8.4, rx: 1.2 }}],
        ['path', {{ d: 'M5.5 13.6h5' }}],
        ['path', {{ d: 'M6.6 5v4M9.4 5v4' }}],
    ],
    {CONTACTS_VERB}: [
        ['path', {{ d: 'M8 2.5v7M5 6.8 8 9.8l3-3' }}],
        ['path', {{ d: 'M3 13.5h10' }}],
    ],
    // navigation
""",
    ),
)


CAMERA_SOURCE_PREFIX = "isaaclab:sensor_"
"""Prefix of the viewport source identifiers of the scene sensor and tracking cameras."""

_VIEWPORT_MODULE = Path("panes") / "viewport.js"
_VIEWPORTS_MODULE = Path("panes") / "viewports.js"
_DOCK_MODULE = Path("dock.js")
_CAMERAS_MODULE = Path("panes") / "viewport-cameras.js"

# Every camera prim of the host's stage, the viewer's own and the scene's sensors, is drawn by Isaac Lab's renderer and
# the host has no render outputs for them, so choosing one as a scene camera only blacks the viewport. The dropdown
# offers Isaac Lab's camera sources instead.
_CAMERAS_PATCHES = (
    (
        "    return available.filter((path) => !path.startsWith(RUNTIME_PREFIX));",
        "    return [];",
    ),
    # Top, Front, Left and Right frame the whole stage, which for Isaac Lab's spread-out environments is far away and
    # off center; the Newton viewer has no such views either. Perspective stays.
    (
        "export const STANDARD_VIEWS = ['perspective', 'top', 'front', 'left', 'right'];",
        "export const STANDARD_VIEWS = ['perspective'];",
    ),
)

# The camera dropdown of a viewport pane lists the Perspective Camera, then Isaac Lab's camera sources (tracking and
# sensor cameras) under it, with no group heading. A pane's stream is bound to its source, so choosing one opens that
# source's pane as a tab of this viewport's own pane group (and brings it to the front), or brings its tab to the front
# if it is open, rather than rebinding this pane.
_VIEWPORT_PATCHES = (
    (
        "                option.textContent = name.charAt(0).toUpperCase() + name.slice(1);",
        "                option.textContent = name === 'perspective' ? 'Perspective Camera'\n"
        "                    : name.charAt(0).toUpperCase() + name.slice(1);",
    ),
    (
        "        const signature = `${scene.join('|')}`;",
        f"""        const sources = (((state.get('capabilities') || {{}}).viewport_sources) || [])
            .filter((source) => source.id.startsWith('{CAMERA_SOURCE_PREFIX}'));
        const signature = `${{scene.join('|')}}#${{sources.map((source) => source.id + source.label).join('|')}}`;""",
    ),
    (
        """                cameraSelect.append(group);
            }
""",
        """                cameraSelect.append(group);
            }
            for (const source of sources) {
                const option = document.createElement('option');
                option.value = `source:${source.id}`;
                option.textContent = source.label;
                cameraSelect.append(option);
            }
""",
    ),
    (
        """    cameraSelect.addEventListener('change', () => {
        if (cameraSelect.disabled)
            return;
""",
        """    cameraSelect.addEventListener('change', () => {
        if (cameraSelect.disabled)
            return;
        if (cameraSelect.value.startsWith('source:')) {
            const id = cameraSelect.value.slice('source:'.length);
            const current = state.get('sim')?.views.find((view) => view?.index === index);
            cameraSelect.value = cameraSwitch.value() ?? selectedOption(current && current.cameras);
            const detail = { id, beside: index };
            cameraSelect.dispatchEvent(new CustomEvent('isaaclab:open-source', { detail, bubbles: true }));
            return;
        }
""",
    ),
)

_DOCK_PATCHES = (
    # The first viewport is the viewer's free camera, named like the Camera Source option that brings it to the front.
    (
        "    return `Viewport ${slot + 1}`;",
        "    return slot === 0 ? 'Perspective Camera' : `Viewport ${slot + 1}`;",
    ),
    (
        "/** Remove a closed viewport from the layout. */",
        """/** Isaac Lab: dock a viewport as a tab of another's pane group, in front unless ``front`` is false,
 * or bring its tab to the front. */
export function openPaneAsTab(slot, besideSlot, front = true) {
    if (!instance)
        return;
    registerViewport(slot);
    const pane = viewportPane(slot);
    instance.apply((tree) => {
        if (!tree)
            return model.leaf(pane);
        if (model.findPath(tree, pane))
            return model.setActive(tree, pane);
        const beside = viewportPane(besideSlot);
        if (model.findPath(tree, beside)) {
            const docked = model.dock(tree, pane, beside, 'centre');
            return front ? docked : model.setActive(docked, beside);
        }
        const { target, edge, share } = placementFor(tree);
        return model.dock(tree, pane, target, edge, share);
    });
}
/** Remove a closed viewport from the layout. */""",
    ),
)

_VIEWPORTS_PATCHES = (
    ("    function addPane(index, source) {\n", "    function addPane(index, source, beside, front = true) {\n"),
    # Isaac Lab: announce the viewport in front (its slot), so the Controls tab shows that camera's settings.
    (
        """    function updateFocusRing() {
        const active = focused();
        for (const viewport of open)
            viewport.setFocused(viewport === active);
    }
""",
        """    function updateFocusRing() {
        const active = focused();
        for (const viewport of open)
            viewport.setFocused(viewport === active);
        document.dispatchEvent(new CustomEvent('isaaclab:focus-slot', { detail: active ? active.index : null }));
    }
""",
    ),
    (
        """        viewport.setVisible(visible);
    }
    function slotCount() {""",
        """        viewport.setVisible(visible);
        updateFocusRing();
    }
    function slotCount() {""",
    ),
    (
        "        dock.openPane(index);\n        relayout();\n        state.set('focusedView', index);\n",
        "        if (beside === undefined)\n            dock.openPane(index);\n        else\n"
        "            dock.openPaneAsTab(index, beside, front);\n        relayout();\n"
        "        if (front)\n            state.set('focusedView', index);\n",
    ),
    (
        "    const sourcePicker = mountSourcePicker(root, { onOpen: openSource });\n",
        """    const sourcePicker = mountSourcePicker(root, { onOpen: openSource });
    // Isaac Lab: a viewport's camera dropdown asks for a source's pane, as a tab of that viewport's own pane group,
    // and it comes to the front. A source whose tab is still open is brought to the front instead, and no source
    // means the Perspective Camera's own tab.
    const openedSources = new Map();
    root.addEventListener('isaaclab:open-source', (event) => {
        const { id, beside } = event.detail;
        if (!id) {
            if (open.some((viewport) => viewport.index === beside)) {
                dock.openPaneAsTab(beside, beside);
                state.set('focusedView', beside);
            }
            return;
        }
        const existing = openedSources.get(id);
        if (existing && open.includes(existing)) {
            dock.openPaneAsTab(existing.index, beside);
            state.set('focusedView', existing.index);
            return;
        }
        const source = capabilities?.viewport_sources?.find((entry) => entry.id === id);
        if (source)
            openedSources.set(id, addPane(nextManagedIndex++, source, beside));
    });
    // Isaac Lab: name the camera in front (a source id, or null for the Perspective Camera) for the Controls tab, which
    // reads document.isaaclabCamera when it mounts and listens for isaaclab:camera-focus after.
    document.addEventListener('isaaclab:focus-slot', (event) => {
        const id = [...openedSources].find(([, viewport]) => viewport.index === event.detail)?.[0] ?? null;
        if (document.isaaclabCamera === id)
            return;
        document.isaaclabCamera = id;
        document.dispatchEvent(new CustomEvent('isaaclab:camera-focus', { detail: { id } }));
    });
    // Isaac Lab: every camera gets a tab at start, behind the Perspective Camera's: the tracking cameras, then the
    // scene's sensor cameras. A pane behind a tab streams nothing, and a tab the user closes stays closed.
    const autoOpened = new Set();
    state.subscribe('capabilities', (next) => queueMicrotask(() => {
        if (!open.some((viewport) => viewport.index === 0))
            return;
        for (const source of next?.viewport_sources ?? []) {
            if (!source.id.startsWith('"""
        + CAMERA_SOURCE_PREFIX
        + """') || autoOpened.has(source.id))
                continue;
            autoOpened.add(source.id);
            if (!openedSources.has(source.id))
                openedSources.set(source.id, addPane(nextManagedIndex++, source, 0, false));
        }
    }));
""",
    ),
)


# The desktop window takes its icon from ISAACLAB_WINDOW_ICON; the viewer app sets none of its own.
_WINDOW_MODULE = Path("electron") / "main-process-contract.cjs"
_WINDOW_PATCHES = (
    (
        """        title,
        backgroundColor""",
        """        title,
        ...(env.ISAACLAB_WINDOW_ICON ? { icon: env.ISAACLAB_WINDOW_ICON } : {}),
        backgroundColor""",
    ),
)


# The fly speed (WASD) follows the Controls tab's Camera Speed, which publishes it as globalThis.isaaclabFlySpeed.
_SPEED_PATCHES = (
    (
        "{ sprint = false, crawl = false } = {}, speed = FLY_SPEED_UNITS_PER_SECOND) {",
        "{ sprint = false, crawl = false } = {}, speed = globalThis.isaaclabFlySpeed ?? FLY_SPEED_UNITS_PER_SECOND) {",
    ),
)


# Recording with the HUD captures the window from its page (getDisplayMedia); the desktop window grants that capture of
# its own contents without a picker.
_MAIN_MODULE = Path("electron") / "main.cjs"
_MAIN_PATCHES = (
    (
        "    mainWindow = new electron_1.BrowserWindow((0, main_process_contract_cjs_1.browserWindowOptions)"
        "(__dirname, manifest.title));\n",
        "    mainWindow = new electron_1.BrowserWindow((0, main_process_contract_cjs_1.browserWindowOptions)"
        "(__dirname, manifest.title));\n"
        "    const captured = mainWindow;\n"
        "    captured.webContents.session.setDisplayMediaRequestHandler(\n"
        "        (_request, callback) => callback({ video: captured.webContents.mainFrame }));\n",
    ),
)


def _patched(
    client: Path, module: Path, patches: tuple[tuple[str, str], ...], what: str, root: str = "renderer"
) -> str | None:
    """Return a client module's text with ``patches`` applied, or ``None`` if the client does not match them."""
    path = client / root / module
    text = path.read_text() if path.is_file() else ""
    for old, new in patches:
        if text.count(old) != 1:
            logger.warning(
                f"[IsaacSimVisualizer] This Isaac Sim client's {what} differ from the expected ones; keeping its own."
            )
            return None
        text = text.replace(old, new)
    return text


_APP_MODULES = Path(__file__).parent / "client"
"""Isaac Lab's modules for the viewer app's renderer: the Controls panel and a manifest that registers it."""


def app_client_with_controls(app_client: Path, directory: Path) -> Path:
    """Copy the viewer's app client into ``directory`` with Isaac Lab's Controls tab.

    The app's renderer manifest is the public place to register panels, so the copy keeps the app's manifest as
    ``sim-viewer-manifest.js`` and replaces it with Isaac Lab's, which adds the panel and docks it beside the Stage.

    Args:
        app_client: The viewer app's built client, holding ``main.cjs`` and ``renderer/manifest.js``.
        directory: Empty directory to write the copy into.

    Returns:
        The copied app client directory.
    """
    target = directory / "app"
    shutil.copytree(app_client, target)
    renderer = target / "renderer"
    (renderer / "manifest.js").rename(renderer / "sim-viewer-manifest.js")
    for module in ("manifest.js", "isaaclab-controls.js", "isaaclab-controls.css"):
        shutil.copyfile(_APP_MODULES / module, renderer / module)
    return target


def patched_client(client: Path, directory: Path) -> Path | None:
    """Copy the installed client into ``directory`` with Isaac Lab's changes.

    The changes are the Newton-viewer camera bindings, toolbar buttons that pause
    rendering and show contacts, Isaac Lab's cameras in each viewport's camera dropdown, a window icon, and window
    capture. A change that does not match this client version is skipped.

    Args:
        client: The installed client directory, holding ``electron/`` and ``renderer/``.
        directory: Empty directory to write the copy into.

    Returns:
        The patched client directory, or ``None`` if no change applied.
    """
    changes = {}
    if (text := _patched(client, _CAMERA_MODULE, _PATCHES, "camera bindings")) is not None:
        changes[_CAMERA_MODULE] = text
    camera = changes.get(_CAMERA_MODULE) or (client / "renderer" / _CAMERA_MODULE).read_text()
    old, new = _SPEED_PATCHES[0]
    if camera.count(old) == 1:
        changes[_CAMERA_MODULE] = camera.replace(old, new)
    else:
        logger.warning(
            "[IsaacSimVisualizer] This Isaac Sim client's fly speed differs from the expected one; keeping its own."
        )
    toolbar = _patched(client, _TOOLBAR_MODULE, _TOOLBAR_PATCHES, "transport buttons")
    icons = _patched(client, _ICONS_MODULE, _ICON_PATCHES, "icons")
    if toolbar is not None and icons is not None:  # the buttons need their icons, so both apply or neither does
        changes[_TOOLBAR_MODULE], changes[_ICONS_MODULE] = toolbar, icons
    viewport = _patched(client, _VIEWPORT_MODULE, _VIEWPORT_PATCHES, "camera dropdown")
    viewports = _patched(client, _VIEWPORTS_MODULE, _VIEWPORTS_PATCHES, "viewport panes")
    dock = _patched(client, _DOCK_MODULE, _DOCK_PATCHES, "dock")
    if (cameras := _patched(client, _CAMERAS_MODULE, _CAMERAS_PATCHES, "scene camera list")) is not None:
        changes[_CAMERAS_MODULE] = cameras
    if None not in (viewport, viewports, dock):  # the dropdown needs the panes and the dock, so all or none
        changes[_VIEWPORT_MODULE], changes[_VIEWPORTS_MODULE], changes[_DOCK_MODULE] = viewport, viewports, dock
    changes = {Path("renderer") / module: text for module, text in changes.items()}
    if (window := _patched(client, _WINDOW_MODULE, _WINDOW_PATCHES, "window options", root=".")) is not None:
        changes[_WINDOW_MODULE] = window
    if (main := _patched(client, _MAIN_MODULE, _MAIN_PATCHES, "window capture", root=".")) is not None:
        changes[_MAIN_MODULE] = main
    if not changes:
        return None
    target = directory / "client"
    shutil.copytree(client, target)
    for module, text in changes.items():
        (target / module).write_text(text)
    return target
