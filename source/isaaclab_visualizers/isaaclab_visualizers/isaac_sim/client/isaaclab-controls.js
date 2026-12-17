// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Isaac Lab's Controls page in the Isaac Sim viewer: a client panel registered through the app manifest.
//
// A page knows no Isaac Lab settings. It reads the sections of typed controls that the host's Isaac Lab route
// describes for it (see isaac_sim_controls.py), draws them, and posts each edit back to the same route.

const ROUTE = '/isaaclab/controls';
const POLL_MS = 500;
const AFTER_EDIT_MS = 120;

function element(tag, props = {}, children = []) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
}

function withTip(node, control) {
    if (control.tip)
        node.title = control.tip;
    return node;
}

function row(control, input) {
    const children = control.label ? [element('label', { textContent: control.label }), input] : [input];
    return withTip(element('div', { className: control.label ? 'row' : 'row wide' }, children), control);
}

function number(value, control, onChange) {
    const input = element('input', { type: 'number', value: String(value), disabled: Boolean(control.disabled) });
    if (control.min !== undefined)
        input.min = String(control.min);
    if (control.max !== undefined)
        input.max = String(control.max);
    input.step = String(control.step ?? (control.type === 'int' ? 1 : 0.1));
    input.addEventListener('change', () => onChange(Number(input.value)));
    return input;
}

function format(value, control) {
    if (value === null || value === undefined)
        return '—';
    const digits = (control.step ?? 1) >= 1 ? 0 : 2;
    return `${Number(value).toFixed(digits)}${control.unit ? ` ${control.unit}` : ''}`;
}

// Recording with the HUD: the page captures its own window and posts the image, or the video in chunks, to the host,
// which writes them like the frames it records without the HUD (isaac_sim_recording.py). The desktop window grants the
// capture by itself (patched in isaac_sim_camera_controls.py); a browser asks which tab to share.
const hud = { stream: null, recorder: null, queue: Promise.resolve() };

function windowStream() {
    return navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 30 }, audio: false, preferCurrentTab: true });
}

function dataUrl(blob) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
    });
}

async function grabFrame(stream) {
    const video = element('video', { muted: true, srcObject: stream });
    await video.play();
    await new Promise((resolve) => setTimeout(resolve, 250)); // the first frames of a new capture can be blank
    const canvas = element('canvas', { width: video.videoWidth, height: video.videoHeight });
    canvas.getContext('2d').drawImage(video, 0, 0);
    video.pause();
    return canvas.toDataURL('image/png');
}

/** Run a button's client-side `action`; `post(id, value)` sends its result to the host. */
async function hudAction(action, post) {
    try {
        if (action === 'hud-screenshot') {
            const stream = await windowStream();
            try {
                await post('recording.hud_screenshot', await grabFrame(stream));
            }
            finally {
                stream.getTracks().forEach((track) => track.stop());
            }
        }
        else if (action === 'hud-video-start' && !hud.recorder) {
            const stream = await windowStream();
            const mimeType = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
                .find((type) => MediaRecorder.isTypeSupported(type));
            const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : {});
            Object.assign(hud, { stream, recorder });
            await post('recording.hud_start', true);
            // Chunks go one after another, so the host appends them in order.
            recorder.ondataavailable = (event) => {
                if (event.data.size)
                    hud.queue = hud.queue.then(async () => post('recording.hud_chunk', await dataUrl(event.data)));
            };
            recorder.onstop = () => {
                hud.queue = hud.queue.then(() => post('recording.hud_stop', true));
                stream.getTracks().forEach((track) => track.stop());
                Object.assign(hud, { stream: null, recorder: null });
            };
            // Ending the share from the browser's own bar stops the recording too.
            stream.getVideoTracks()[0].addEventListener('ended', () => recorder.state === 'recording' && recorder.stop());
            recorder.start(1000);
        }
        else if (action === 'hud-video-stop') {
            if (hud.recorder)
                hud.recorder.stop();
            else
                await post('recording.hud_stop', true); // the page was reloaded while recording
        }
    }
    catch (error) {
        await post('recording.hud_error', String(error?.message ?? error));
    }
}

/** Draw one control; `post(id, value)` sends an edit. */
function draw(control, post) {
    const disabled = Boolean(control.disabled);
    switch (control.type) {
        case 'button': {
            const button = element('button', { textContent: control.label, disabled });
            button.addEventListener('click', () => (control.action
                ? hudAction(control.action, post) : post(control.id, control.value ?? true)));
            return withTip(button, control);
        }
        case 'bool': {
            const input = element('input', { type: 'checkbox', checked: Boolean(control.value), disabled });
            input.addEventListener('change', () => post(control.id, input.checked));
            const line = withTip(element('label', { className: disabled ? 'check disabled' : 'check' },
                [input, element('span', { textContent: control.label })]), control);
            return line;
        }
        case 'string': {
            const input = element('input', { type: 'text', value: control.value ?? '', disabled, spellcheck: false });
            input.addEventListener('change', () => post(control.id, input.value));
            return row(control, input);
        }
        case 'int':
            return row(control, number(control.value, control, (value) => post(control.id, value)));
        case 'slider': {
            const input = element('input', {
                type: 'range', min: String(control.min), max: String(control.max), step: String(control.step ?? 1),
                value: String(control.value ?? control.min), disabled,
            });
            const shown = element('span', { className: 'value', textContent: format(control.value, control) });
            input.addEventListener('input', () => { shown.textContent = format(input.value, control); });
            input.addEventListener('change', () => post(control.id, Number(input.value)));
            return row(control, element('div', { className: 'slider' }, [input, shown]));
        }
        case 'vector': {
            const values = [...control.value];
            const inputs = values.map((value, lane) => number(value, control, (next) => {
                values[lane] = next;
                post(control.id, values);
            }));
            return row(control, element('div', { className: `lanes lanes-${values.length}` }, inputs));
        }
        case 'select': {
            const select = element('select', { disabled }, control.options.map((option) => element('option', {
                value: option, textContent: option, selected: option === control.value,
            })));
            select.addEventListener('change', () => post(control.id, select.value));
            return row(control, select);
        }
        case 'values':
            // Read-only bars in a scroll box, like the value sliders of Newton's Selection API panel.
            return element('div', {}, [element('div', { className: 'text', textContent: control.label }),
                element('div', { className: 'values' }, control.rows.map((item) => {
                    const name = element('span', { className: 'name', textContent: item.label, title: item.label });
                    if (Array.isArray(item.value))
                        return element('div', { className: 'value-row' }, [name, element('span', {
                            className: 'vector', textContent: item.value.map((v) => v.toFixed(3)).join(', ') })]);
                    const bar = element('input', { type: 'range', min: String(control.min), max: String(control.max),
                        step: 'any', value: String(item.value), disabled: true });
                    return element('div', { className: 'value-row' },
                        [name, bar, element('span', { className: 'value', textContent: item.value.toFixed(3) })]);
                }))]);
        case 'separator':
            return element('hr', { className: 'separator' });
        case 'heading':
            return withTip(element('div', { className: disabled ? 'heading disabled' : 'heading',
                textContent: control.label }), control);
        case 'help':
            return element('div', {}, [element('div', { className: 'help-title', textContent: control.label }),
                ...control.value.map((line) => element('div', { className: 'text', textContent: line }))]);
        case 'text':
        case 'info':
        case 'note':
        case 'warning':
        case 'error':
            return withTip(element('div', { className: control.type, textContent: control.label }), control);
        default:
            return element('div', { className: 'note', textContent: control.label });
    }
}

/** Group a section's controls into lines: a button or checkbox marked `inline` shares the line of the button before
 * it. */
function lines(controls, post) {
    const out = [];
    for (const control of controls) {
        const node = draw(control, post);
        if (control.inline && out.length && out[out.length - 1].tagName === 'BUTTON')
            out.push(element('div', { className: 'buttons' }, [out.pop(), node]));
        else if (control.inline && out.length && out[out.length - 1].className === 'buttons')
            out[out.length - 1].append(node);
        else
            out.push(node);
    }
    return out;
}

/** A panel that shows one page of the host's Isaac Lab route. */
export function hostPage(id, title) {
    return Object.freeze({
        id,
        title,
        singleton: true,
        mount(root, { api, signal, isVisible }) {
            // A stylesheet file, because the client's content security policy blocks inline styles.
            root.append(element('link', { rel: 'stylesheet', href: new URL('./isaaclab-controls.css', import.meta.url).href }));
            const body = element('div', { className: 'isaaclab-controls' });
            root.append(body);
            const opened = new Map();
            let shown = '';
            let timer = null;

            const route = () => `${ROUTE}?page=${id}&session=${encodeURIComponent(api.session() || '')}`;
            function render(description) {
                const text = JSON.stringify(description);
                // Do not redraw under the user's typing or dragging, or when nothing changed.
                if (text === shown || body.contains(document.activeElement))
                    return;
                shown = text;
                // A control marked `publish` hands its value to the rest of the client, e.g. the camera's fly speed.
                for (const section of description.sections)
                    for (const control of section.controls)
                        if (control.publish)
                            globalThis[control.publish] = control.value;
                const post = (control, value) => edit(control, value);
                body.replaceChildren(...description.sections.map((section) => {
                    if (!section.title)
                        return element('div', {}, lines(section.controls, post));
                    const details = element('details', { open: opened.get(section.title) ?? section.open });
                    details.addEventListener('toggle', () => opened.set(section.title, details.open));
                    details.append(element('summary', { textContent: section.title, title: section.tip ?? '' }), ...lines(section.controls, post));
                    return details;
                }));
            }
            async function refresh() {
                try {
                    render(await api.request(route(), { signal }));
                }
                catch {
                    // the host is not connected yet, or restarting; the next poll retries
                }
            }
            function schedule(delay) {
                clearTimeout(timer);
                if (!signal.aborted)
                    timer = setTimeout(poll, delay);
            }
            async function poll() {
                if (isVisible())
                    await refresh();
                schedule(POLL_MS);
            }
            async function edit(control, value) {
                try {
                    await api.request(route(), { method: 'POST', body: JSON.stringify({ id: control, value }), signal });
                }
                catch {
                    // a dropped edit shows as the old value on the next refresh
                }
                document.activeElement?.blur?.();
                schedule(AFTER_EDIT_MS);
            }
            signal.addEventListener('abort', () => clearTimeout(timer));
            if (id === 'isaaclab-controls') {
                // The Camera section shows the settings of the camera whose viewport tab is in front.
                const report = (camera) => edit('camera.active', camera);
                const onFocus = (event) => report(event.detail.id);
                document.addEventListener('isaaclab:camera-focus', onFocus, { signal });
                if (document.isaaclabCamera !== undefined)
                    report(document.isaaclabCamera);
            }
            poll();
            return () => clearTimeout(timer);
        },
    });
}

export const controlsPanel = hostPage('isaaclab-controls', 'Controls');
