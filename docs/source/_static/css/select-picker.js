/*
 * Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

// Searchable, theme-aware dropdown for the docs, layered over a native ``<select>``.
//
// Opt in with ``<select data-select-picker>``; selects added later are picked up as they are inserted.
// The native select stays in the page, hidden, as the source of truth: page scripts keep reading and
// writing ``value``, ``selectedIndex``, ``options`` and ``disabled``, and the picker follows. Choosing an
// entry sets the select's value and dispatches ``input`` and ``change`` on it, so existing listeners run.
//
// Markup the picker reads:
//   * ``<optgroup label>`` becomes a group heading.
//   * ``option.dataset.description`` is a second line; ``option.dataset.image`` a thumbnail.
//   * A disabled option is listed but cannot be chosen; its ``title`` is shown as the reason.
//   * ``data-select-picker-search="on|off"`` forces the search box; it otherwise appears from 8 options.
//
// This file ties the dropdown into the page: it finds the selects, keeps them in step, and mounts, places and
// dismisses the open list. The list itself (rendering, search, keyboard) comes from an engine, a function
// registered with ``IsaacLabSelectPicker.use(engine)``. ``engine(host)`` gets a ``host`` with:
//   * ``select``, ``name`` and ``searchable``: the native select, its accessible name, and whether to search.
//   * ``optionHTML(entry)``: the inside of one list entry, the same whichever engine draws the list.
//   * ``matcher(query)``: the search, the same whichever engine draws the list (see ``matcher`` below).
//   * ``choose(value)``: the user chose ``value``.
//   * ``opened()``, ``closed()``, ``changed()``: the list opened, closed, or changed its content while open.
//   * ``mount()``: put the list where it will open; call it before focusing anything in the list.
// and returns a view with the elements ``root`` (in the page, before the select), ``control`` (the box that
// opens the list), ``panel`` (the floating list) and ``list`` (its scrolling part), and the methods ``sync()``
// (re-read the select), ``focus()`` and ``close()``.

(() => {
    "use strict";

    const SEARCH_THRESHOLD = 8;
    // Search terms shorter than this must appear as typed; longer ones may be one letter off.
    const TYPO_MIN_LENGTH = 4;
    const VIEWPORT_MARGIN = 8;
    const GAP = 4;
    // How long the result count waits before it is read out: past the update that shows the list, and past a burst of
    // typing.
    const ANNOUNCE_DELAY = 200;
    const sheetQuery = window.matchMedia("(max-width: 640px)");
    // As a popover the panel sits in the top layer, above any stacking context or modal dialog of the page.
    const canPopover = "popover" in HTMLElement.prototype;
    const valueDescriptor = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value");
    const indexDescriptor = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "selectedIndex");
    const pickers = new WeakMap();
    const openPickers = new Set();
    let engine = null;
    let started = false;

    // Adds a class only when missing: rewriting the attribute of the observed select would retrigger a sync.
    const addClass = (node, name) => {
        if (!node.classList.contains(name)) {
            node.classList.add(name);
        }
    };

    const escapeHTML = (text) => String(text).replace(/[&<>"']/g, (character) => `&#${character.charCodeAt(0)};`);

    // The inside of one list entry: a thumbnail, the label, a second line, and a check mark when selected.
    const optionHTML = ({text, description = "", image = "", reason = ""}) => {
        const detail = reason || description;
        return (image ? `<img class="select-picker-thumb" src="${escapeHTML(image)}" alt="" loading="lazy" decoding="async">` : "")
            + '<span class="select-picker-text">'
            + `<span class="select-picker-label">${escapeHTML(text || " ")}</span>`
            + (detail ? `<span class="select-picker-detail">${escapeHTML(detail)}</span>` : "")
            + '</span><span class="select-picker-check" aria-hidden="true"></span>';
    };

    // Whether ``a`` and ``b`` differ by at most one letter added, dropped or replaced, or two neighbors swapped.
    const withinOneEdit = (a, b) => {
        if (Math.abs(a.length - b.length) > 1) {
            return false;
        }
        let at = 0;
        while (at < a.length && a[at] === b[at]) {
            at += 1;
        }
        if (at === a.length && at === b.length) {
            return true;
        }
        return a.slice(at + 1) === b.slice(at + 1)
            || a.slice(at) === b.slice(at + 1)
            || a.slice(at + 1) === b.slice(at)
            || (a[at] === b[at + 1] && a[at + 1] === b[at] && a.slice(at + 2) === b.slice(at + 2));
    };

    // Where ``term`` matches a word of ``text``, or the start of one, with one letter off.
    const findTypo = (term, text) => {
        for (const word of text.matchAll(/[a-z0-9]+/g)) {
            for (let length = term.length - 1; length <= Math.min(term.length + 1, word[0].length); length += 1) {
                if (withinOneEdit(term, word[0].slice(0, length))) {
                    return [word.index, word.index + length];
                }
            }
        }
        return null;
    };

    // The search: ``matcher(query)`` returns a function that takes an entry's ``text``, ``value`` and
    // ``description`` and returns ``null`` when a search term is missing from it, or else a ``score`` (higher is a
    // better match) and the ``ranges`` of ``text`` and ``description`` to highlight. Every term must match; terms are
    // split at spaces, hyphens and underscores, so a task name typed in full is matched word by word. A term matches
    // as typed, best at the start of a word and in the text rather than the description or value; failing that, a
    // term of four letters or more matches a word or the start of one that is one letter off. An entry named exactly
    // what was typed comes first.
    const words = (text) => text.toLowerCase().split(/[\s_-]+/).filter(Boolean);
    const matcher = (query) => {
        const terms = words(query);
        const phrase = terms.join(" ");
        return ({text = "", value = "", description = ""}) => {
            const fields = [["text", text.toLowerCase(), 2], ["description", description.toLowerCase(), 1]];
            const ranges = {text: [], description: []};
            let score = 0;
            for (const term of terms) {
                let best = 0;
                for (const [name, field, weight] of fields) {
                    for (let at = field.indexOf(term); at !== -1; at = field.indexOf(term, at + term.length)) {
                        ranges[name].push([at, at + term.length]);
                        const wordStart = at === 0 || !/[a-z0-9]/.test(field[at - 1]);
                        best = Math.max(best, weight * (wordStart ? 3 : 2));
                    }
                }
                if (!best && value.toLowerCase().includes(term)) {
                    best = 2;
                }
                if (!best && term.length >= TYPO_MIN_LENGTH) {
                    for (const [name, field, weight] of fields) {
                        const range = findTypo(term, field);
                        if (range) {
                            ranges[name].push(range);
                            best = Math.max(best, weight);
                        }
                    }
                }
                if (!best) {
                    return null;
                }
                score += best;
            }
            // A task name typed in full also matches, word by word, the longer names that share its words
            // (``Isaac-Lift-Franka`` and ``Isaac-Lift-Cable-Franka``); the exact one gets more than the 6 a term
            // scores at most.
            if (terms.length && [text, value].some((name) => words(name).join(" ") === phrase)) {
                score += 6 * terms.length;
            }
            return {score, ranges};
        };
    };

    // Whether an element stays put on the screen while the page scrolls.
    const isPinned = (node) => {
        for (let ancestor = node.parentElement; ancestor; ancestor = ancestor.parentElement) {
            if (["fixed", "sticky"].includes(getComputedStyle(ancestor).position)) {
                return true;
            }
        }
        return false;
    };

    // A label's own text, without the option text of a select nested in it.
    const labelText = (label) => {
        const copy = label.cloneNode(true);
        copy.querySelectorAll("select").forEach((nested) => nested.remove());
        return copy.textContent.replace(/\s+/g, " ").trim();
    };

    const labelsOf = (select) => {
        const labels = new Set(select.labels);
        const around = select.closest("label");
        if (around) {
            labels.add(around);
        }
        return [...labels];
    };

    class Picker {
        constructor(select) {
            this.select = select;
            this.isOpen = false;
            this.syncQueued = false;
            this.escaping = false;
            this.guarded = new WeakSet();
            this.backdrop = document.createElement("div");
            this.backdrop.className = "select-picker-backdrop";
            this.backdrop.hidden = true;
            // A tap on the dimmed page closes the sheet on its click, so that click does not land on what was
            // under the sheet: the theme's sidebar dialog closes on any click outside its box.
            this.backdrop.addEventListener("click", (event) => {
                event.stopPropagation();
                this.view.close();
                this.view.focus();
            });
            // Tells screen readers how many entries the list shows. A region shown and filled in the same update may
            // not be read at all, so it is emptied when the list opens and filled a moment later.
            this.status = document.createElement("div");
            this.status.className = "select-picker-status";
            this.status.setAttribute("role", "status");
            const labels = labelsOf(select);
            const name = select.getAttribute("aria-label") || (labels[0] && labelText(labels[0])) || "";
            this.host = {
                select,
                name,
                get searchable() {
                    const mode = select.dataset.selectPickerSearch;
                    return mode === "on" || (mode !== "off" && select.options.length >= SEARCH_THRESHOLD);
                },
                optionHTML,
                matcher,
                choose: (value) => this.choose(value),
                opened: () => this.opened(),
                closed: () => this.closed(),
                changed: () => {
                    if (this.isOpen) {
                        this.place();
                        this.announce();
                    }
                },
                mount: () => this.mount(),
            };
            this.view = engine(this.host);
            this.decorate();
            this.observe();
            // A label would otherwise move focus to the hidden select; send it to the control instead.
            for (const label of labels) {
                label.addEventListener("click", (event) => {
                    if (!this.view.root.contains(event.target)) {
                        event.preventDefault();
                        this.view.focus();
                    }
                });
            }
            this.onOutside = (event) => {
                if (![this.view.root, this.view.panel, this.backdrop].some((node) => node.contains(event.target))) {
                    this.view.close();
                }
            };
            this.sync();
        }

        // Shared classes and page wiring on the engine's elements, also after an engine rebuilds them.
        decorate() {
            const {root, control, panel, list} = this.view;
            addClass(this.select, "select-picker-native");
            addClass(root, "select-picker-trigger");
            addClass(control, "select-picker-control");
            addClass(panel, "select-picker-panel");
            addClass(list, "select-picker-list");
            if (!root.isConnected) {
                this.select.before(root);
            }
            const style = this.select.getAttribute("style");
            if (style && root.getAttribute("style") !== style) {
                root.setAttribute("style", style);
            }
            if (canPopover && !panel.popover) {
                panel.popover = "manual";
            }
            if (this.status.parentNode !== panel) {
                panel.append(this.status);
            }
            // Escape closes the list only, not a dialog around it as well.
            for (const node of [root, panel]) {
                if (this.guarded.has(node)) {
                    continue;
                }
                this.guarded.add(node);
                // The list can reach past a dialog it is mounted in (the sheet spans the screen), and a click there
                // must not read as a click outside the dialog.
                if (node === panel) {
                    panel.addEventListener("click", (event) => event.stopPropagation());
                }
                node.addEventListener("keydown", (event) => {
                    this.escaping = event.key === "Escape" && this.isOpen;
                }, true);
                node.addEventListener("keydown", (event) => {
                    if (this.escaping) {
                        // While an input method composes, Escape cancels the composition (Safari marks that key only
                        // with ``keyCode`` 229), so only its default is left alone.
                        if (!event.isComposing && event.keyCode !== 229) {
                            event.preventDefault();
                        }
                        event.stopPropagation();
                    }
                });
            }
        }

        // Page scripts set ``value`` directly, which fires no event; route both setters through a sync.
        observe() {
            const queue = () => this.queueSync();
            for (const [property, descriptor] of [["value", valueDescriptor], ["selectedIndex", indexDescriptor]]) {
                Object.defineProperty(this.select, property, {
                    configurable: true,
                    get() {
                        return descriptor.get.call(this);
                    },
                    set(value) {
                        descriptor.set.call(this, value);
                        queue();
                    },
                });
            }
            new MutationObserver(queue).observe(this.select, {
                childList: true,
                subtree: true,
                attributes: true,
                characterData: true,
            });
            this.select.addEventListener("change", queue);
        }

        queueSync() {
            if (this.syncQueued) {
                return;
            }
            this.syncQueued = true;
            queueMicrotask(() => {
                this.syncQueued = false;
                this.sync();
            });
        }

        sync() {
            this.view.sync();
            // An engine may have rebuilt its elements, dropping an open list with them.
            if (this.isOpen && this.view.panel !== this.openPanel) {
                this.closed();
            }
            this.decorate();
            this.view.control.classList.toggle("is-disabled", this.select.disabled);
            if (this.select.disabled && this.isOpen) {
                this.view.close();
            }
        }

        choose(value) {
            if (value === this.select.value) {
                return;
            }
            this.select.value = value;
            this.select.dispatchEvent(new Event("input", {bubbles: true}));
            this.select.dispatchEvent(new Event("change", {bubbles: true}));
        }

        // Inside a modal dialog (the theme's narrow-screen sidebar) the rest of the page is inert.
        mount() {
            const {root, panel} = this.view;
            const host = root.closest("dialog") || document.body;
            if (panel.parentNode !== host || this.backdrop.parentNode !== host) {
                host.append(this.backdrop, panel);
            }
        }

        opened() {
            if (this.isOpen) {
                return;
            }
            for (const picker of [...openPickers]) {
                picker.view.close();
            }
            openPickers.add(this);
            this.isOpen = true;
            this.mount();
            this.openPanel = this.view.panel;
            this.openControl = this.view.control;
            if (canPopover && !this.openPanel.matches(":popover-open")) {
                this.openPanel.showPopover();
            }
            this.backdrop.hidden = false;
            this.openControl.classList.add("is-open");
            this.above = false;
            this.placedAt = "";
            // A scroller around the control, such as the sidebar, can also take it out of sight; a dropdown then closes
            // too (see ``track``). A bottom sheet does not hang from its control.
            this.sight = new IntersectionObserver(([entry]) => {
                if (!entry.isIntersecting && !sheetQuery.matches) {
                    this.view.close();
                }
            });
            this.sight.observe(this.openControl);
            this.status.textContent = "";
            this.announce();
            document.addEventListener("pointerdown", this.onOutside, true);
            // Last, as ``track`` closes the list at once when the control is already out of sight (opened from the
            // keyboard after the page scrolled it away), and ``closed`` then undoes all of the above.
            this.track();
        }

        closed() {
            if (!this.isOpen) {
                return;
            }
            openPickers.delete(this);
            this.isOpen = false;
            if (canPopover && this.openPanel.matches(":popover-open")) {
                this.openPanel.hidePopover();
            }
            this.backdrop.hidden = true;
            this.openControl.classList.remove("is-open");
            cancelAnimationFrame(this.frame);
            this.sight.disconnect();
            clearTimeout(this.announcing);
            document.removeEventListener("pointerdown", this.onOutside, true);
        }

        announce() {
            clearTimeout(this.announcing);
            this.announcing = setTimeout(() => {
                const count = this.view.list.querySelectorAll(".select-picker-option").length;
                this.status.textContent = count ? `${count} ${count === 1 ? "result" : "results"}` : "No matches";
            }, ANNOUNCE_DELAY);
        }

        // While open, the list is placed again on any frame where its control or the visible part of the page moved.
        // The page, the sidebar or any scroller around the control moves it; so does content above it changing height
        // (an image loading, a script filling in a section), which fires no event at all, or the page scrolling to
        // keep the control in place when that happens. A resized window, an on-screen keyboard or a zoom changes the
        // visible part. A control no longer shown closes the list: one without a box (its dialog closed, its section
        // removed) or one hidden with ``visibility`` (the theme hides its desktop sidebar that way on narrow screens,
        // and moves the narrow-screen sidebar back into it when its dialog closes).
        track() {
            if (!this.isOpen) {
                return;
            }
            const {control} = this.view;
            if (!control.getClientRects().length || getComputedStyle(control).visibility !== "visible") {
                this.view.close();
                return;
            }
            const rect = control.getBoundingClientRect();
            // A dropdown hangs from its control, so it closes once the control has left the visible part of the page:
            // scrolled away, or panned away in a zoom.
            const {offsetLeft, offsetTop, width, height} = visualViewport;
            if (!sheetQuery.matches && (rect.bottom < offsetTop || rect.top > offsetTop + height
                || rect.right < offsetLeft || rect.left > offsetLeft + width)) {
                this.view.close();
                return;
            }
            const where = [rect.top, rect.bottom, rect.left, window.scrollX, window.scrollY, window.innerWidth,
                window.innerHeight, visualViewport.offsetTop, visualViewport.offsetLeft, visualViewport.width,
                visualViewport.height].join();
            if (where !== this.placedAt) {
                this.placedAt = where;
                this.place();
            }
            this.frame = requestAnimationFrame(() => this.track());
        }

        place() {
            const {list} = this.view;
            // Placing starts from the list's full height, which would lose how far it was scrolled.
            const {scrollTop} = list;
            list.style.maxHeight = "";
            if (sheetQuery.matches) {
                this.placeSheet();
            } else {
                this.placeDropdown();
            }
            list.scrollTop = scrollTop;
        }

        // Across the bottom of the visible part of the page: above an on-screen keyboard, and inside a zoom.
        placeSheet() {
            const {panel, list} = this.view;
            const style = panel.style;
            for (const property of ["position", "min-width", "--select-picker-room", "top"]) {
                style.removeProperty(property);
            }
            style.left = `${visualViewport.offsetLeft}px`;
            style.width = `${visualViewport.width}px`;
            // The sheet is fixed, so ``bottom`` counts from the bottom of the box fixed boxes are placed in. A page
            // wider than a phone's screen makes that box taller than the screen (and than the document's client
            // box); the backdrop covers exactly that box.
            const frame = this.backdrop.getBoundingClientRect();
            style.bottom = `${frame.bottom - visualViewport.offsetTop - visualViewport.height}px`;
            style.removeProperty("max-height");
            const searchRow = panel.offsetHeight - list.offsetHeight;
            // The list's own padding stays even when its height is capped to nothing, so the sheet is capped too.
            style.maxHeight = `${visualViewport.height}px`;
            list.style.maxHeight = `${Math.max(Math.min(0.6 * visualViewport.height, visualViewport.height - searchRow), 0)}px`;
        }

        // At least as wide as the control, below or above it, its height capped to the room on that side. The list
        // stays on its side (below when it opens) while it fits there and moves only when the other side has more
        // room, so a search does not make it jump. The room is in the visible part of the page, which a pinch zoom
        // shrinks.
        placeDropdown() {
            const {control, panel, list} = this.view;
            const style = panel.style;
            style.removeProperty("width");
            style.removeProperty("max-height");
            const rect = control.getBoundingClientRect();
            const viewportHeight = document.documentElement.clientHeight;
            const {offsetLeft: visibleLeft, offsetTop: visibleTop, width: visibleWidth} = visualViewport;
            const visibleBottom = visibleTop + visualViewport.height;
            // A control in a fixed or sticky container (the sidebar) stays put while the page scrolls, so its list
            // is fixed to the screen; elsewhere it is placed in page coordinates and scrolls with the page.
            const pinned = isPinned(control);
            style.position = pinned ? "fixed" : "absolute";
            const widthRoom = visibleWidth - 2 * VIEWPORT_MARGIN;
            style.minWidth = `${Math.min(rect.width, widthRoom)}px`;
            style.setProperty("--select-picker-room", `${widthRoom}px`);
            const below = visibleBottom - rect.bottom - GAP - VIEWPORT_MARGIN;
            const above = rect.top - visibleTop - GAP - VIEWPORT_MARGIN;
            const height = panel.offsetHeight;
            const [room, other] = this.above ? [above, below] : [below, above];
            if (height > room && other > room) {
                this.above = !this.above;
            }
            const space = this.above ? above : below;
            if (height > space) {
                list.style.maxHeight = `${Math.max(list.offsetHeight - (height - space), 0)}px`;
            }
            const scrollX = pinned ? 0 : window.scrollX;
            const scrollY = pinned ? 0 : window.scrollY;
            const left = Math.min(rect.left, visibleLeft + visibleWidth - panel.offsetWidth - VIEWPORT_MARGIN);
            style.left = `${Math.max(left, visibleLeft + VIEWPORT_MARGIN) + scrollX}px`;
            // Above the control the list hangs from its bottom edge, so filtering it keeps it against the control.
            style.top = this.above ? "" : `${rect.bottom + GAP + scrollY}px`;
            style.bottom = this.above ? `${viewportHeight - rect.top + GAP - scrollY}px` : "";
        }
    }

    const enhance = (select) => {
        if (!engine || !(select instanceof HTMLSelectElement) || pickers.has(select) || select.multiple) {
            return pickers.get(select) || null;
        }
        const picker = new Picker(select);
        pickers.set(select, picker);
        return picker;
    };

    const enhanceWithin = (root) => {
        if (root.matches?.("select[data-select-picker]")) {
            enhance(root);
        }
        root.querySelectorAll?.("select[data-select-picker]").forEach(enhance);
    };

    const start = () => {
        if (started || !engine) {
            return;
        }
        started = true;
        enhanceWithin(document);
        new MutationObserver((records) => {
            for (const record of records) {
                record.addedNodes.forEach(enhanceWithin);
            }
        }).observe(document.body, {childList: true, subtree: true});
    };

    const use = (factory) => {
        engine = factory;
        if (document.readyState === "loading") {
            document.addEventListener("DOMContentLoaded", start);
        } else {
            start();
        }
    };

    window.IsaacLabSelectPicker = {use};
})();
