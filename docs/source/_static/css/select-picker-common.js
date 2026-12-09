/*
 * Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

// What a searchable docs picker shares with the native ``<select data-select-picker>`` it stands in for, whichever
// widget draws it (select-picker.js): the entries read from the select, the search, the markup of one entry, and
// keeping the two in step. The select stays in the page, hidden, as the source of truth: page scripts keep reading
// and writing it, and a choice in the picker sets its value and dispatches ``input`` and ``change`` on it.
//
// Markup read from the select: ``<optgroup label>`` groups the entries; ``option.dataset.description`` is a second
// line and ``option.dataset.image`` a thumbnail.
window.IsaacLabPicker = (() => {
    "use strict";

    // Search terms shorter than this must appear as typed; longer ones may be one letter off.
    const TYPO_MIN_LENGTH = 4;

    const escapeHTML = (text) => String(text).replace(/[&<>"']/g, (character) => `&#${character.charCodeAt(0)};`);

    // The inside of one entry: a thumbnail, the name and a second line.
    const entryHTML = ({text, description, image}) => '<span class="select-picker-entry">'
        + (image ? `<img class="select-picker-thumb" src="${escapeHTML(image)}" alt="" loading="lazy">` : "")
        + `<span class="select-picker-text"><span class="select-picker-label">${escapeHTML(text)}</span>`
        + (description ? `<span class="select-picker-detail">${escapeHTML(description)}</span>` : "")
        + "</span></span>";

    // The select's options as plain entries, in page order.
    const entries = (select) => [...select.options].map((option, index) => ({
        value: option.value,
        text: option.text,
        description: option.dataset.description || "",
        image: option.dataset.image || "",
        group: option.parentElement.tagName === "OPTGROUP" ? option.parentElement.label : "",
        disabled: option.disabled,
        index,
    }));

    const words = (text) => text.toLowerCase().split(/[\s_-]+/).filter(Boolean);

    // Whether ``a`` and ``b`` differ by at most one letter added, dropped or replaced, or two neighbors swapped.
    const withinOneEdit = (a, b) => {
        if (Math.abs(a.length - b.length) > 1) {
            return false;
        }
        let at = 0;
        while (at < a.length && a[at] === b[at]) {
            at += 1;
        }
        return a.slice(at + 1) === b.slice(at + 1)
            || a.slice(at) === b.slice(at + 1)
            || a.slice(at + 1) === b.slice(at)
            || (a[at] === b[at + 1] && a[at + 1] === b[at] && a.slice(at + 2) === b.slice(at + 2));
    };

    // Whether ``term`` matches a word of ``text``, or the start of one, with one letter off.
    const hasTypo = (term, text) => text.split(/[^a-z0-9]+/).some((word) => {
        for (let length = term.length - 1; length <= Math.min(term.length + 1, word.length); length += 1) {
            if (withinOneEdit(term, word.slice(0, length))) {
                return true;
            }
        }
        return false;
    });

    // How well ``query`` matches an entry; 0 when a search term is missing from it. Every term must match; terms are
    // split at spaces, hyphens and underscores, so a task name typed in full is matched word by word. A term matches
    // as typed, best at the start of a word and in the name rather than the second line or the value; failing that, a
    // term of four letters or more matches a word, or the start of one, that is one letter off. An entry named
    // exactly what was typed scores above every entry that only shares its words (``Isaac-Lift-Franka`` and
    // ``Isaac-Lift-Cable-Franka``).
    const score = (query, {text = "", value = "", description = ""}) => {
        const terms = words(query);
        const fields = [[text.toLowerCase(), 2], [description.toLowerCase(), 1]];
        let total = 0;
        for (const term of terms) {
            let best = 0;
            for (const [field, weight] of fields) {
                if (field.includes(term)) {
                    const atWordStart = field.split(/[^a-z0-9]+/).some((word) => word.startsWith(term));
                    best = Math.max(best, weight * (atWordStart ? 3 : 2));
                }
            }
            if (!best && value.toLowerCase().includes(term)) {
                best = 2;
            }
            if (!best && term.length >= TYPO_MIN_LENGTH) {
                best = Math.max(0, ...fields.filter(([field]) => hasTypo(term, field)).map(([, weight]) => weight));
            }
            if (!best) {
                return 0;
            }
            total += best;
        }
        if (terms.length && [text, value].some((name) => words(name).join(" ") === terms.join(" "))) {
            total += 6 * terms.length;
        }
        return total;
    };

    // The entries that match ``query``, best first: the group with the best match first, the best entries first within
    // a group, page order between equals. An empty query keeps every entry in page order.
    const search = (list, query) => {
        if (!words(query).length) {
            return list;
        }
        const scored = list.map((entry) => ({entry, score: score(query, entry)})).filter((item) => item.score > 0);
        const groupBest = new Map();
        for (const {entry, score: value} of scored) {
            groupBest.set(entry.group, Math.max(groupBest.get(entry.group) || 0, value));
        }
        const groups = [...groupBest.keys()];
        return scored
            .sort((a, b) => groupBest.get(b.entry.group) - groupBest.get(a.entry.group)
                || groups.indexOf(a.entry.group) - groups.indexOf(b.entry.group)
                || b.score - a.score
                || a.entry.index - b.entry.index)
            .map((item) => item.entry);
    };

    // Sets the select's value as a user would, so the page's listeners run.
    const choose = (select, value) => {
        if (select.value !== value) {
            select.value = value;
            select.dispatchEvent(new Event("input", {bubbles: true}));
            select.dispatchEvent(new Event("change", {bubbles: true}));
        }
    };

    // Calls ``onChange`` once after the select changes: its options, or its value, which page scripts set directly
    // without an event.
    const watch = (select, onChange) => {
        let queued = false;
        const queue = () => {
            if (!queued) {
                queued = true;
                queueMicrotask(() => {
                    queued = false;
                    onChange();
                });
            }
        };
        for (const property of ["value", "selectedIndex"]) {
            const native = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, property);
            Object.defineProperty(select, property, {
                configurable: true,
                get() {
                    return native.get.call(this);
                },
                set(next) {
                    native.set.call(this, next);
                    queue();
                },
            });
        }
        new MutationObserver(queue).observe(select, {childList: true, subtree: true, attributes: true});
        select.addEventListener("change", queue);
    };

    // Hides the select and puts ``root`` in its place; the select keeps its label's text as the picker's name.
    const replace = (select, root) => {
        select.classList.add("select-picker-native");
        select.before(root);
        return select.getAttribute("aria-label") || select.labels[0]?.textContent.trim() || "";
    };

    // Runs ``enhance`` on every opted-in select once the page is parsed.
    const start = (enhance) => {
        const run = () => document.querySelectorAll("select[data-select-picker]").forEach(enhance);
        if (document.readyState === "loading") {
            document.addEventListener("DOMContentLoaded", run);
        } else {
            run();
        }
    };

    return {choose, entries, entryHTML, replace, search, score, start, watch};
})();
