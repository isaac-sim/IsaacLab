/*
 * Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

// The searchable docs picker: a text box that stands in for a native ``<select data-select-picker>`` and searches its
// entries, with the list under it in the page. The select stays in the page, hidden, as the source of truth: page
// scripts keep reading and writing it, and a choice in the picker sets its value and dispatches ``input`` and
// ``change`` on it. ``<optgroup label>`` groups the entries; ``option.dataset.description`` is a second line and
// ``option.dataset.image`` a thumbnail.
(() => {
    "use strict";

    // Search terms shorter than this must appear as typed; longer ones may be one letter off.
    const TYPO_MIN_LENGTH = 4;
    let pickers = 0;

    // The select's enabled options as plain entries, in page order.
    const entries = (select) => [...select.options].filter((option) => !option.matches(":disabled")).map((option) => ({
        value: option.value,
        text: option.text,
        description: option.dataset.description || "",
        image: option.dataset.image || "",
        group: option.parentElement.tagName === "OPTGROUP" ? option.parentElement.label : "",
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

    // Whether every word of ``query`` is in ``text``; a word of four letters or more may instead be one letter off the
    // start of one of its words. Words split at spaces, hyphens and underscores, so a name typed in full matches.
    const matches = (query, text) => {
        const lower = text.toLowerCase();
        return words(query).every((term) => lower.includes(term)
            || (term.length >= TYPO_MIN_LENGTH && lower.split(/[^a-z0-9]+/).some((word) => [-1, 0, 1]
                .some((offset) => withinOneEdit(term, word.slice(0, term.length + offset))))));
    };

    // How well ``query`` matches an entry, 0 when a word of it matches nowhere: a word that starts a word of the name
    // counts most, then one inside the name, then one in the second line or value, or one letter off. An entry named
    // exactly what was typed ranks above every entry that only shares its words (``Isaac-Lift-Franka``).
    const score = (entry, query) => {
        const name = entry.text.toLowerCase();
        const terms = words(query);
        const scores = terms.map((term) => (name.split(/[^a-z0-9]+/).some((word) => word.startsWith(term)) ? 3
            : name.includes(term) ? 2
            : matches(term, `${name} ${entry.description} ${entry.value}`) ? 1 : 0));
        const exact = words(name).join(" ") === terms.join(" ") ? 3 * terms.length : 0;
        return scores.includes(0) ? 0 : scores.reduce((total, value) => total + value, exact);
    };

    // The entries that match ``query``, best first, so the list re-ranks as the user types: the group with the best
    // match first, the best entries first within a group, page order between equals. An empty query keeps page order.
    const search = (list, query) => {
        if (!words(query).length) {
            return list;
        }
        const scored = list.map((entry) => ({entry, score: score(entry, query)})).filter((item) => item.score);
        const best = new Map();
        scored.forEach(({entry, score: value}) => best.set(entry.group, Math.max(best.get(entry.group) || 0, value)));
        const groups = [...best.keys()];
        return scored
            .sort((a, b) => best.get(b.entry.group) - best.get(a.entry.group)
                || groups.indexOf(a.entry.group) - groups.indexOf(b.entry.group)
                || b.score - a.score)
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

    // Calls ``onChange`` when the select changes: its options, or its value, which page scripts set without an event.
    const watch = (select, onChange) => {
        for (const property of ["value", "selectedIndex"]) {
            const native = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, property);
            Object.defineProperty(select, property, {
                get: native.get,
                set(next) {
                    native.set.call(this, next);
                    onChange();
                },
            });
        }
        new MutationObserver(onChange).observe(select, {childList: true, subtree: true, attributes: true});
    };

    const node = (tag, className, attributes = {}, text = "") => {
        const element = Object.assign(document.createElement(tag), {className, textContent: text});
        Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, value));
        return element;
    };

    // One entry: a thumbnail, the name and a second line.
    const entryNode = (entry, id) => {
        const option = node("div", "select-picker-option", {id, role: "option"});
        option.append(
            ...(entry.image ? [node("img", "select-picker-thumb", {src: entry.image, alt: "", loading: "lazy"})] : []),
            node("span", "select-picker-label", {}, entry.text),
            node("span", "select-picker-detail", {}, entry.description),
        );
        return option;
    };

    const enhance = (select) => {
        const id = `select-picker-${(pickers += 1)}`;
        const root = node("div", "select-picker");
        const input = node("input", "select-picker-input", {
            type: "text",
            role: "combobox",
            autocomplete: "off",
            spellcheck: "false",
            "aria-autocomplete": "list",
            "aria-expanded": "false",
            "aria-controls": id,
            "aria-label": select.getAttribute("aria-label") || "",
        });
        const list = node("div", "select-picker-list", {id, role: "listbox"});
        list.hidden = true;
        root.append(input, list);
        select.style.display = "none";
        select.before(root);
        let shown = [];
        let active = -1;

        const chosenText = () => select.selectedOptions[0]?.text || "";

        const setActive = (index) => {
            list.querySelector("[aria-selected=true]")?.setAttribute("aria-selected", "false");
            active = index;
            const option = index >= 0 ? document.getElementById(`${id}-${index}`) : null;
            input.setAttribute("aria-activedescendant", option ? option.id : "");
            if (option) {
                // Scrolls the list, and only the list, to the entry.
                option.setAttribute("aria-selected", "true");
                const bottom = option.offsetTop + option.offsetHeight;
                list.scrollTop = Math.min(option.offsetTop, Math.max(list.scrollTop, bottom - list.clientHeight));
            }
        };

        // Lists the entries that match the box, each group named by its heading so a screen reader announces it; the
        // best match, or with an empty box the chosen entry, is active.
        const render = () => {
            shown = search(entries(select), input.value);
            const groups = [...new Set(shown.map((entry) => entry.group))].map((group, number) => {
                const heading = `${id}-group-${number}`;
                const box = node("div", "", group ? {role: "group", "aria-labelledby": heading} : {});
                box.append(...(group ? [node("div", "select-picker-group", {id: heading}, group)] : []));
                shown.forEach((entry, at) => entry.group === group && box.append(entryNode(entry, `${id}-${at}`)));
                return box;
            });
            list.replaceChildren(...(groups.length ? groups : [node("div", "select-picker-empty", {}, "No matches")]));
            const chosen = shown.findIndex((entry) => entry.value === select.value);
            setActive(input.value ? Math.min(0, shown.length - 1) : chosen);
        };

        const open = () => {
            if (list.hidden) {
                input.placeholder = chosenText();
                input.value = "";
                list.hidden = false;
                input.setAttribute("aria-expanded", "true");
                render();
                // On a touch screen the keyboard covers the lower half: the box goes to the top, the list under it.
                if (matchMedia("(pointer: coarse)").matches) {
                    root.scrollIntoView({block: "start"});
                }
            }
        };

        const close = () => {
            list.hidden = true;
            input.setAttribute("aria-expanded", "false");
            input.setAttribute("aria-activedescendant", "");
            input.value = chosenText();
        };

        const pick = (index) => {
            if (shown[index]) {
                choose(select, shown[index].value);
            }
            close();
        };

        input.addEventListener("click", open);
        // A closed list opens before an edit lands, so what is typed or pasted into the box is not cleared with it.
        input.addEventListener("beforeinput", (event) => list.hidden && !event.isComposing && open());
        input.addEventListener("input", () => (list.hidden ? open() : render()));
        input.addEventListener("blur", close);
        input.addEventListener("keydown", (event) => {
            const step = {ArrowDown: 1, ArrowUp: -1, PageDown: 8, PageUp: -8}[event.key];
            if (step && list.hidden) {
                open();
            } else if (step && shown.length) {
                setActive(Math.max(0, Math.min(shown.length - 1, active + step)));
            } else if (event.key === "Enter" && !list.hidden && !event.isComposing) {
                pick(active);
            } else if (event.key === "Escape" && !list.hidden && !event.isComposing) {
                close();
            } else {
                return;
            }
            event.preventDefault();
            event.stopPropagation();
        });
        // A press on the list must not take the focus from the box, and a click there must not reach the label around
        // the picker, which would click the box and open the list again.
        list.addEventListener("mousedown", (event) => event.preventDefault());
        list.addEventListener("click", (event) => {
            event.preventDefault();
            const option = event.target.closest("[role=option]");
            if (option) {
                pick(Number(option.id.slice(id.length + 1)));
            }
        });
        watch(select, () => (list.hidden ? close() : render()));
        close();
    };

    const start = () => document.querySelectorAll("select[data-select-picker]").forEach(enhance);
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", start);
    } else {
        start();
    }
})();
