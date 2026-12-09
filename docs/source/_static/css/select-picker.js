/*
 * Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

// The docs picker, drawn without a third-party widget: a text box that searches the entries of the select it stands
// in for (select-picker-common.js), with the list under it. The box shows the chosen entry; opening the list clears
// it for a search, and Escape or leaving the box puts the chosen entry back.
(() => {
    "use strict";

    const {choose, entries, entryHTML, replace, search, start, watch} = window.IsaacLabPicker;
    let pickers = 0;

    const node = (tag, className, attributes = {}) => {
        const element = document.createElement(tag);
        element.className = className;
        for (const [name, value] of Object.entries(attributes)) {
            element.setAttribute(name, value);
        }
        return element;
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
        });
        const list = node("div", "select-picker-list", {id, role: "listbox"});
        list.hidden = true;
        root.append(input, list);
        input.setAttribute("aria-label", replace(select, root));
        let shown = [];
        let active = -1;

        const chosenText = () => select.selectedOptions[0]?.text || "";

        const setActive = (index) => {
            list.querySelector("[aria-selected=true]")?.setAttribute("aria-selected", "false");
            active = index;
            const option = index >= 0 ? list.children.namedItem(`${id}-${index}`) : null;
            input.setAttribute("aria-activedescendant", option ? option.id : "");
            if (option) {
                // Scrolls the list, and only the list, to the entry.
                option.setAttribute("aria-selected", "true");
                const bottom = option.offsetTop + option.offsetHeight;
                list.scrollTop = Math.min(option.offsetTop, Math.max(list.scrollTop, bottom - list.clientHeight));
            }
        };

        // Lists the entries that match the box, under their group headings; the best match, or with an empty box the
        // chosen entry, is active.
        const render = () => {
            shown = search(entries(select).filter((entry) => !entry.disabled), input.value);
            const rows = shown.flatMap((entry, index) => {
                const option = node("div", "select-picker-option", {id: `${id}-${index}`, role: "option"});
                option.innerHTML = entryHTML(entry);
                if (!entry.group || entry.group === shown[index - 1]?.group) {
                    return [option];
                }
                const heading = node("div", "select-picker-group", {role: "presentation"});
                heading.textContent = entry.group;
                return [heading, option];
            });
            const empty = node("div", "select-picker-empty");
            empty.textContent = "No matches";
            list.replaceChildren(...(rows.length ? rows : [empty]));
            setActive(input.value ? Math.min(0, shown.length - 1) : shown.findIndex((e) => e.value === select.value));
        };

        const open = () => {
            if (list.hidden) {
                input.placeholder = chosenText();
                input.value = "";
                list.hidden = false;
                input.setAttribute("aria-expanded", "true");
                render();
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

    start(enhance);
})();
