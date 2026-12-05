/*
 * Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

// The list engine of the docs dropdown (see select-picker.js): a button that opens a listbox with an optional
// search box, grouped entries, and native-select keyboard handling.

(() => {
    "use strict";

    const PAGE_STEP = 8;
    const finePointerQuery = window.matchMedia("(pointer: fine)");
    let listboxCount = 0;

    const element = (tag, className, attributes = {}) => {
        const node = document.createElement(tag);
        if (className) {
            node.className = className;
        }
        for (const [name, value] of Object.entries(attributes)) {
            node.setAttribute(name, value);
        }
        return node;
    };

    // Wraps the given ``[start, end)`` ranges of the text of ``node`` in <span class="highlight">.
    const highlight = (node, ranges) => {
        if (!node || !ranges.length) {
            return;
        }
        const text = node.textContent;
        const marked = new Array(text.length).fill(false);
        for (const [start, end] of ranges) {
            marked.fill(true, start, end);
        }
        const fragment = document.createDocumentFragment();
        let start = 0;
        for (let end = 1; end <= text.length; end += 1) {
            if (end === text.length || marked[end] !== marked[start]) {
                const chunk = text.slice(start, end);
                if (marked[start]) {
                    const mark = element("span", "highlight");
                    mark.textContent = chunk;
                    fragment.append(mark);
                } else {
                    fragment.append(chunk);
                }
                start = end;
            }
        }
        node.replaceChildren(fragment);
    };

    class Listbox {
        constructor(host) {
            this.host = host;
            this.select = host.select;
            this.id = `select-picker-${(listboxCount += 1)}`;
            this.entries = [];
            this.activeIndex = -1;
            this.typed = "";
            this.typedAt = 0;

            this.root = element("div");
            this.control = element("button", "", {
                type: "button",
                role: "combobox",
                "aria-haspopup": "listbox",
                "aria-expanded": "false",
                "aria-controls": `${this.id}-list`,
            });
            if (host.name) {
                this.control.setAttribute("aria-label", host.name);
            }
            this.valueLabel = element("span", "select-picker-value");
            this.control.append(this.valueLabel);
            this.root.append(this.control);

            this.panel = element("div", "", {id: `${this.id}-panel`});
            this.panel.hidden = true;
            this.search = element("input", "select-picker-search", {
                type: "search",
                placeholder: "Search…",
                autocomplete: "off",
                spellcheck: "false",
                "aria-label": `Search ${host.name || "options"}`,
                "aria-controls": `${this.id}-list`,
                "aria-autocomplete": "list",
            });
            this.searchRow = element("div", "select-picker-search-row");
            this.searchRow.append(this.search);
            this.list = element("div", "", {
                id: `${this.id}-list`,
                role: "listbox",
                tabindex: "-1",
                "aria-label": host.name || "Options",
            });
            this.panel.append(this.searchRow, this.list);
            this.bind();
        }

        get isOpen() {
            return !this.panel.hidden;
        }

        bind() {
            this.control.addEventListener("click", () => (this.isOpen ? this.close(true) : this.open()));
            this.control.addEventListener("keydown", (event) => this.onControlKey(event));
            this.search.addEventListener("input", () => this.render(true));
            this.search.addEventListener("keydown", (event) => this.onListKey(event));
            this.list.addEventListener("keydown", (event) => this.onListKey(event));
            // A click on what is not an entry (the panel's padding, a group heading, "No matches") keeps the focus
            // where it was, so typing, Escape and the arrow keys still reach the search box or the list.
            this.panel.addEventListener("mousedown", (event) => {
                if ([this.panel, this.searchRow].includes(event.target)
                    || event.target.closest(".select-picker-group-label, .select-picker-empty")) {
                    event.preventDefault();
                }
            });
            this.list.addEventListener("pointermove", (event) => {
                const index = this.entries.findIndex((entry) => entry.node.contains(event.target));
                if (index !== -1 && index !== this.activeIndex && !this.entries[index].option.disabled) {
                    this.setActive(index, false);
                }
            });
            this.list.addEventListener("click", (event) => {
                const entry = this.entries.find((candidate) => candidate.node.contains(event.target));
                if (entry) {
                    this.choose(entry.option);
                }
            });
        }

        sync() {
            const selected = this.select.selectedOptions[0];
            this.valueLabel.textContent = selected ? selected.text : "";
            this.control.title = selected?.text || "";
            this.control.disabled = this.select.disabled;
            if (this.isOpen && !this.select.disabled) {
                this.render(false);
            }
        }

        focus() {
            this.control.focus();
        }

        onControlKey(event) {
            if (["ArrowDown", "ArrowUp", "Enter", " "].includes(event.key)) {
                event.preventDefault();
                this.open("", true);
            } else if (event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey && this.host.searchable) {
                event.preventDefault();
                this.open(event.key);
            }
        }

        onListKey(event) {
            // Keys that pick a candidate in an input method (Chinese, Japanese, ...) are the input method's; Safari
            // marks the key that ends the composition only with ``keyCode`` 229.
            if (event.isComposing || event.keyCode === 229) {
                return;
            }
            const steps = {ArrowDown: 1, ArrowUp: -1, PageDown: PAGE_STEP, PageUp: -PAGE_STEP};
            if (event.key in steps) {
                event.preventDefault();
                this.moveActive(steps[event.key]);
            } else if (event.key === "Home" && event.target === this.list) {
                event.preventDefault();
                this.setActive(this.enabledIndex(0, 1), true);
            } else if (event.key === "End" && event.target === this.list) {
                event.preventDefault();
                this.setActive(this.enabledIndex(this.entries.length - 1, -1), true);
            } else if (event.key === "Enter" || (event.key === " " && event.target === this.list)) {
                // Space chooses as in a native select, but only in the list: in the search box it is typed.
                event.preventDefault();
                const entry = this.entries[this.activeIndex];
                if (entry) {
                    this.choose(entry.option);
                }
            } else if (event.key === "Escape") {
                event.preventDefault();
                this.close(true);
            } else if (event.key === "Tab") {
                // Focus goes back to the control, and the browser's own Tab then moves on from there.
                this.close(true);
            } else if (event.target === this.list && event.key.length === 1 && !event.ctrlKey && !event.metaKey) {
                this.typeAhead(event.key);
            }
        }

        // Without a search box, typed characters jump to the next option starting with them, as in a native select.
        typeAhead(character) {
            const now = Date.now();
            this.typed = now - this.typedAt < 700 ? this.typed + character.toLowerCase() : character.toLowerCase();
            this.typedAt = now;
            const count = this.entries.length;
            for (let offset = this.typed.length === 1 ? 1 : 0; offset <= count; offset += 1) {
                const index = (this.activeIndex + offset + count) % count;
                const entry = this.entries[index];
                if (entry && !entry.option.disabled && entry.option.text.toLowerCase().startsWith(this.typed)) {
                    this.setActive(index, true);
                    return;
                }
            }
        }

        open(initialQuery = "", fromKeyboard = false) {
            if (this.isOpen || this.select.disabled) {
                return;
            }
            const searchable = this.host.searchable;
            this.searchRow.hidden = !searchable;
            this.search.value = initialQuery;
            this.host.mount();
            this.panel.hidden = false;
            this.control.setAttribute("aria-expanded", "true");
            this.entries = [];
            this.activeIndex = -1;
            this.render(Boolean(initialQuery), false);
            this.host.opened();
            this.reveal();
            // On a touch screen the list takes the focus, so an on-screen keyboard does not pop up over it; opened from
            // a keyboard, or by typing, the search box does.
            const focusTarget = searchable && (finePointerQuery.matches || fromKeyboard || initialQuery)
                ? this.search
                : this.list;
            focusTarget.focus({preventScroll: true});
        }

        close(restoreFocus = false) {
            if (!this.isOpen) {
                return;
            }
            this.panel.hidden = true;
            this.control.setAttribute("aria-expanded", "false");
            this.search.removeAttribute("aria-activedescendant");
            this.list.removeAttribute("aria-activedescendant");
            this.host.closed();
            if (restoreFocus) {
                this.control.focus();
            }
        }

        choose(option) {
            if (option.disabled) {
                return;
            }
            this.close(true);
            this.host.choose(option.value);
        }

        // Rebuilds the list from the select's current options: those matching the search box, best matches first
        // within each group.
        render(queryChanged, scroll = true) {
            const query = this.host.searchable ? this.search.value.trim() : "";
            const match = this.host.matcher(query);
            const activeValue = queryChanged ? null : this.entries[this.activeIndex]?.option.value;
            const groups = new Map();
            for (const option of this.select.options) {
                const description = option.dataset.description || "";
                const found = option.hidden ? null : match({text: option.text, value: option.value, description});
                if (!found) {
                    continue;
                }
                const group = option.parentElement instanceof HTMLOptGroupElement ? option.parentElement : null;
                if (!groups.has(group)) {
                    groups.set(group, []);
                }
                const node = element("div", "select-picker-option", {role: "option", "aria-selected": String(option.selected)});
                node.classList.toggle("selected", option.selected);
                if (option.disabled) {
                    node.setAttribute("aria-disabled", "true");
                }
                const reason = option.disabled ? option.title : "";
                node.innerHTML = this.host.optionHTML({text: option.text, description, image: option.dataset.image, reason});
                highlight(node.querySelector(".select-picker-label"), found.ranges.text);
                if (!reason) {
                    highlight(node.querySelector(".select-picker-detail"), found.ranges.description);
                }
                groups.get(group).push({option, node, score: found.score});
            }
            this.entries = [];
            for (const members of groups.values()) {
                if (query) {
                    members.sort((a, b) => b.score - a.score);
                }
                for (const entry of members) {
                    entry.node.id = `${this.id}-option-${this.entries.length}`;
                    this.entries.push(entry);
                }
            }

            const sections = [];
            for (const [group, members] of groups) {
                const nodes = members.map((entry) => entry.node);
                if (!group) {
                    sections.push(...nodes);
                    continue;
                }
                const headingId = `${this.id}-group-${sections.length}`;
                const section = element("div", "select-picker-group", {role: "group", "aria-labelledby": headingId});
                const heading = element("div", "select-picker-group-label", {id: headingId});
                heading.textContent = group.label;
                section.append(heading, ...nodes);
                sections.push(section);
            }
            if (!this.entries.length) {
                const empty = element("div", "select-picker-empty");
                empty.textContent = "No matches";
                sections.push(empty);
            }
            this.list.replaceChildren(...sections);

            const keep = this.entries.findIndex((entry) => entry.option.value === activeValue);
            const selected = this.entries.findIndex((entry) => entry.option.selected && !entry.option.disabled);
            const start = keep !== -1 ? keep : !queryChanged && selected !== -1 ? selected : this.enabledIndex(0, 1);
            this.setActive(start, scroll);
            this.host.changed();
        }

        enabledIndex(from, step) {
            for (let index = from; index >= 0 && index < this.entries.length; index += step) {
                if (!this.entries[index].option.disabled) {
                    return index;
                }
            }
            return -1;
        }

        moveActive(step) {
            const direction = Math.sign(step);
            const target = Math.min(Math.max(this.activeIndex + step, 0), this.entries.length - 1);
            const index = this.enabledIndex(target, direction);
            this.setActive(index !== -1 ? index : this.enabledIndex(target, -direction), true);
        }

        setActive(index, scroll) {
            this.entries[this.activeIndex]?.node.classList.remove("active");
            this.activeIndex = index;
            const entry = this.entries[index];
            for (const owner of [this.search, this.list]) {
                if (entry) {
                    owner.setAttribute("aria-activedescendant", entry.node.id);
                } else {
                    owner.removeAttribute("aria-activedescendant");
                }
            }
            if (entry) {
                entry.node.classList.add("active");
                if (scroll) {
                    this.reveal();
                }
            }
        }

        // Scrolls the list, and only the list, to bring the active entry into view.
        reveal() {
            const node = this.entries[this.activeIndex]?.node;
            if (!node) {
                return;
            }
            const view = this.list.getBoundingClientRect();
            const box = node.getBoundingClientRect();
            if (box.top < view.top) {
                this.list.scrollTop -= view.top - box.top;
            } else if (box.bottom > view.bottom) {
                this.list.scrollTop += box.bottom - view.bottom;
            }
        }
    }

    window.IsaacLabSelectPicker?.use((host) => new Listbox(host));
})();
