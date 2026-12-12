/*
 * Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

(() => {
    "use strict";

    const initializeEnvironmentBrowser = () => {
        // Generated from the core and contributed Gym registry entries.
        // START-AUTO-GENERATED: environment-browser-task-rows
        const taskRows = [];
        // END-AUTO-GENERATED: environment-browser-task-rows

        const splitValues = (value) => value ? value.split(",") : [];
        const selectors = ["physics", "renderer", "presets"];
        const runKey = (values) => selectors.map((selector) => values[selector]).join("|");
        const tasks = taskRows.map(([
            task, rl, physics, renderer, presets, previewImage = "",
            pretrainedCheckpointPresetCompatibility = {},
            defaultAlgorithms = {},
            runExtras = {},
            trainingCheckpointLibraries = [],
        ]) => ({
            task,
            scope: task.startsWith("IsaacContrib-") ? "contrib" : "core",
            rl: splitValues(rl),
            physics: splitValues(physics),
            renderer: splitValues(renderer),
            presets: splitValues(presets),
            previewImage,
            pretrainedCheckpointPresetCompatibility,
            defaultAlgorithms,
            runExtras,
            trainingCheckpointLibraries,
        }));

        const builder = document.querySelector("[data-environment-browser]");
        const preview = document.querySelector("[data-environment-preview]");
        const taskBrowser = document.querySelector("[data-environment-tasks]");
        if (!builder || !preview || !taskBrowser || tasks.length === 0) {
            return;
        }

        const fields = Object.fromEntries(
            [...builder.querySelectorAll("[data-environment-field]")].map((field) => [
                field.dataset.environmentField,
                field,
            ]),
        );
        const commandOutput = builder.querySelector("[data-command-output]");
        const copyButton = builder.querySelector("[data-copy-command]");
        const copyStatus = builder.querySelector("[data-copy-status]");
        const modeButtons = [...builder.querySelectorAll("[data-command-mode]")];
        const scopeButtons = [...taskBrowser.querySelectorAll("[data-task-scope]")];
        const taskList = taskBrowser.querySelector("[data-task-list]");
        const taskSearch = taskBrowser.querySelector("[data-task-search]");
        const taskCategory = taskBrowser.querySelector("[data-task-category]");
        const taskCount = taskBrowser.querySelector("[data-task-count]");
        const taskEmpty = taskBrowser.querySelector("[data-task-empty]");
        const state = {mode: "train", scope: "core", task: "Isaac-Cartpole"};
        const rlLibraryExtras = {
            rl_games: "rl-games",
            sb3: "sb3",
            skrl: "skrl",
            rlinf: "rlinf",
            torchrl: "torchrl",
        };

        const variantOrder = ["manager", "direct", "camera", "direct-camera", "mdp2"];
        const variantLabels = {
            manager: "Manager",
            direct: "Direct",
            camera: "Camera",
            "direct-camera": "Direct-Camera",
            mdp2: "MDP2",
        };
        const variantOf = (task) => {
            if (task.endsWith("-MDP2")) return "mdp2";
            if (task.endsWith("-Camera-Direct")) return "direct-camera";
            if (task.endsWith("-Direct")) return "direct";
            if (task.endsWith("-Camera")) return "camera";
            return "manager";
        };
        const baseTaskName = (task) => task
            .replace(/-Camera-Direct$/, "")
            .replace(/-Direct$/, "")
            .replace(/-Camera$/, "")
            .replace(/-MDP2$/, "");
        const selectedTask = () => tasks.find((task) => task.task === state.task) || tasks[0];
        const tasksForScope = (scope = state.scope) => tasks.filter((task) => (
            scope === "mdp2" ? variantOf(task.task) === "mdp2" : task.scope === scope
        ));
        const categoryFor = (task) => {
            if (/Velocity|Navigation|TrackPosition|Locomanip|Humanoid/.test(task)) return "locomotion";
            if (/Lift|Reach|Reorient|Drawer|Handover|Keyboard|Assemble|Assembly|Factory|NIST|Forge|Stack|PickPlace|Place|Particle|Cabinet|Gear|Trocar/.test(task)) {
                return "manipulation";
            }
            return "classic";
        };
        const groupTasks = (taskItems) => {
            const groups = new Map();
            for (const task of taskItems) {
                const base = baseTaskName(task.task);
                if (!groups.has(base)) groups.set(base, []);
                groups.get(base).push(task);
            }
            for (const variants of groups.values()) {
                variants.sort((left, right) => (
                    variantOrder.indexOf(variantOf(left.task)) - variantOrder.indexOf(variantOf(right.task))
                ));
            }
            return groups;
        };
        const populateSelect = (select, values, preferred) => {
            const choices = values.length ? values : [""];
            select.replaceChildren(...choices.map((value) => new Option(value || "default", value)));
            select.value = preferred.find((value) => value && values.includes(value)) || values[0] || "";
            select.disabled = values.length === 0;
            select.preferred = preferred;
        };
        const selectorValues = () => Object.fromEntries(
            selectors.map((selector) => [selector, fields[selector].value]),
        );
        const isLaunchable = (task, values) => Object.hasOwn(task.runExtras, runKey(values));
        const settleSelectors = (kept) => {
            const task = selectedTask();
            const current = selectorValues();
            if (!isLaunchable(task, current)) {
                const choices = (selector) => {
                    if (selector === kept) return [current[selector]];
                    const options = [...fields[selector].options].map((option) => option.value);
                    const preferred = (fields[selector].preferred || []).filter((value) => options.includes(value));
                    return [...new Set([current[selector], ...preferred, ...options])];
                };
                const [physicsChoices, rendererChoices, presetChoices] = selectors.map(choices);
                const settled = physicsChoices.flatMap((physics) => rendererChoices.flatMap((renderer) => (
                    presetChoices.map((presets) => ({physics, renderer, presets}))
                ))).find((values) => isLaunchable(task, values));
                if (settled) selectors.forEach((selector) => { fields[selector].value = settled[selector]; });
            }
        };
        const updateTaskControls = () => {
            const task = selectedTask();
            const withDefault = (values) => values.length ? [...values, ""] : [];
            populateSelect(fields.rl, task.rl, [fields.rl.value, "rsl_rl", "rl_games", "skrl", "sb3"]);
            populateSelect(fields.physics, withDefault(task.physics), [
                fields.physics.value,
                "newton_mjwarp",
                "isaacsim_physx",
                "ovphysx",
                "newton_kamino",
            ]);
            const preferredRenderer = fields.physics.value === "ovphysx" ? "ovrtx"
                : (fields.physics.value === "isaacsim_physx" ? "isaacsim_rtx" : "newton_warp");
            populateSelect(fields.renderer, withDefault(task.renderer), [
                fields.renderer.value,
                preferredRenderer,
                "ovrtx",
            ]);
            populateSelect(fields.presets, withDefault(task.presets), [
                fields.presets.value,
                "joint",
                "ik",
                "rgb",
                "cube",
                "single_camera",
            ]);
            settleSelectors("physics");
        };
        const currentCommand = () => {
            const task = selectedTask();
            const extras = [...(task.runExtras[runKey(selectorValues())] || [])];
            if (rlLibraryExtras[fields.rl.value]) extras.push(rlLibraryExtras[fields.rl.value]);
            const parts = ["uv", "run"];
            if (extras.length) parts.push("--extra", extras.join(","));
            const supportsRl = task.rl.length > 0;
            parts.push("isaaclab", supportsRl ? state.mode : "zero_agent");
            if (supportsRl && fields.rl.value) parts.push("--rl_library", fields.rl.value);
            parts.push("--task", state.task);
            const algorithm = task.defaultAlgorithms[fields.rl.value];
            if (algorithm) parts.push("--algorithm", algorithm);
            for (const selector of selectors) {
                if (fields[selector].value) parts.push(`${selector}=${fields[selector].value}`);
            }
            if (state.mode === "train" && task.trainingCheckpointLibraries.includes(fields.rl.value)) {
                parts.push("--checkpoint", "/path/to/teacher/model.pt");
            } else if (supportsRl && fields.checkpoint.checked) {
                parts.push("--checkpoint", "pretrained");
            }
            return parts.join(" ");
        };
        const updateSelection = () => {
            fields.task.value = state.task;
            updateTaskControls();
            commandOutput.textContent = currentCommand();
        };
        const renderTasks = () => {
            const query = taskSearch.value.trim().toLowerCase();
            const category = taskCategory.value;
            const visibleGroups = [...groupTasks(tasksForScope()).values()]
                .map((variants) => variants.filter((task) => (
                    (!query || [task.task, ...task.physics, ...task.renderer, ...task.rl]
                        .some((value) => value.toLowerCase().includes(query)))
                    && (category === "all" || categoryFor(task.task) === category)
                )))
                .filter((variants) => variants.length);
            taskList.replaceChildren(...visibleGroups.map((variants) => {
                const card = document.createElement("div");
                card.className = "environment-task-card";
                const select = document.createElement("button");
                select.type = "button";
                select.className = "environment-task-card-select";
                select.textContent = variants[0].task;
                select.addEventListener("click", () => {
                    state.task = variants[0].task;
                    updateSelection();
                });
                const variantRow = document.createElement("div");
                variantRow.className = "environment-task-variants";
                for (const task of variants) {
                    const button = document.createElement("button");
                    button.type = "button";
                    button.textContent = variantLabels[variantOf(task.task)];
                    button.addEventListener("click", () => {
                        state.task = task.task;
                        updateSelection();
                    });
                    variantRow.append(button);
                }
                card.append(select, variantRow);
                return card;
            }));
            const count = visibleGroups.reduce((total, variants) => total + variants.length, 0);
            taskCount.textContent = `${count} ${count === 1 ? "task" : "tasks"}`;
            taskEmpty.hidden = count !== 0;
            taskList.hidden = count === 0;
        };

        fields.task.addEventListener("change", () => {
            state.task = fields.task.value;
            updateSelection();
        });
        for (const selector of selectors) {
            fields[selector].addEventListener("change", () => {
                settleSelectors(selector);
                commandOutput.textContent = currentCommand();
            });
        }
        for (const button of modeButtons) {
            button.addEventListener("click", () => {
                state.mode = button.dataset.commandMode;
                commandOutput.textContent = currentCommand();
            });
        }
        for (const button of scopeButtons) {
            button.disabled = tasksForScope(button.dataset.taskScope).length === 0;
            button.addEventListener("click", () => {
                const scopedTasks = tasksForScope(button.dataset.taskScope);
                if (!scopedTasks.length) return;
                state.scope = button.dataset.taskScope;
                const keepsTask = scopedTasks.some((task) => task.task === state.task);
                if (!keepsTask) state.task = scopedTasks[0].task;
                fields.task.replaceChildren(...scopedTasks.map((task) => new Option(task.task, task.task)));
                renderTasks();
                if (!keepsTask) updateSelection();
            });
        }
        copyButton.addEventListener("click", async () => {
            await navigator.clipboard.writeText(currentCommand());
            copyStatus.textContent = "Copied";
        });
        taskSearch.addEventListener("input", renderTasks);
        taskCategory.addEventListener("change", renderTasks);

        const scopedTasks = tasksForScope();
        fields.task.replaceChildren(...scopedTasks.map((task) => new Option(task.task, task.task)));
        if (!scopedTasks.some((task) => task.task === state.task)) state.task = scopedTasks[0].task;
        renderTasks();
        updateSelection();
    };

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initializeEnvironmentBrowser, {once: true});
    } else {
        initializeEnvironmentBrowser();
    }
})();
