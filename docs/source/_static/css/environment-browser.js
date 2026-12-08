/*
 * Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

(() => {
    "use strict";

    const sourceCommit = "b993844a3eafdaa5aa226f1f6dfa58cd28c55b52";
    const releaseBase = "3d5c914fee17f6baf428edaebd26eaf0df3b6861";
    const repositoryUrl = "https://raw.githubusercontent.com/isaac-sim/IsaacLab";
    const filePath = "docs/source/_static/css/environment-browser.js";

    const extractTaskRows = (source) => {
        const startMarker = "// START-AUTO-GENERATED: environment-browser-task-rows";
        const endMarker = "// END-AUTO-GENERATED: environment-browser-task-rows";
        const start = source.indexOf(startMarker);
        const end = source.indexOf(endMarker, start);
        const declaration = source.indexOf("const taskRows =", start);
        const arrayStart = source.indexOf("[", declaration);
        const arrayEnd = source.lastIndexOf("];", end) + 1;
        return Function(`"use strict"; return (${source.slice(arrayStart, arrayEnd)});`)();
    };

    const replaceTaskRows = (source, taskRows) => {
        const startMarker = "// START-AUTO-GENERATED: environment-browser-task-rows";
        const endMarker = "// END-AUTO-GENERATED: environment-browser-task-rows";
        const start = source.indexOf(startMarker);
        const end = source.indexOf(endMarker, start);
        const declaration = source.indexOf("const taskRows =", start);
        const arrayStart = source.indexOf("[", declaration);
        const arrayEnd = source.lastIndexOf("];", end) + 1;
        return `${source.slice(0, arrayStart)}${JSON.stringify(taskRows)}${source.slice(arrayEnd)}`;
    };

    const splitValues = (value) => value ? value.split(",") : [];
    const selectors = ["physics", "renderer", "presets"];
    const runKey = (physics, renderer, presets) => [physics, renderer, presets].join("|");
    const backendExtras = new Set(["isaacsim", "optix", "ovphysx", "ovrtx"]);

    const extrasFor = (sourceExtras, physics, renderer, requiredExtras) => {
        const sourcePhysics = physics === "isaacsim_physx" ? "" : physics;
        const sourceRenderer = renderer === "isaacsim_rtx" ? "" : renderer;
        const exactKey = runKey(physics, renderer, "");
        const fallbackKey = runKey(sourcePhysics, sourceRenderer, "");
        const extras = [...(sourceExtras[exactKey] || sourceExtras[fallbackKey] || splitValues(requiredExtras))]
            .filter((extra) => !backendExtras.has(extra));
        if (physics === "isaacsim_physx" || renderer === "isaacsim_rtx") {
            extras.push("isaacsim");
        }
        if (physics === "ovphysx") {
            extras.push("ovphysx");
        }
        if (renderer === "ovrtx") {
            extras.push("ovrtx");
        }
        if (renderer === "newton_optix") {
            extras.push("optix");
        }
        return [...new Set(extras)];
    };

    const mergeRows = (sourceRows, releaseRows) => {
        const sourceByTask = new Map(sourceRows.map((row) => [row[0], row]));
        return releaseRows.map((releaseRow) => {
            const sourceRow = sourceByTask.get(releaseRow[0]);
            const sourceExtras = sourceRow?.[9] || {};
            const requiredExtras = releaseRow[9] || "";
            const launchableRuns = releaseRow[11] || ["||"];
            const runExtras = {};
            for (const key of launchableRuns) {
                const [physics, renderer, presets] = key.split("|");
                const exactExtras = sourceExtras[key];
                runExtras[key] = exactExtras
                    ? [...exactExtras]
                    : extrasFor(sourceExtras, physics, renderer, requiredExtras);
            }
            return [
                ...releaseRow.slice(0, 9),
                runExtras,
                releaseRow[10] ?? null,
                releaseRow[12] || [],
            ];
        });
    };

    const preserveReleaseUi = (source) => source
        .replace(
            '["physics", [\n            ["newton_kamino",',
            '["physics", [\n            ["isaacsim_physx", "physx", "Isaac Sim PhysX"],\n            ["newton_kamino",',
        )
        .replace(
            '["renderer", [\n            ["newton_optix",',
            '["renderer", [\n            ["isaacsim_rtx", "rtx", "Isaac Sim RTX"],\n            ["newton_optix",',
        )
        .replace(
            'populateSelect(fields.physics, physics, [fields.physics.value, "newton_mjwarp", "ovphysx", "newton_kamino"]);\n        const preferredRenderer = fields.physics.value === "ovphysx" ? "ovrtx" : "newton_warp";',
            'populateSelect(fields.physics, physics, [fields.physics.value, "newton_mjwarp", "isaacsim_physx", "ovphysx", "newton_kamino"]);\n        const preferredRenderer = fields.physics.value.startsWith("newton") ? "newton_warp" : "isaacsim_rtx";',
        );

    Promise.all([
        fetch(`${repositoryUrl}/${sourceCommit}/${filePath}`).then((response) => response.text()),
        fetch(`${repositoryUrl}/${releaseBase}/${filePath}`).then((response) => response.text()),
    ]).then(([source, release]) => {
        const mergedRows = mergeRows(extractTaskRows(source), extractTaskRows(release));
        Function(preserveReleaseUi(replaceTaskRows(source, mergedRows)))();
    }).catch((error) => {
        console.error("Unable to initialize the environment browser", error);
    });
})();
