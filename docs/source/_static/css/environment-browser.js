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
        const taskRows = [
            ["Isaac-Ant-Direct", "rl_games,rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/ant.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Ant", "rl_games,rsl_rl,skrl,sb3", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/ant.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Ant-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/ant.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "Isaac-Ant", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Cartpole-Direct", "rl_games,rsl_rl,skrl,sb3,torchrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/cartpole.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Cartpole", "rl_games,rsl_rl,skrl,sb3,torchrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/cartpole.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Cartpole-Camera-Direct", "rl_games,rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "newton_optix,newton_warp,ovrtx", "albedo,depth,rgb,semantic_segmentation,simple_shading_constant_diffuse,simple_shading_diffuse_mdl,simple_shading_full_mdl", "environments/previews/classic/cartpole.jpg", {"*": ["rgb"], "rl_games": ["depth"]}, {}, {"newton_kamino|newton_optix|": ["optix"], "newton_kamino|newton_optix|albedo": ["optix"], "newton_kamino|newton_optix|depth": ["optix"], "newton_kamino|newton_optix|rgb": ["optix"], "newton_kamino|newton_optix|semantic_segmentation": ["optix"], "newton_kamino|newton_warp|": [], "newton_kamino|newton_warp|albedo": [], "newton_kamino|newton_warp|depth": [], "newton_kamino|newton_warp|rgb": [], "newton_kamino|newton_warp|semantic_segmentation": [], "newton_kamino|ovrtx|": ["ovrtx"], "newton_kamino|ovrtx|albedo": ["ovrtx"], "newton_kamino|ovrtx|depth": ["ovrtx"], "newton_kamino|ovrtx|rgb": ["ovrtx"], "newton_kamino|ovrtx|semantic_segmentation": ["ovrtx"], "newton_kamino|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "newton_kamino|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "newton_kamino|ovrtx|simple_shading_full_mdl": ["ovrtx"], "newton_kamino||": [], "newton_kamino||albedo": [], "newton_kamino||depth": [], "newton_kamino||rgb": [], "newton_kamino||semantic_segmentation": [], "newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_optix|albedo": ["optix"], "newton_mjwarp|newton_optix|depth": ["optix"], "newton_mjwarp|newton_optix|rgb": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|newton_warp|albedo": [], "newton_mjwarp|newton_warp|depth": [], "newton_mjwarp|newton_warp|rgb": [], "newton_mjwarp|newton_warp|semantic_segmentation": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp|ovrtx|albedo": ["ovrtx"], "newton_mjwarp|ovrtx|depth": ["ovrtx"], "newton_mjwarp|ovrtx|rgb": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl": ["ovrtx"], "newton_mjwarp||": [], "newton_mjwarp||albedo": [], "newton_mjwarp||depth": [], "newton_mjwarp||rgb": [], "newton_mjwarp||semantic_segmentation": [], "newton_steel|newton_optix|": ["optix"], "newton_steel|newton_optix|albedo": ["optix"], "newton_steel|newton_optix|depth": ["optix"], "newton_steel|newton_optix|rgb": ["optix"], "newton_steel|newton_optix|semantic_segmentation": ["optix"], "newton_steel|newton_warp|": [], "newton_steel|newton_warp|albedo": [], "newton_steel|newton_warp|depth": [], "newton_steel|newton_warp|rgb": [], "newton_steel|newton_warp|semantic_segmentation": [], "newton_steel|ovrtx|": ["ovrtx"], "newton_steel|ovrtx|albedo": ["ovrtx"], "newton_steel|ovrtx|depth": ["ovrtx"], "newton_steel|ovrtx|rgb": ["ovrtx"], "newton_steel|ovrtx|semantic_segmentation": ["ovrtx"], "newton_steel|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "newton_steel|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "newton_steel|ovrtx|simple_shading_full_mdl": ["ovrtx"], "newton_steel||": [], "newton_steel||albedo": [], "newton_steel||depth": [], "newton_steel||rgb": [], "newton_steel||semantic_segmentation": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo": ["optix", "ovphysx"], "ovphysx|newton_optix|depth": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|newton_warp|albedo": ["ovphysx"], "ovphysx|newton_warp|depth": ["ovphysx"], "ovphysx|newton_warp|rgb": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|depth": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "ovphysx||albedo": ["ovphysx"], "ovphysx||depth": ["ovphysx"], "ovphysx||rgb": ["ovphysx"], "ovphysx||semantic_segmentation": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_optix|albedo": ["optix"], "|newton_optix|depth": ["optix"], "|newton_optix|rgb": ["optix"], "|newton_optix|semantic_segmentation": ["optix"], "|newton_warp|": [], "|newton_warp|albedo": [], "|newton_warp|depth": [], "|newton_warp|rgb": [], "|newton_warp|semantic_segmentation": [], "|ovrtx|": ["ovrtx"], "|ovrtx|albedo": ["ovrtx"], "|ovrtx|depth": ["ovrtx"], "|ovrtx|rgb": ["ovrtx"], "|ovrtx|semantic_segmentation": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "|ovrtx|simple_shading_full_mdl": ["ovrtx"], "||": [], "||albedo": [], "||depth": [], "||rgb": [], "||semantic_segmentation": []}, [], "", [[["||", "||albedo", "||depth", "||rgb", "||semantic_segmentation", "|newton_warp|", "|newton_warp|albedo", "|newton_warp|depth", "|newton_warp|rgb", "|newton_warp|semantic_segmentation", "newton_kamino||", "newton_kamino||albedo", "newton_kamino||depth", "newton_kamino||rgb", "newton_kamino||semantic_segmentation", "newton_kamino|newton_warp|", "newton_kamino|newton_warp|albedo", "newton_kamino|newton_warp|depth", "newton_kamino|newton_warp|rgb", "newton_kamino|newton_warp|semantic_segmentation", "newton_mjwarp||", "newton_mjwarp||albedo", "newton_mjwarp||depth", "newton_mjwarp||rgb", "newton_mjwarp||semantic_segmentation", "newton_mjwarp|newton_warp|", "newton_mjwarp|newton_warp|albedo", "newton_mjwarp|newton_warp|depth", "newton_mjwarp|newton_warp|rgb", "newton_mjwarp|newton_warp|semantic_segmentation", "newton_steel||", "newton_steel||albedo", "newton_steel||depth", "newton_steel||rgb", "newton_steel||semantic_segmentation", "newton_steel|newton_warp|", "newton_steel|newton_warp|albedo", "newton_steel|newton_warp|depth", "newton_steel|newton_warp|rgb", "newton_steel|newton_warp|semantic_segmentation"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "|newton_optix|albedo", "|newton_optix|depth", "|newton_optix|rgb", "|newton_optix|semantic_segmentation", "newton_kamino|newton_optix|", "newton_kamino|newton_optix|albedo", "newton_kamino|newton_optix|depth", "newton_kamino|newton_optix|rgb", "newton_kamino|newton_optix|semantic_segmentation", "newton_mjwarp|newton_optix|", "newton_mjwarp|newton_optix|albedo", "newton_mjwarp|newton_optix|depth", "newton_mjwarp|newton_optix|rgb", "newton_mjwarp|newton_optix|semantic_segmentation", "newton_steel|newton_optix|", "newton_steel|newton_optix|albedo", "newton_steel|newton_optix|depth", "newton_steel|newton_optix|rgb", "newton_steel|newton_optix|semantic_segmentation"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "|ovrtx|albedo", "|ovrtx|depth", "|ovrtx|rgb", "|ovrtx|semantic_segmentation", "|ovrtx|simple_shading_constant_diffuse", "|ovrtx|simple_shading_diffuse_mdl", "|ovrtx|simple_shading_full_mdl", "newton_kamino|ovrtx|", "newton_kamino|ovrtx|albedo", "newton_kamino|ovrtx|depth", "newton_kamino|ovrtx|rgb", "newton_kamino|ovrtx|semantic_segmentation", "newton_kamino|ovrtx|simple_shading_constant_diffuse", "newton_kamino|ovrtx|simple_shading_diffuse_mdl", "newton_kamino|ovrtx|simple_shading_full_mdl", "newton_mjwarp|ovrtx|", "newton_mjwarp|ovrtx|albedo", "newton_mjwarp|ovrtx|depth", "newton_mjwarp|ovrtx|rgb", "newton_mjwarp|ovrtx|semantic_segmentation", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl", "newton_mjwarp|ovrtx|simple_shading_full_mdl", "newton_steel|ovrtx|", "newton_steel|ovrtx|albedo", "newton_steel|ovrtx|depth", "newton_steel|ovrtx|rgb", "newton_steel|ovrtx|semantic_segmentation", "newton_steel|ovrtx|simple_shading_constant_diffuse", "newton_steel|ovrtx|simple_shading_diffuse_mdl", "newton_steel|ovrtx|simple_shading_full_mdl"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx||albedo", "ovphysx||depth", "ovphysx||rgb", "ovphysx||semantic_segmentation", "ovphysx|newton_warp|", "ovphysx|newton_warp|albedo", "ovphysx|newton_warp|depth", "ovphysx|newton_warp|rgb", "ovphysx|newton_warp|semantic_segmentation"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|", "ovphysx|newton_optix|albedo", "ovphysx|newton_optix|depth", "ovphysx|newton_optix|rgb", "ovphysx|newton_optix|semantic_segmentation"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|", "ovphysx|ovrtx|albedo", "ovphysx|ovrtx|depth", "ovphysx|ovrtx|rgb", "ovphysx|ovrtx|semantic_segmentation", "ovphysx|ovrtx|simple_shading_constant_diffuse", "ovphysx|ovrtx|simple_shading_diffuse_mdl", "ovphysx|ovrtx|simple_shading_full_mdl"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Cartpole-Camera", "rl_games,rsl_rl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "newton_optix,newton_warp,ovrtx", "albedo,depth,resnet18,rgb,semantic_segmentation,simple_shading_constant_diffuse,simple_shading_diffuse_mdl,simple_shading_full_mdl,theia_tiny", "environments/previews/classic/cartpole.jpg", {"*": ["rgb"], "rsl_rl": ["resnet18", "theia_tiny"]}, {}, {"newton_kamino|newton_optix|": ["optix"], "newton_kamino|newton_optix|albedo": ["optix"], "newton_kamino|newton_optix|depth": ["optix"], "newton_kamino|newton_optix|resnet18": ["optix"], "newton_kamino|newton_optix|rgb": ["optix"], "newton_kamino|newton_optix|semantic_segmentation": ["optix"], "newton_kamino|newton_optix|theia_tiny": ["optix"], "newton_kamino|newton_warp|": [], "newton_kamino|newton_warp|albedo": [], "newton_kamino|newton_warp|depth": [], "newton_kamino|newton_warp|resnet18": [], "newton_kamino|newton_warp|rgb": [], "newton_kamino|newton_warp|semantic_segmentation": [], "newton_kamino|newton_warp|theia_tiny": [], "newton_kamino|ovrtx|": ["ovrtx"], "newton_kamino|ovrtx|albedo": ["ovrtx"], "newton_kamino|ovrtx|depth": ["ovrtx"], "newton_kamino|ovrtx|resnet18": ["ovrtx"], "newton_kamino|ovrtx|rgb": ["ovrtx"], "newton_kamino|ovrtx|semantic_segmentation": ["ovrtx"], "newton_kamino|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "newton_kamino|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "newton_kamino|ovrtx|simple_shading_full_mdl": ["ovrtx"], "newton_kamino|ovrtx|theia_tiny": ["ovrtx"], "newton_kamino||": [], "newton_kamino||albedo": [], "newton_kamino||depth": [], "newton_kamino||resnet18": [], "newton_kamino||rgb": [], "newton_kamino||semantic_segmentation": [], "newton_kamino||theia_tiny": [], "newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_optix|albedo": ["optix"], "newton_mjwarp|newton_optix|depth": ["optix"], "newton_mjwarp|newton_optix|resnet18": ["optix"], "newton_mjwarp|newton_optix|rgb": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation": ["optix"], "newton_mjwarp|newton_optix|theia_tiny": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|newton_warp|albedo": [], "newton_mjwarp|newton_warp|depth": [], "newton_mjwarp|newton_warp|resnet18": [], "newton_mjwarp|newton_warp|rgb": [], "newton_mjwarp|newton_warp|semantic_segmentation": [], "newton_mjwarp|newton_warp|theia_tiny": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp|ovrtx|albedo": ["ovrtx"], "newton_mjwarp|ovrtx|depth": ["ovrtx"], "newton_mjwarp|ovrtx|resnet18": ["ovrtx"], "newton_mjwarp|ovrtx|rgb": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl": ["ovrtx"], "newton_mjwarp|ovrtx|theia_tiny": ["ovrtx"], "newton_mjwarp||": [], "newton_mjwarp||albedo": [], "newton_mjwarp||depth": [], "newton_mjwarp||resnet18": [], "newton_mjwarp||rgb": [], "newton_mjwarp||semantic_segmentation": [], "newton_mjwarp||theia_tiny": [], "newton_steel|newton_optix|": ["optix"], "newton_steel|newton_optix|albedo": ["optix"], "newton_steel|newton_optix|depth": ["optix"], "newton_steel|newton_optix|resnet18": ["optix"], "newton_steel|newton_optix|rgb": ["optix"], "newton_steel|newton_optix|semantic_segmentation": ["optix"], "newton_steel|newton_optix|theia_tiny": ["optix"], "newton_steel|newton_warp|": [], "newton_steel|newton_warp|albedo": [], "newton_steel|newton_warp|depth": [], "newton_steel|newton_warp|resnet18": [], "newton_steel|newton_warp|rgb": [], "newton_steel|newton_warp|semantic_segmentation": [], "newton_steel|newton_warp|theia_tiny": [], "newton_steel|ovrtx|": ["ovrtx"], "newton_steel|ovrtx|albedo": ["ovrtx"], "newton_steel|ovrtx|depth": ["ovrtx"], "newton_steel|ovrtx|resnet18": ["ovrtx"], "newton_steel|ovrtx|rgb": ["ovrtx"], "newton_steel|ovrtx|semantic_segmentation": ["ovrtx"], "newton_steel|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "newton_steel|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "newton_steel|ovrtx|simple_shading_full_mdl": ["ovrtx"], "newton_steel|ovrtx|theia_tiny": ["ovrtx"], "newton_steel||": [], "newton_steel||albedo": [], "newton_steel||depth": [], "newton_steel||resnet18": [], "newton_steel||rgb": [], "newton_steel||semantic_segmentation": [], "newton_steel||theia_tiny": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo": ["optix", "ovphysx"], "ovphysx|newton_optix|depth": ["optix", "ovphysx"], "ovphysx|newton_optix|resnet18": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation": ["optix", "ovphysx"], "ovphysx|newton_optix|theia_tiny": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|newton_warp|albedo": ["ovphysx"], "ovphysx|newton_warp|depth": ["ovphysx"], "ovphysx|newton_warp|resnet18": ["ovphysx"], "ovphysx|newton_warp|rgb": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation": ["ovphysx"], "ovphysx|newton_warp|theia_tiny": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|depth": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|resnet18": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|theia_tiny": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "ovphysx||albedo": ["ovphysx"], "ovphysx||depth": ["ovphysx"], "ovphysx||resnet18": ["ovphysx"], "ovphysx||rgb": ["ovphysx"], "ovphysx||semantic_segmentation": ["ovphysx"], "ovphysx||theia_tiny": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_optix|albedo": ["optix"], "|newton_optix|depth": ["optix"], "|newton_optix|resnet18": ["optix"], "|newton_optix|rgb": ["optix"], "|newton_optix|semantic_segmentation": ["optix"], "|newton_optix|theia_tiny": ["optix"], "|newton_warp|": [], "|newton_warp|albedo": [], "|newton_warp|depth": [], "|newton_warp|resnet18": [], "|newton_warp|rgb": [], "|newton_warp|semantic_segmentation": [], "|newton_warp|theia_tiny": [], "|ovrtx|": ["ovrtx"], "|ovrtx|albedo": ["ovrtx"], "|ovrtx|depth": ["ovrtx"], "|ovrtx|resnet18": ["ovrtx"], "|ovrtx|rgb": ["ovrtx"], "|ovrtx|semantic_segmentation": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "|ovrtx|simple_shading_full_mdl": ["ovrtx"], "|ovrtx|theia_tiny": ["ovrtx"], "||": [], "||albedo": [], "||depth": [], "||resnet18": [], "||rgb": [], "||semantic_segmentation": [], "||theia_tiny": []}, [], "", [[["||", "||albedo", "||depth", "||resnet18", "||rgb", "||semantic_segmentation", "||theia_tiny", "|newton_warp|", "|newton_warp|albedo", "|newton_warp|depth", "|newton_warp|resnet18", "|newton_warp|rgb", "|newton_warp|semantic_segmentation", "|newton_warp|theia_tiny", "newton_kamino||", "newton_kamino||albedo", "newton_kamino||depth", "newton_kamino||resnet18", "newton_kamino||rgb", "newton_kamino||semantic_segmentation", "newton_kamino||theia_tiny", "newton_kamino|newton_warp|", "newton_kamino|newton_warp|albedo", "newton_kamino|newton_warp|depth", "newton_kamino|newton_warp|resnet18", "newton_kamino|newton_warp|rgb", "newton_kamino|newton_warp|semantic_segmentation", "newton_kamino|newton_warp|theia_tiny", "newton_mjwarp||", "newton_mjwarp||albedo", "newton_mjwarp||depth", "newton_mjwarp||resnet18", "newton_mjwarp||rgb", "newton_mjwarp||semantic_segmentation", "newton_mjwarp||theia_tiny", "newton_mjwarp|newton_warp|", "newton_mjwarp|newton_warp|albedo", "newton_mjwarp|newton_warp|depth", "newton_mjwarp|newton_warp|resnet18", "newton_mjwarp|newton_warp|rgb", "newton_mjwarp|newton_warp|semantic_segmentation", "newton_mjwarp|newton_warp|theia_tiny", "newton_steel||", "newton_steel||albedo", "newton_steel||depth", "newton_steel||resnet18", "newton_steel||rgb", "newton_steel||semantic_segmentation", "newton_steel||theia_tiny", "newton_steel|newton_warp|", "newton_steel|newton_warp|albedo", "newton_steel|newton_warp|depth", "newton_steel|newton_warp|resnet18", "newton_steel|newton_warp|rgb", "newton_steel|newton_warp|semantic_segmentation", "newton_steel|newton_warp|theia_tiny"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "|newton_optix|albedo", "|newton_optix|depth", "|newton_optix|resnet18", "|newton_optix|rgb", "|newton_optix|semantic_segmentation", "|newton_optix|theia_tiny", "newton_kamino|newton_optix|", "newton_kamino|newton_optix|albedo", "newton_kamino|newton_optix|depth", "newton_kamino|newton_optix|resnet18", "newton_kamino|newton_optix|rgb", "newton_kamino|newton_optix|semantic_segmentation", "newton_kamino|newton_optix|theia_tiny", "newton_mjwarp|newton_optix|", "newton_mjwarp|newton_optix|albedo", "newton_mjwarp|newton_optix|depth", "newton_mjwarp|newton_optix|resnet18", "newton_mjwarp|newton_optix|rgb", "newton_mjwarp|newton_optix|semantic_segmentation", "newton_mjwarp|newton_optix|theia_tiny", "newton_steel|newton_optix|", "newton_steel|newton_optix|albedo", "newton_steel|newton_optix|depth", "newton_steel|newton_optix|resnet18", "newton_steel|newton_optix|rgb", "newton_steel|newton_optix|semantic_segmentation", "newton_steel|newton_optix|theia_tiny"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "|ovrtx|albedo", "|ovrtx|depth", "|ovrtx|resnet18", "|ovrtx|rgb", "|ovrtx|semantic_segmentation", "|ovrtx|simple_shading_constant_diffuse", "|ovrtx|simple_shading_diffuse_mdl", "|ovrtx|simple_shading_full_mdl", "|ovrtx|theia_tiny", "newton_kamino|ovrtx|", "newton_kamino|ovrtx|albedo", "newton_kamino|ovrtx|depth", "newton_kamino|ovrtx|resnet18", "newton_kamino|ovrtx|rgb", "newton_kamino|ovrtx|semantic_segmentation", "newton_kamino|ovrtx|simple_shading_constant_diffuse", "newton_kamino|ovrtx|simple_shading_diffuse_mdl", "newton_kamino|ovrtx|simple_shading_full_mdl", "newton_kamino|ovrtx|theia_tiny", "newton_mjwarp|ovrtx|", "newton_mjwarp|ovrtx|albedo", "newton_mjwarp|ovrtx|depth", "newton_mjwarp|ovrtx|resnet18", "newton_mjwarp|ovrtx|rgb", "newton_mjwarp|ovrtx|semantic_segmentation", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl", "newton_mjwarp|ovrtx|simple_shading_full_mdl", "newton_mjwarp|ovrtx|theia_tiny", "newton_steel|ovrtx|", "newton_steel|ovrtx|albedo", "newton_steel|ovrtx|depth", "newton_steel|ovrtx|resnet18", "newton_steel|ovrtx|rgb", "newton_steel|ovrtx|semantic_segmentation", "newton_steel|ovrtx|simple_shading_constant_diffuse", "newton_steel|ovrtx|simple_shading_diffuse_mdl", "newton_steel|ovrtx|simple_shading_full_mdl", "newton_steel|ovrtx|theia_tiny"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx||albedo", "ovphysx||depth", "ovphysx||resnet18", "ovphysx||rgb", "ovphysx||semantic_segmentation", "ovphysx||theia_tiny", "ovphysx|newton_warp|", "ovphysx|newton_warp|albedo", "ovphysx|newton_warp|depth", "ovphysx|newton_warp|resnet18", "ovphysx|newton_warp|rgb", "ovphysx|newton_warp|semantic_segmentation", "ovphysx|newton_warp|theia_tiny"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|", "ovphysx|newton_optix|albedo", "ovphysx|newton_optix|depth", "ovphysx|newton_optix|resnet18", "ovphysx|newton_optix|rgb", "ovphysx|newton_optix|semantic_segmentation", "ovphysx|newton_optix|theia_tiny"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|", "ovphysx|ovrtx|albedo", "ovphysx|ovrtx|depth", "ovphysx|ovrtx|resnet18", "ovphysx|ovrtx|rgb", "ovphysx|ovrtx|semantic_segmentation", "ovphysx|ovrtx|simple_shading_constant_diffuse", "ovphysx|ovrtx|simple_shading_diffuse_mdl", "ovphysx|ovrtx|simple_shading_full_mdl", "ovphysx|ovrtx|theia_tiny"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Cartpole-Camera-MDP2", "rsl_rl", "newton_kamino,newton_mjwarp,ovphysx", "newton_optix,newton_warp,ovrtx", "", "environments/previews/classic/cartpole.jpg", {}, {}, {"newton_kamino|newton_optix|": ["optix"], "newton_kamino|newton_warp|": [], "newton_kamino|ovrtx|": ["ovrtx"], "newton_kamino||": [], "newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp||": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_warp|": [], "|ovrtx|": ["ovrtx"], "||": []}, [], "Isaac-Cartpole-Camera", [[["||", "|newton_warp|", "newton_kamino||", "newton_kamino|newton_warp|", "newton_mjwarp||", "newton_mjwarp|newton_warp|"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "newton_kamino|newton_optix|", "newton_mjwarp|newton_optix|"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "newton_kamino|ovrtx|", "newton_mjwarp|ovrtx|"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Cartpole-MDP2", "rsl_rl", "newton_kamino,newton_mjwarp,ovphysx", "", "", "environment-previews/cartpole.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "Isaac-Cartpole", [[["||", "newton_kamino||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Fourbar-Pole-Swingup", "rsl_rl", "newton_kamino", "", "", "environment-previews/fourbar_pole.jpg", {}, {}, {"newton_kamino||": [], "||": []}, [], "", [[["||", "newton_kamino||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["Isaac-Humanoid-Direct", "rl_games,rsl_rl,skrl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/humanoid.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Humanoid", "rl_games,rsl_rl,skrl,sb3", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/humanoid.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Humanoid-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/humanoid.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "Isaac-Humanoid", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Lift-Cable-Franka", "rsl_rl", "newton_mjwarp_vbd_proxy", "", "ik,joint", "environment-previews/franka_lift_cable.jpg", {"*": ["joint"]}, {}, {"newton_mjwarp_vbd_proxy||": [], "newton_mjwarp_vbd_proxy||ik": [], "newton_mjwarp_vbd_proxy||joint": [], "||": [], "||ik": [], "||joint": []}, [], "", [[["||", "||ik", "||joint", "newton_mjwarp_vbd_proxy||", "newton_mjwarp_vbd_proxy||ik", "newton_mjwarp_vbd_proxy||joint"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["Isaac-Lift-Cable-Franka-Camera", "rsl_rl", "newton_mjwarp_vbd_proxy", "newton_optix,newton_warp,ovrtx", "ik,joint", "environment-previews/franka_lift_cable.jpg", {"*": ["joint"]}, {}, {"newton_mjwarp_vbd_proxy|newton_optix|": ["optix"], "newton_mjwarp_vbd_proxy|newton_optix|ik": ["optix"], "newton_mjwarp_vbd_proxy|newton_optix|joint": ["optix"], "newton_mjwarp_vbd_proxy|newton_warp|": [], "newton_mjwarp_vbd_proxy|newton_warp|ik": [], "newton_mjwarp_vbd_proxy|newton_warp|joint": [], "newton_mjwarp_vbd_proxy|ovrtx|": ["ovrtx"], "newton_mjwarp_vbd_proxy|ovrtx|ik": ["ovrtx"], "newton_mjwarp_vbd_proxy|ovrtx|joint": ["ovrtx"], "newton_mjwarp_vbd_proxy||": [], "newton_mjwarp_vbd_proxy||ik": [], "newton_mjwarp_vbd_proxy||joint": [], "|newton_optix|": ["optix"], "|newton_optix|ik": ["optix"], "|newton_optix|joint": ["optix"], "|newton_warp|": [], "|newton_warp|ik": [], "|newton_warp|joint": [], "|ovrtx|": ["ovrtx"], "|ovrtx|ik": ["ovrtx"], "|ovrtx|joint": ["ovrtx"], "||": [], "||ik": [], "||joint": []}, [], "", [[["||", "||ik", "||joint", "|newton_warp|", "|newton_warp|ik", "|newton_warp|joint", "newton_mjwarp_vbd_proxy||", "newton_mjwarp_vbd_proxy||ik", "newton_mjwarp_vbd_proxy||joint", "newton_mjwarp_vbd_proxy|newton_warp|", "newton_mjwarp_vbd_proxy|newton_warp|ik", "newton_mjwarp_vbd_proxy|newton_warp|joint"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "|newton_optix|ik", "|newton_optix|joint", "newton_mjwarp_vbd_proxy|newton_optix|", "newton_mjwarp_vbd_proxy|newton_optix|ik", "newton_mjwarp_vbd_proxy|newton_optix|joint"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "|ovrtx|ik", "|ovrtx|joint", "newton_mjwarp_vbd_proxy|ovrtx|", "newton_mjwarp_vbd_proxy|ovrtx|ik", "newton_mjwarp_vbd_proxy|ovrtx|joint"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}]]],
            ["Isaac-Lift-Cloth-Franka", "rsl_rl", "newton_mjwarp_vbd_proxy,ovphysx", "", "ik,joint", "environment-previews/franka_lift_cloth.jpg", {"*": ["joint"]}, {}, {"newton_mjwarp_vbd_proxy||": [], "newton_mjwarp_vbd_proxy||ik": [], "newton_mjwarp_vbd_proxy||joint": [], "ovphysx||": ["ovphysx"], "ovphysx||ik": ["ovphysx"], "ovphysx||joint": ["ovphysx"], "||": [], "||ik": [], "||joint": []}, [], "", [[["||", "||ik", "||joint", "newton_mjwarp_vbd_proxy||", "newton_mjwarp_vbd_proxy||ik", "newton_mjwarp_vbd_proxy||joint"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||ik", "ovphysx||joint"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Lift-Cloth-Franka-Camera", "rsl_rl", "newton_mjwarp_vbd_proxy,ovphysx", "newton_warp,ovrtx", "ik,joint", "environment-previews/franka_lift_cloth.jpg", {"*": ["joint"]}, {}, {"newton_mjwarp_vbd_proxy|newton_warp|": [], "newton_mjwarp_vbd_proxy|newton_warp|ik": [], "newton_mjwarp_vbd_proxy|newton_warp|joint": [], "newton_mjwarp_vbd_proxy|ovrtx|": ["ovrtx"], "newton_mjwarp_vbd_proxy|ovrtx|ik": ["ovrtx"], "newton_mjwarp_vbd_proxy|ovrtx|joint": ["ovrtx"], "newton_mjwarp_vbd_proxy||": [], "newton_mjwarp_vbd_proxy||ik": [], "newton_mjwarp_vbd_proxy||joint": [], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|newton_warp|ik": ["ovphysx"], "ovphysx|newton_warp|joint": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|ik": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|joint": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "ovphysx||ik": ["ovphysx"], "ovphysx||joint": ["ovphysx"], "|newton_warp|": [], "|newton_warp|ik": [], "|newton_warp|joint": [], "|ovrtx|": ["ovrtx"], "|ovrtx|ik": ["ovrtx"], "|ovrtx|joint": ["ovrtx"], "||": [], "||ik": [], "||joint": []}, [], "", [[["||", "||ik", "||joint", "|newton_warp|", "|newton_warp|ik", "|newton_warp|joint", "newton_mjwarp_vbd_proxy||", "newton_mjwarp_vbd_proxy||ik", "newton_mjwarp_vbd_proxy||joint", "newton_mjwarp_vbd_proxy|newton_warp|", "newton_mjwarp_vbd_proxy|newton_warp|ik", "newton_mjwarp_vbd_proxy|newton_warp|joint"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|ovrtx|", "|ovrtx|ik", "|ovrtx|joint", "newton_mjwarp_vbd_proxy|ovrtx|", "newton_mjwarp_vbd_proxy|ovrtx|ik", "newton_mjwarp_vbd_proxy|ovrtx|joint"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx||ik", "ovphysx||joint", "ovphysx|newton_warp|", "ovphysx|newton_warp|ik", "ovphysx|newton_warp|joint"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|ovrtx|", "ovphysx|ovrtx|ik", "ovphysx|ovrtx|joint"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Lift-Franka", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "cube,minimal,shapes", "environment-previews/franka_lift.jpg", {"*": ["shapes"]}, {}, {"newton_mjwarp||": [], "newton_mjwarp||cube": [], "newton_mjwarp||minimal": [], "newton_mjwarp||shapes": [], "newton_steel||": [], "newton_steel||cube": [], "newton_steel||minimal": [], "newton_steel||shapes": [], "ovphysx||": ["ovphysx"], "ovphysx||cube": ["ovphysx"], "ovphysx||minimal": ["ovphysx"], "ovphysx||shapes": ["ovphysx"], "||": [], "||cube": [], "||minimal": [], "||shapes": []}, [], "", [[["||", "||cube", "||minimal", "||shapes", "newton_mjwarp||", "newton_mjwarp||cube", "newton_mjwarp||minimal", "newton_mjwarp||shapes", "newton_steel||", "newton_steel||cube", "newton_steel||minimal", "newton_steel||shapes"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||cube", "ovphysx||minimal", "ovphysx||shapes"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Lift-Franka-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/franka_lift.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Lift-KukaAllegro", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "cube,shapes,simready", "environment-previews/kuka_allegro_lift.jpg", {"*": ["shapes"]}, {}, {"newton_mjwarp||": [], "newton_mjwarp||cube": [], "newton_mjwarp||shapes": [], "newton_mjwarp||simready": [], "newton_steel||": [], "newton_steel||cube": [], "newton_steel||shapes": [], "newton_steel||simready": [], "ovphysx||": ["ovphysx"], "ovphysx||cube": ["ovphysx"], "ovphysx||shapes": ["ovphysx"], "ovphysx||simready": ["ovphysx"], "||": [], "||cube": [], "||shapes": [], "||simready": []}, [], "", [[["||", "||cube", "||shapes", "||simready", "newton_mjwarp||", "newton_mjwarp||cube", "newton_mjwarp||shapes", "newton_mjwarp||simready", "newton_steel||", "newton_steel||cube", "newton_steel||shapes", "newton_steel||simready"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||cube", "ovphysx||shapes", "ovphysx||simready"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Lift-KukaAllegro-Camera", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "newton_optix,newton_warp,ovrtx", "albedo128,albedo256,albedo64,cube,depth128,depth256,depth64,duo_camera,raycaster_depth128,raycaster_depth256,raycaster_depth64,rgb128,rgb256,rgb64,semantic_segmentation128,semantic_segmentation256,semantic_segmentation64,shapes,simple_shading_constant_diffuse128,simple_shading_constant_diffuse256,simple_shading_constant_diffuse64,simple_shading_diffuse_mdl128,simple_shading_diffuse_mdl256,simple_shading_diffuse_mdl64,simple_shading_full_mdl128,simple_shading_full_mdl256,simple_shading_full_mdl64,simready,single_camera", "environment-previews/kuka_allegro_lift.jpg", {"*": ["rgb64", "shapes", "single_camera"]}, {}, {"newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_optix|albedo128": ["optix"], "newton_mjwarp|newton_optix|albedo256": ["optix"], "newton_mjwarp|newton_optix|albedo64": ["optix"], "newton_mjwarp|newton_optix|cube": ["optix"], "newton_mjwarp|newton_optix|depth128": ["optix"], "newton_mjwarp|newton_optix|depth256": ["optix"], "newton_mjwarp|newton_optix|depth64": ["optix"], "newton_mjwarp|newton_optix|duo_camera": ["optix"], "newton_mjwarp|newton_optix|rgb128": ["optix"], "newton_mjwarp|newton_optix|rgb256": ["optix"], "newton_mjwarp|newton_optix|rgb64": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation128": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation256": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation64": ["optix"], "newton_mjwarp|newton_optix|shapes": ["optix"], "newton_mjwarp|newton_optix|simready": ["optix"], "newton_mjwarp|newton_optix|single_camera": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|newton_warp|albedo128": [], "newton_mjwarp|newton_warp|albedo256": [], "newton_mjwarp|newton_warp|albedo64": [], "newton_mjwarp|newton_warp|cube": [], "newton_mjwarp|newton_warp|depth128": [], "newton_mjwarp|newton_warp|depth256": [], "newton_mjwarp|newton_warp|depth64": [], "newton_mjwarp|newton_warp|duo_camera": [], "newton_mjwarp|newton_warp|rgb128": [], "newton_mjwarp|newton_warp|rgb256": [], "newton_mjwarp|newton_warp|rgb64": [], "newton_mjwarp|newton_warp|semantic_segmentation128": [], "newton_mjwarp|newton_warp|semantic_segmentation256": [], "newton_mjwarp|newton_warp|semantic_segmentation64": [], "newton_mjwarp|newton_warp|shapes": [], "newton_mjwarp|newton_warp|simready": [], "newton_mjwarp|newton_warp|single_camera": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp|ovrtx|albedo128": ["ovrtx"], "newton_mjwarp|ovrtx|albedo256": ["ovrtx"], "newton_mjwarp|ovrtx|albedo64": ["ovrtx"], "newton_mjwarp|ovrtx|cube": ["ovrtx"], "newton_mjwarp|ovrtx|depth128": ["ovrtx"], "newton_mjwarp|ovrtx|depth256": ["ovrtx"], "newton_mjwarp|ovrtx|depth64": ["ovrtx"], "newton_mjwarp|ovrtx|duo_camera": ["ovrtx"], "newton_mjwarp|ovrtx|rgb128": ["ovrtx"], "newton_mjwarp|ovrtx|rgb256": ["ovrtx"], "newton_mjwarp|ovrtx|rgb64": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation128": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation256": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation64": ["ovrtx"], "newton_mjwarp|ovrtx|shapes": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse128": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse256": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse64": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl128": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl256": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl64": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl128": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl256": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl64": ["ovrtx"], "newton_mjwarp|ovrtx|simready": ["ovrtx"], "newton_mjwarp|ovrtx|single_camera": ["ovrtx"], "newton_mjwarp||": [], "newton_mjwarp||albedo128": [], "newton_mjwarp||albedo256": [], "newton_mjwarp||albedo64": [], "newton_mjwarp||cube": [], "newton_mjwarp||depth128": [], "newton_mjwarp||depth256": [], "newton_mjwarp||depth64": [], "newton_mjwarp||duo_camera": [], "newton_mjwarp||raycaster_depth128": [], "newton_mjwarp||raycaster_depth256": [], "newton_mjwarp||raycaster_depth64": [], "newton_mjwarp||rgb128": [], "newton_mjwarp||rgb256": [], "newton_mjwarp||rgb64": [], "newton_mjwarp||semantic_segmentation128": [], "newton_mjwarp||semantic_segmentation256": [], "newton_mjwarp||semantic_segmentation64": [], "newton_mjwarp||shapes": [], "newton_mjwarp||simready": [], "newton_mjwarp||single_camera": [], "newton_steel|newton_optix|": ["optix"], "newton_steel|newton_optix|albedo128": ["optix"], "newton_steel|newton_optix|albedo256": ["optix"], "newton_steel|newton_optix|albedo64": ["optix"], "newton_steel|newton_optix|cube": ["optix"], "newton_steel|newton_optix|depth128": ["optix"], "newton_steel|newton_optix|depth256": ["optix"], "newton_steel|newton_optix|depth64": ["optix"], "newton_steel|newton_optix|duo_camera": ["optix"], "newton_steel|newton_optix|rgb128": ["optix"], "newton_steel|newton_optix|rgb256": ["optix"], "newton_steel|newton_optix|rgb64": ["optix"], "newton_steel|newton_optix|semantic_segmentation128": ["optix"], "newton_steel|newton_optix|semantic_segmentation256": ["optix"], "newton_steel|newton_optix|semantic_segmentation64": ["optix"], "newton_steel|newton_optix|shapes": ["optix"], "newton_steel|newton_optix|simready": ["optix"], "newton_steel|newton_optix|single_camera": ["optix"], "newton_steel|newton_warp|": [], "newton_steel|newton_warp|albedo128": [], "newton_steel|newton_warp|albedo256": [], "newton_steel|newton_warp|albedo64": [], "newton_steel|newton_warp|cube": [], "newton_steel|newton_warp|depth128": [], "newton_steel|newton_warp|depth256": [], "newton_steel|newton_warp|depth64": [], "newton_steel|newton_warp|duo_camera": [], "newton_steel|newton_warp|rgb128": [], "newton_steel|newton_warp|rgb256": [], "newton_steel|newton_warp|rgb64": [], "newton_steel|newton_warp|semantic_segmentation128": [], "newton_steel|newton_warp|semantic_segmentation256": [], "newton_steel|newton_warp|semantic_segmentation64": [], "newton_steel|newton_warp|shapes": [], "newton_steel|newton_warp|simready": [], "newton_steel|newton_warp|single_camera": [], "newton_steel|ovrtx|": ["ovrtx"], "newton_steel|ovrtx|albedo128": ["ovrtx"], "newton_steel|ovrtx|albedo256": ["ovrtx"], "newton_steel|ovrtx|albedo64": ["ovrtx"], "newton_steel|ovrtx|cube": ["ovrtx"], "newton_steel|ovrtx|depth128": ["ovrtx"], "newton_steel|ovrtx|depth256": ["ovrtx"], "newton_steel|ovrtx|depth64": ["ovrtx"], "newton_steel|ovrtx|duo_camera": ["ovrtx"], "newton_steel|ovrtx|rgb128": ["ovrtx"], "newton_steel|ovrtx|rgb256": ["ovrtx"], "newton_steel|ovrtx|rgb64": ["ovrtx"], "newton_steel|ovrtx|semantic_segmentation128": ["ovrtx"], "newton_steel|ovrtx|semantic_segmentation256": ["ovrtx"], "newton_steel|ovrtx|semantic_segmentation64": ["ovrtx"], "newton_steel|ovrtx|shapes": ["ovrtx"], "newton_steel|ovrtx|simple_shading_constant_diffuse128": ["ovrtx"], "newton_steel|ovrtx|simple_shading_constant_diffuse256": ["ovrtx"], "newton_steel|ovrtx|simple_shading_constant_diffuse64": ["ovrtx"], "newton_steel|ovrtx|simple_shading_diffuse_mdl128": ["ovrtx"], "newton_steel|ovrtx|simple_shading_diffuse_mdl256": ["ovrtx"], "newton_steel|ovrtx|simple_shading_diffuse_mdl64": ["ovrtx"], "newton_steel|ovrtx|simple_shading_full_mdl128": ["ovrtx"], "newton_steel|ovrtx|simple_shading_full_mdl256": ["ovrtx"], "newton_steel|ovrtx|simple_shading_full_mdl64": ["ovrtx"], "newton_steel|ovrtx|simready": ["ovrtx"], "newton_steel|ovrtx|single_camera": ["ovrtx"], "newton_steel||": [], "newton_steel||albedo128": [], "newton_steel||albedo256": [], "newton_steel||albedo64": [], "newton_steel||cube": [], "newton_steel||depth128": [], "newton_steel||depth256": [], "newton_steel||depth64": [], "newton_steel||duo_camera": [], "newton_steel||raycaster_depth128": [], "newton_steel||raycaster_depth256": [], "newton_steel||raycaster_depth64": [], "newton_steel||rgb128": [], "newton_steel||rgb256": [], "newton_steel||rgb64": [], "newton_steel||semantic_segmentation128": [], "newton_steel||semantic_segmentation256": [], "newton_steel||semantic_segmentation64": [], "newton_steel||shapes": [], "newton_steel||simready": [], "newton_steel||single_camera": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo128": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo256": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo64": ["optix", "ovphysx"], "ovphysx|newton_optix|cube": ["optix", "ovphysx"], "ovphysx|newton_optix|depth128": ["optix", "ovphysx"], "ovphysx|newton_optix|depth256": ["optix", "ovphysx"], "ovphysx|newton_optix|depth64": ["optix", "ovphysx"], "ovphysx|newton_optix|duo_camera": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb128": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb256": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb64": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation128": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation256": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation64": ["optix", "ovphysx"], "ovphysx|newton_optix|shapes": ["optix", "ovphysx"], "ovphysx|newton_optix|simready": ["optix", "ovphysx"], "ovphysx|newton_optix|single_camera": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|newton_warp|albedo128": ["ovphysx"], "ovphysx|newton_warp|albedo256": ["ovphysx"], "ovphysx|newton_warp|albedo64": ["ovphysx"], "ovphysx|newton_warp|cube": ["ovphysx"], "ovphysx|newton_warp|depth128": ["ovphysx"], "ovphysx|newton_warp|depth256": ["ovphysx"], "ovphysx|newton_warp|depth64": ["ovphysx"], "ovphysx|newton_warp|duo_camera": ["ovphysx"], "ovphysx|newton_warp|rgb128": ["ovphysx"], "ovphysx|newton_warp|rgb256": ["ovphysx"], "ovphysx|newton_warp|rgb64": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation128": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation256": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation64": ["ovphysx"], "ovphysx|newton_warp|shapes": ["ovphysx"], "ovphysx|newton_warp|simready": ["ovphysx"], "ovphysx|newton_warp|single_camera": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|cube": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|depth128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|depth256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|depth64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|duo_camera": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|shapes": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simready": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|single_camera": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "ovphysx||albedo128": ["ovphysx"], "ovphysx||albedo256": ["ovphysx"], "ovphysx||albedo64": ["ovphysx"], "ovphysx||cube": ["ovphysx"], "ovphysx||depth128": ["ovphysx"], "ovphysx||depth256": ["ovphysx"], "ovphysx||depth64": ["ovphysx"], "ovphysx||duo_camera": ["ovphysx"], "ovphysx||raycaster_depth128": ["ovphysx"], "ovphysx||raycaster_depth256": ["ovphysx"], "ovphysx||raycaster_depth64": ["ovphysx"], "ovphysx||rgb128": ["ovphysx"], "ovphysx||rgb256": ["ovphysx"], "ovphysx||rgb64": ["ovphysx"], "ovphysx||semantic_segmentation128": ["ovphysx"], "ovphysx||semantic_segmentation256": ["ovphysx"], "ovphysx||semantic_segmentation64": ["ovphysx"], "ovphysx||shapes": ["ovphysx"], "ovphysx||simready": ["ovphysx"], "ovphysx||single_camera": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_optix|albedo128": ["optix"], "|newton_optix|albedo256": ["optix"], "|newton_optix|albedo64": ["optix"], "|newton_optix|cube": ["optix"], "|newton_optix|depth128": ["optix"], "|newton_optix|depth256": ["optix"], "|newton_optix|depth64": ["optix"], "|newton_optix|duo_camera": ["optix"], "|newton_optix|rgb128": ["optix"], "|newton_optix|rgb256": ["optix"], "|newton_optix|rgb64": ["optix"], "|newton_optix|semantic_segmentation128": ["optix"], "|newton_optix|semantic_segmentation256": ["optix"], "|newton_optix|semantic_segmentation64": ["optix"], "|newton_optix|shapes": ["optix"], "|newton_optix|simready": ["optix"], "|newton_optix|single_camera": ["optix"], "|newton_warp|": [], "|newton_warp|albedo128": [], "|newton_warp|albedo256": [], "|newton_warp|albedo64": [], "|newton_warp|cube": [], "|newton_warp|depth128": [], "|newton_warp|depth256": [], "|newton_warp|depth64": [], "|newton_warp|duo_camera": [], "|newton_warp|rgb128": [], "|newton_warp|rgb256": [], "|newton_warp|rgb64": [], "|newton_warp|semantic_segmentation128": [], "|newton_warp|semantic_segmentation256": [], "|newton_warp|semantic_segmentation64": [], "|newton_warp|shapes": [], "|newton_warp|simready": [], "|newton_warp|single_camera": [], "|ovrtx|": ["ovrtx"], "|ovrtx|albedo128": ["ovrtx"], "|ovrtx|albedo256": ["ovrtx"], "|ovrtx|albedo64": ["ovrtx"], "|ovrtx|cube": ["ovrtx"], "|ovrtx|depth128": ["ovrtx"], "|ovrtx|depth256": ["ovrtx"], "|ovrtx|depth64": ["ovrtx"], "|ovrtx|duo_camera": ["ovrtx"], "|ovrtx|rgb128": ["ovrtx"], "|ovrtx|rgb256": ["ovrtx"], "|ovrtx|rgb64": ["ovrtx"], "|ovrtx|semantic_segmentation128": ["ovrtx"], "|ovrtx|semantic_segmentation256": ["ovrtx"], "|ovrtx|semantic_segmentation64": ["ovrtx"], "|ovrtx|shapes": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse128": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse256": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse64": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl128": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl256": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl64": ["ovrtx"], "|ovrtx|simple_shading_full_mdl128": ["ovrtx"], "|ovrtx|simple_shading_full_mdl256": ["ovrtx"], "|ovrtx|simple_shading_full_mdl64": ["ovrtx"], "|ovrtx|simready": ["ovrtx"], "|ovrtx|single_camera": ["ovrtx"], "||": [], "||albedo128": [], "||albedo256": [], "||albedo64": [], "||cube": [], "||depth128": [], "||depth256": [], "||depth64": [], "||duo_camera": [], "||raycaster_depth128": [], "||raycaster_depth256": [], "||raycaster_depth64": [], "||rgb128": [], "||rgb256": [], "||rgb64": [], "||semantic_segmentation128": [], "||semantic_segmentation256": [], "||semantic_segmentation64": [], "||shapes": [], "||simready": [], "||single_camera": []}, [], "", [[["||", "||albedo128", "||albedo256", "||albedo64", "||cube", "||depth128", "||depth256", "||depth64", "||duo_camera", "||raycaster_depth128", "||raycaster_depth256", "||raycaster_depth64", "||rgb128", "||rgb256", "||rgb64", "||semantic_segmentation128", "||semantic_segmentation256", "||semantic_segmentation64", "||shapes", "||simready", "||single_camera", "|newton_warp|", "|newton_warp|albedo128", "|newton_warp|albedo256", "|newton_warp|albedo64", "|newton_warp|cube", "|newton_warp|depth128", "|newton_warp|depth256", "|newton_warp|depth64", "|newton_warp|duo_camera", "|newton_warp|rgb128", "|newton_warp|rgb256", "|newton_warp|rgb64", "|newton_warp|semantic_segmentation128", "|newton_warp|semantic_segmentation256", "|newton_warp|semantic_segmentation64", "|newton_warp|shapes", "|newton_warp|simready", "|newton_warp|single_camera", "newton_mjwarp||", "newton_mjwarp||albedo128", "newton_mjwarp||albedo256", "newton_mjwarp||albedo64", "newton_mjwarp||cube", "newton_mjwarp||depth128", "newton_mjwarp||depth256", "newton_mjwarp||depth64", "newton_mjwarp||duo_camera", "newton_mjwarp||raycaster_depth128", "newton_mjwarp||raycaster_depth256", "newton_mjwarp||raycaster_depth64", "newton_mjwarp||rgb128", "newton_mjwarp||rgb256", "newton_mjwarp||rgb64", "newton_mjwarp||semantic_segmentation128", "newton_mjwarp||semantic_segmentation256", "newton_mjwarp||semantic_segmentation64", "newton_mjwarp||shapes", "newton_mjwarp||simready", "newton_mjwarp||single_camera", "newton_mjwarp|newton_warp|", "newton_mjwarp|newton_warp|albedo128", "newton_mjwarp|newton_warp|albedo256", "newton_mjwarp|newton_warp|albedo64", "newton_mjwarp|newton_warp|cube", "newton_mjwarp|newton_warp|depth128", "newton_mjwarp|newton_warp|depth256", "newton_mjwarp|newton_warp|depth64", "newton_mjwarp|newton_warp|duo_camera", "newton_mjwarp|newton_warp|rgb128", "newton_mjwarp|newton_warp|rgb256", "newton_mjwarp|newton_warp|rgb64", "newton_mjwarp|newton_warp|semantic_segmentation128", "newton_mjwarp|newton_warp|semantic_segmentation256", "newton_mjwarp|newton_warp|semantic_segmentation64", "newton_mjwarp|newton_warp|shapes", "newton_mjwarp|newton_warp|simready", "newton_mjwarp|newton_warp|single_camera", "newton_steel||", "newton_steel||albedo128", "newton_steel||albedo256", "newton_steel||albedo64", "newton_steel||cube", "newton_steel||depth128", "newton_steel||depth256", "newton_steel||depth64", "newton_steel||duo_camera", "newton_steel||raycaster_depth128", "newton_steel||raycaster_depth256", "newton_steel||raycaster_depth64", "newton_steel||rgb128", "newton_steel||rgb256", "newton_steel||rgb64", "newton_steel||semantic_segmentation128", "newton_steel||semantic_segmentation256", "newton_steel||semantic_segmentation64", "newton_steel||shapes", "newton_steel||simready", "newton_steel||single_camera", "newton_steel|newton_warp|", "newton_steel|newton_warp|albedo128", "newton_steel|newton_warp|albedo256", "newton_steel|newton_warp|albedo64", "newton_steel|newton_warp|cube", "newton_steel|newton_warp|depth128", "newton_steel|newton_warp|depth256", "newton_steel|newton_warp|depth64", "newton_steel|newton_warp|duo_camera", "newton_steel|newton_warp|rgb128", "newton_steel|newton_warp|rgb256", "newton_steel|newton_warp|rgb64", "newton_steel|newton_warp|semantic_segmentation128", "newton_steel|newton_warp|semantic_segmentation256", "newton_steel|newton_warp|semantic_segmentation64", "newton_steel|newton_warp|shapes", "newton_steel|newton_warp|simready", "newton_steel|newton_warp|single_camera"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "|newton_optix|albedo128", "|newton_optix|albedo256", "|newton_optix|albedo64", "|newton_optix|cube", "|newton_optix|depth128", "|newton_optix|depth256", "|newton_optix|depth64", "|newton_optix|duo_camera", "|newton_optix|rgb128", "|newton_optix|rgb256", "|newton_optix|rgb64", "|newton_optix|semantic_segmentation128", "|newton_optix|semantic_segmentation256", "|newton_optix|semantic_segmentation64", "|newton_optix|shapes", "|newton_optix|simready", "|newton_optix|single_camera", "newton_mjwarp|newton_optix|", "newton_mjwarp|newton_optix|albedo128", "newton_mjwarp|newton_optix|albedo256", "newton_mjwarp|newton_optix|albedo64", "newton_mjwarp|newton_optix|cube", "newton_mjwarp|newton_optix|depth128", "newton_mjwarp|newton_optix|depth256", "newton_mjwarp|newton_optix|depth64", "newton_mjwarp|newton_optix|duo_camera", "newton_mjwarp|newton_optix|rgb128", "newton_mjwarp|newton_optix|rgb256", "newton_mjwarp|newton_optix|rgb64", "newton_mjwarp|newton_optix|semantic_segmentation128", "newton_mjwarp|newton_optix|semantic_segmentation256", "newton_mjwarp|newton_optix|semantic_segmentation64", "newton_mjwarp|newton_optix|shapes", "newton_mjwarp|newton_optix|simready", "newton_mjwarp|newton_optix|single_camera", "newton_steel|newton_optix|", "newton_steel|newton_optix|albedo128", "newton_steel|newton_optix|albedo256", "newton_steel|newton_optix|albedo64", "newton_steel|newton_optix|cube", "newton_steel|newton_optix|depth128", "newton_steel|newton_optix|depth256", "newton_steel|newton_optix|depth64", "newton_steel|newton_optix|duo_camera", "newton_steel|newton_optix|rgb128", "newton_steel|newton_optix|rgb256", "newton_steel|newton_optix|rgb64", "newton_steel|newton_optix|semantic_segmentation128", "newton_steel|newton_optix|semantic_segmentation256", "newton_steel|newton_optix|semantic_segmentation64", "newton_steel|newton_optix|shapes", "newton_steel|newton_optix|simready", "newton_steel|newton_optix|single_camera"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "|ovrtx|albedo128", "|ovrtx|albedo256", "|ovrtx|albedo64", "|ovrtx|cube", "|ovrtx|depth128", "|ovrtx|depth256", "|ovrtx|depth64", "|ovrtx|duo_camera", "|ovrtx|rgb128", "|ovrtx|rgb256", "|ovrtx|rgb64", "|ovrtx|semantic_segmentation128", "|ovrtx|semantic_segmentation256", "|ovrtx|semantic_segmentation64", "|ovrtx|shapes", "|ovrtx|simple_shading_constant_diffuse128", "|ovrtx|simple_shading_constant_diffuse256", "|ovrtx|simple_shading_constant_diffuse64", "|ovrtx|simple_shading_diffuse_mdl128", "|ovrtx|simple_shading_diffuse_mdl256", "|ovrtx|simple_shading_diffuse_mdl64", "|ovrtx|simple_shading_full_mdl128", "|ovrtx|simple_shading_full_mdl256", "|ovrtx|simple_shading_full_mdl64", "|ovrtx|simready", "|ovrtx|single_camera", "newton_mjwarp|ovrtx|", "newton_mjwarp|ovrtx|albedo128", "newton_mjwarp|ovrtx|albedo256", "newton_mjwarp|ovrtx|albedo64", "newton_mjwarp|ovrtx|cube", "newton_mjwarp|ovrtx|depth128", "newton_mjwarp|ovrtx|depth256", "newton_mjwarp|ovrtx|depth64", "newton_mjwarp|ovrtx|duo_camera", "newton_mjwarp|ovrtx|rgb128", "newton_mjwarp|ovrtx|rgb256", "newton_mjwarp|ovrtx|rgb64", "newton_mjwarp|ovrtx|semantic_segmentation128", "newton_mjwarp|ovrtx|semantic_segmentation256", "newton_mjwarp|ovrtx|semantic_segmentation64", "newton_mjwarp|ovrtx|shapes", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse128", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse256", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse64", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl128", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl256", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl64", "newton_mjwarp|ovrtx|simple_shading_full_mdl128", "newton_mjwarp|ovrtx|simple_shading_full_mdl256", "newton_mjwarp|ovrtx|simple_shading_full_mdl64", "newton_mjwarp|ovrtx|simready", "newton_mjwarp|ovrtx|single_camera", "newton_steel|ovrtx|", "newton_steel|ovrtx|albedo128", "newton_steel|ovrtx|albedo256", "newton_steel|ovrtx|albedo64", "newton_steel|ovrtx|cube", "newton_steel|ovrtx|depth128", "newton_steel|ovrtx|depth256", "newton_steel|ovrtx|depth64", "newton_steel|ovrtx|duo_camera", "newton_steel|ovrtx|rgb128", "newton_steel|ovrtx|rgb256", "newton_steel|ovrtx|rgb64", "newton_steel|ovrtx|semantic_segmentation128", "newton_steel|ovrtx|semantic_segmentation256", "newton_steel|ovrtx|semantic_segmentation64", "newton_steel|ovrtx|shapes", "newton_steel|ovrtx|simple_shading_constant_diffuse128", "newton_steel|ovrtx|simple_shading_constant_diffuse256", "newton_steel|ovrtx|simple_shading_constant_diffuse64", "newton_steel|ovrtx|simple_shading_diffuse_mdl128", "newton_steel|ovrtx|simple_shading_diffuse_mdl256", "newton_steel|ovrtx|simple_shading_diffuse_mdl64", "newton_steel|ovrtx|simple_shading_full_mdl128", "newton_steel|ovrtx|simple_shading_full_mdl256", "newton_steel|ovrtx|simple_shading_full_mdl64", "newton_steel|ovrtx|simready", "newton_steel|ovrtx|single_camera"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx||albedo128", "ovphysx||albedo256", "ovphysx||albedo64", "ovphysx||cube", "ovphysx||depth128", "ovphysx||depth256", "ovphysx||depth64", "ovphysx||duo_camera", "ovphysx||raycaster_depth128", "ovphysx||raycaster_depth256", "ovphysx||raycaster_depth64", "ovphysx||rgb128", "ovphysx||rgb256", "ovphysx||rgb64", "ovphysx||semantic_segmentation128", "ovphysx||semantic_segmentation256", "ovphysx||semantic_segmentation64", "ovphysx||shapes", "ovphysx||simready", "ovphysx||single_camera", "ovphysx|newton_warp|", "ovphysx|newton_warp|albedo128", "ovphysx|newton_warp|albedo256", "ovphysx|newton_warp|albedo64", "ovphysx|newton_warp|cube", "ovphysx|newton_warp|depth128", "ovphysx|newton_warp|depth256", "ovphysx|newton_warp|depth64", "ovphysx|newton_warp|duo_camera", "ovphysx|newton_warp|rgb128", "ovphysx|newton_warp|rgb256", "ovphysx|newton_warp|rgb64", "ovphysx|newton_warp|semantic_segmentation128", "ovphysx|newton_warp|semantic_segmentation256", "ovphysx|newton_warp|semantic_segmentation64", "ovphysx|newton_warp|shapes", "ovphysx|newton_warp|simready", "ovphysx|newton_warp|single_camera"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|", "ovphysx|newton_optix|albedo128", "ovphysx|newton_optix|albedo256", "ovphysx|newton_optix|albedo64", "ovphysx|newton_optix|cube", "ovphysx|newton_optix|depth128", "ovphysx|newton_optix|depth256", "ovphysx|newton_optix|depth64", "ovphysx|newton_optix|duo_camera", "ovphysx|newton_optix|rgb128", "ovphysx|newton_optix|rgb256", "ovphysx|newton_optix|rgb64", "ovphysx|newton_optix|semantic_segmentation128", "ovphysx|newton_optix|semantic_segmentation256", "ovphysx|newton_optix|semantic_segmentation64", "ovphysx|newton_optix|shapes", "ovphysx|newton_optix|simready", "ovphysx|newton_optix|single_camera"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|", "ovphysx|ovrtx|albedo128", "ovphysx|ovrtx|albedo256", "ovphysx|ovrtx|albedo64", "ovphysx|ovrtx|cube", "ovphysx|ovrtx|depth128", "ovphysx|ovrtx|depth256", "ovphysx|ovrtx|depth64", "ovphysx|ovrtx|duo_camera", "ovphysx|ovrtx|rgb128", "ovphysx|ovrtx|rgb256", "ovphysx|ovrtx|rgb64", "ovphysx|ovrtx|semantic_segmentation128", "ovphysx|ovrtx|semantic_segmentation256", "ovphysx|ovrtx|semantic_segmentation64", "ovphysx|ovrtx|shapes", "ovphysx|ovrtx|simple_shading_constant_diffuse128", "ovphysx|ovrtx|simple_shading_constant_diffuse256", "ovphysx|ovrtx|simple_shading_constant_diffuse64", "ovphysx|ovrtx|simple_shading_diffuse_mdl128", "ovphysx|ovrtx|simple_shading_diffuse_mdl256", "ovphysx|ovrtx|simple_shading_diffuse_mdl64", "ovphysx|ovrtx|simple_shading_full_mdl128", "ovphysx|ovrtx|simple_shading_full_mdl256", "ovphysx|ovrtx|simple_shading_full_mdl64", "ovphysx|ovrtx|simready", "ovphysx|ovrtx|single_camera"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Lift-KukaAllegro-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/kuka_allegro_lift.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Lift-SO101-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Lift-Soft-Franka", "rsl_rl", "newton_mjwarp_vbd_proxy,ovphysx", "", "ik,joint", "environment-previews/franka_lift_soft.jpg", {"*": ["joint"]}, {}, {"newton_mjwarp_vbd_proxy||": ["tetrahedralization"], "newton_mjwarp_vbd_proxy||ik": ["tetrahedralization"], "newton_mjwarp_vbd_proxy||joint": ["tetrahedralization"], "ovphysx||": ["ovphysx", "tetrahedralization"], "ovphysx||ik": ["ovphysx", "tetrahedralization"], "ovphysx||joint": ["ovphysx", "tetrahedralization"], "||": ["tetrahedralization"], "||ik": ["tetrahedralization"], "||joint": ["tetrahedralization"]}, [], "", [[["||", "||ik", "||joint", "newton_mjwarp_vbd_proxy||", "newton_mjwarp_vbd_proxy||ik", "newton_mjwarp_vbd_proxy||joint"], {"newton": ["tetrahedralization"], "none": ["tetrahedralization"], "rerun": ["rerun", "tetrahedralization"], "viser": ["tetrahedralization", "viser"]}], [["ovphysx||", "ovphysx||ik", "ovphysx||joint"], {"newton": ["ovphysx", "tetrahedralization"], "none": ["ovphysx", "tetrahedralization"], "rerun": ["ovphysx", "rerun", "tetrahedralization"], "viser": ["ovphysx", "tetrahedralization", "viser"]}]]],
            ["Isaac-Lift-Soft-Franka-Camera", "rsl_rl", "newton_mjwarp_vbd_proxy,ovphysx", "newton_warp,ovrtx", "ik,joint", "environment-previews/franka_lift_soft.jpg", {"*": ["joint"]}, {}, {"newton_mjwarp_vbd_proxy|newton_warp|": ["tetrahedralization"], "newton_mjwarp_vbd_proxy|newton_warp|ik": ["tetrahedralization"], "newton_mjwarp_vbd_proxy|newton_warp|joint": ["tetrahedralization"], "newton_mjwarp_vbd_proxy|ovrtx|": ["ovrtx", "tetrahedralization"], "newton_mjwarp_vbd_proxy|ovrtx|ik": ["ovrtx", "tetrahedralization"], "newton_mjwarp_vbd_proxy|ovrtx|joint": ["ovrtx", "tetrahedralization"], "newton_mjwarp_vbd_proxy||": ["tetrahedralization"], "newton_mjwarp_vbd_proxy||ik": ["tetrahedralization"], "newton_mjwarp_vbd_proxy||joint": ["tetrahedralization"], "ovphysx|newton_warp|": ["ovphysx", "tetrahedralization"], "ovphysx|newton_warp|ik": ["ovphysx", "tetrahedralization"], "ovphysx|newton_warp|joint": ["ovphysx", "tetrahedralization"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx", "tetrahedralization"], "ovphysx|ovrtx|ik": ["ovphysx", "ovrtx", "tetrahedralization"], "ovphysx|ovrtx|joint": ["ovphysx", "ovrtx", "tetrahedralization"], "ovphysx||": ["ovphysx", "tetrahedralization"], "ovphysx||ik": ["ovphysx", "tetrahedralization"], "ovphysx||joint": ["ovphysx", "tetrahedralization"], "|newton_warp|": ["tetrahedralization"], "|newton_warp|ik": ["tetrahedralization"], "|newton_warp|joint": ["tetrahedralization"], "|ovrtx|": ["ovrtx", "tetrahedralization"], "|ovrtx|ik": ["ovrtx", "tetrahedralization"], "|ovrtx|joint": ["ovrtx", "tetrahedralization"], "||": ["tetrahedralization"], "||ik": ["tetrahedralization"], "||joint": ["tetrahedralization"]}, [], "", [[["||", "||ik", "||joint", "|newton_warp|", "|newton_warp|ik", "|newton_warp|joint", "newton_mjwarp_vbd_proxy||", "newton_mjwarp_vbd_proxy||ik", "newton_mjwarp_vbd_proxy||joint", "newton_mjwarp_vbd_proxy|newton_warp|", "newton_mjwarp_vbd_proxy|newton_warp|ik", "newton_mjwarp_vbd_proxy|newton_warp|joint"], {"newton": ["tetrahedralization"], "none": ["tetrahedralization"], "rerun": ["rerun", "tetrahedralization"], "viser": ["tetrahedralization", "viser"]}], [["|ovrtx|", "|ovrtx|ik", "|ovrtx|joint", "newton_mjwarp_vbd_proxy|ovrtx|", "newton_mjwarp_vbd_proxy|ovrtx|ik", "newton_mjwarp_vbd_proxy|ovrtx|joint"], {"newton": ["ovrtx", "tetrahedralization"], "none": ["ovrtx", "tetrahedralization"], "rerun": ["ovrtx", "rerun", "tetrahedralization"], "viser": ["ovrtx", "tetrahedralization", "viser"]}], [["ovphysx||", "ovphysx||ik", "ovphysx||joint", "ovphysx|newton_warp|", "ovphysx|newton_warp|ik", "ovphysx|newton_warp|joint"], {"newton": ["ovphysx", "tetrahedralization"], "none": ["ovphysx", "tetrahedralization"], "rerun": ["ovphysx", "rerun", "tetrahedralization"], "viser": ["ovphysx", "tetrahedralization", "viser"]}], [["ovphysx|ovrtx|", "ovphysx|ovrtx|ik", "ovphysx|ovrtx|joint"], {"newton": ["ovphysx", "ovrtx", "tetrahedralization"], "none": ["ovphysx", "ovrtx", "tetrahedralization"], "rerun": ["ovphysx", "ovrtx", "rerun", "tetrahedralization"], "viser": ["ovphysx", "ovrtx", "tetrahedralization", "viser"]}]]],
            ["Isaac-Motion-Tracking-G1", "rsl_rl", "", "", "state_obs", "", {}, {}, {"||": [], "||state_obs": []}, [], "", [[["||", "||state_obs"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["Isaac-Motion-Tracking-MicroDuck", "rsl_rl", "", "", "state_obs", "environment-previews/microduck_shuffle.jpg", {}, {}, {"||": [], "||state_obs": []}, [], "", [[["||", "||state_obs"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["Isaac-Open-Drawer-Franka-Direct", "rl_games,rsl_rl,skrl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/franka_open_drawer.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Open-Drawer-Franka", "rl_games,rsl_rl,skrl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/franka_open_drawer.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Pendulum-MARL-Direct", "rl_games,skrl", "newton_kamino,newton_mjwarp,ovphysx", "", "", "environment-previews/cart_double_pendulum.jpg", {}, {"skrl": "MAPPO"}, {"newton_kamino||": [], "newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reach-Franka", "rl_games,rsl_rl,skrl", "newton_mjwarp,newton_steel,ovphysx", "", "diffik,diffik_abs,hold,joint_pos,minimal,newton_ik", "environment-previews/franka_reach.jpg", {"*": ["joint_pos"]}, {}, {"newton_mjwarp||": [], "newton_mjwarp||diffik": [], "newton_mjwarp||diffik_abs": [], "newton_mjwarp||hold": [], "newton_mjwarp||joint_pos": [], "newton_mjwarp||minimal": [], "newton_mjwarp||newton_ik": [], "newton_steel||": [], "newton_steel||diffik": [], "newton_steel||diffik_abs": [], "newton_steel||hold": [], "newton_steel||joint_pos": [], "newton_steel||minimal": [], "newton_steel||newton_ik": [], "ovphysx||": ["ovphysx"], "ovphysx||diffik": ["ovphysx"], "ovphysx||diffik_abs": ["ovphysx"], "ovphysx||hold": ["ovphysx"], "ovphysx||joint_pos": ["ovphysx"], "ovphysx||minimal": ["ovphysx"], "||": [], "||diffik": [], "||diffik_abs": [], "||hold": [], "||joint_pos": [], "||minimal": [], "||newton_ik": []}, [], "", [[["||", "||diffik", "||diffik_abs", "||hold", "||joint_pos", "||minimal", "||newton_ik", "newton_mjwarp||", "newton_mjwarp||diffik", "newton_mjwarp||diffik_abs", "newton_mjwarp||hold", "newton_mjwarp||joint_pos", "newton_mjwarp||minimal", "newton_mjwarp||newton_ik", "newton_steel||", "newton_steel||diffik", "newton_steel||diffik_abs", "newton_steel||hold", "newton_steel||joint_pos", "newton_steel||minimal", "newton_steel||newton_ik"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||diffik", "ovphysx||diffik_abs", "ovphysx||hold", "ovphysx||joint_pos", "ovphysx||minimal"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reach-Franka-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/franka_reach.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reach-Franka-OSC", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "diffik_abs,minimal", "environment-previews/franka_reach.jpg", {"*": ["diffik_abs"]}, {}, {"newton_mjwarp||": [], "newton_mjwarp||diffik_abs": [], "newton_mjwarp||minimal": [], "newton_steel||": [], "newton_steel||diffik_abs": [], "newton_steel||minimal": [], "ovphysx||": ["ovphysx"], "ovphysx||diffik_abs": ["ovphysx"], "ovphysx||minimal": ["ovphysx"], "||": [], "||diffik_abs": [], "||minimal": []}, [], "", [[["||", "||diffik_abs", "||minimal", "newton_mjwarp||", "newton_mjwarp||diffik_abs", "newton_mjwarp||minimal", "newton_steel||", "newton_steel||diffik_abs", "newton_steel||minimal"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||diffik_abs", "ovphysx||minimal"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reach-SO101-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reach-UR10", "rl_games,rsl_rl,skrl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/ur10_reach.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reach-UR10-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/ur10_reach.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reorient-Cube-Allegro-Direct", "rl_games,rsl_rl,skrl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/allegro_cube.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reorient-Cube-Allegro", "rl_games,rsl_rl,skrl", "newton_mjwarp,newton_steel,ovphysx", "", "randomized,reset_only", "environment-previews/allegro_cube.jpg", {"*": ["reset_only"]}, {}, {"newton_mjwarp||": [], "newton_mjwarp||randomized": [], "newton_mjwarp||reset_only": [], "newton_steel||": [], "newton_steel||randomized": [], "newton_steel||reset_only": [], "ovphysx||": ["ovphysx"], "ovphysx||randomized": ["ovphysx"], "ovphysx||reset_only": ["ovphysx"], "||": [], "||randomized": [], "||reset_only": []}, [], "", [[["||", "||randomized", "||reset_only", "newton_mjwarp||", "newton_mjwarp||randomized", "newton_mjwarp||reset_only", "newton_steel||", "newton_steel||randomized", "newton_steel||reset_only"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||randomized", "ovphysx||reset_only"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reorient-Cube-Shadow-Direct", "rl_games,rsl_rl,skrl", "newton_mjwarp,ovphysx", "", "", "environment-previews/shadow_cube.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reorient-Cube-Shadow", "rl_games,rsl_rl,skrl", "newton_mjwarp,ovphysx", "", "asymmetric,randomized", "environment-previews/shadow_cube.jpg", {}, {}, {"newton_mjwarp||": [], "newton_mjwarp||asymmetric": [], "newton_mjwarp||randomized": [], "ovphysx||": ["ovphysx"], "ovphysx||asymmetric": ["ovphysx"], "ovphysx||randomized": ["ovphysx"], "||": [], "||asymmetric": [], "||randomized": []}, [], "", [[["||", "||asymmetric", "||randomized", "newton_mjwarp||", "newton_mjwarp||asymmetric", "newton_mjwarp||randomized"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||asymmetric", "ovphysx||randomized"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reorient-Cube-Shadow-Camera-Direct", "rl_games,rsl_rl", "newton_mjwarp,ovphysx", "newton_optix,newton_warp,ovrtx", "albedo,full,rgb,semantic_segmentation,simple_shading_constant_diffuse,simple_shading_diffuse_mdl,simple_shading_full_mdl", "environments/previews/manipulation/shadow_cube.jpg", {"*": ["full"]}, {}, {"newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_optix|albedo": ["optix"], "newton_mjwarp|newton_optix|full": ["optix"], "newton_mjwarp|newton_optix|rgb": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|newton_warp|albedo": [], "newton_mjwarp|newton_warp|full": [], "newton_mjwarp|newton_warp|rgb": [], "newton_mjwarp|newton_warp|semantic_segmentation": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp|ovrtx|albedo": ["ovrtx"], "newton_mjwarp|ovrtx|full": ["ovrtx"], "newton_mjwarp|ovrtx|rgb": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl": ["ovrtx"], "newton_mjwarp||": [], "newton_mjwarp||albedo": [], "newton_mjwarp||full": [], "newton_mjwarp||rgb": [], "newton_mjwarp||semantic_segmentation": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo": ["optix", "ovphysx"], "ovphysx|newton_optix|full": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|newton_warp|albedo": ["ovphysx"], "ovphysx|newton_warp|full": ["ovphysx"], "ovphysx|newton_warp|rgb": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|full": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "ovphysx||albedo": ["ovphysx"], "ovphysx||full": ["ovphysx"], "ovphysx||rgb": ["ovphysx"], "ovphysx||semantic_segmentation": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_optix|albedo": ["optix"], "|newton_optix|full": ["optix"], "|newton_optix|rgb": ["optix"], "|newton_optix|semantic_segmentation": ["optix"], "|newton_warp|": [], "|newton_warp|albedo": [], "|newton_warp|full": [], "|newton_warp|rgb": [], "|newton_warp|semantic_segmentation": [], "|ovrtx|": ["ovrtx"], "|ovrtx|albedo": ["ovrtx"], "|ovrtx|full": ["ovrtx"], "|ovrtx|rgb": ["ovrtx"], "|ovrtx|semantic_segmentation": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "|ovrtx|simple_shading_full_mdl": ["ovrtx"], "||": [], "||albedo": [], "||full": [], "||rgb": [], "||semantic_segmentation": []}, [], "", [[["||", "||albedo", "||full", "||rgb", "||semantic_segmentation", "|newton_warp|", "|newton_warp|albedo", "|newton_warp|full", "|newton_warp|rgb", "|newton_warp|semantic_segmentation", "newton_mjwarp||", "newton_mjwarp||albedo", "newton_mjwarp||full", "newton_mjwarp||rgb", "newton_mjwarp||semantic_segmentation", "newton_mjwarp|newton_warp|", "newton_mjwarp|newton_warp|albedo", "newton_mjwarp|newton_warp|full", "newton_mjwarp|newton_warp|rgb", "newton_mjwarp|newton_warp|semantic_segmentation"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "|newton_optix|albedo", "|newton_optix|full", "|newton_optix|rgb", "|newton_optix|semantic_segmentation", "newton_mjwarp|newton_optix|", "newton_mjwarp|newton_optix|albedo", "newton_mjwarp|newton_optix|full", "newton_mjwarp|newton_optix|rgb", "newton_mjwarp|newton_optix|semantic_segmentation"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "|ovrtx|albedo", "|ovrtx|full", "|ovrtx|rgb", "|ovrtx|semantic_segmentation", "|ovrtx|simple_shading_constant_diffuse", "|ovrtx|simple_shading_diffuse_mdl", "|ovrtx|simple_shading_full_mdl", "newton_mjwarp|ovrtx|", "newton_mjwarp|ovrtx|albedo", "newton_mjwarp|ovrtx|full", "newton_mjwarp|ovrtx|rgb", "newton_mjwarp|ovrtx|semantic_segmentation", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl", "newton_mjwarp|ovrtx|simple_shading_full_mdl"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx||albedo", "ovphysx||full", "ovphysx||rgb", "ovphysx||semantic_segmentation", "ovphysx|newton_warp|", "ovphysx|newton_warp|albedo", "ovphysx|newton_warp|full", "ovphysx|newton_warp|rgb", "ovphysx|newton_warp|semantic_segmentation"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|", "ovphysx|newton_optix|albedo", "ovphysx|newton_optix|full", "ovphysx|newton_optix|rgb", "ovphysx|newton_optix|semantic_segmentation"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|", "ovphysx|ovrtx|albedo", "ovphysx|ovrtx|full", "ovphysx|ovrtx|rgb", "ovphysx|ovrtx|semantic_segmentation", "ovphysx|ovrtx|simple_shading_constant_diffuse", "ovphysx|ovrtx|simple_shading_diffuse_mdl", "ovphysx|ovrtx|simple_shading_full_mdl"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Reorient-Cube-Shadow-Camera", "rl_games,rsl_rl", "newton_mjwarp,ovphysx", "newton_optix,newton_warp,ovrtx", "albedo,full,randomized,rgb,semantic_segmentation,simple_shading_constant_diffuse,simple_shading_diffuse_mdl,simple_shading_full_mdl", "environments/previews/manipulation/shadow_cube.jpg", {"*": ["full"]}, {}, {"newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_optix|albedo": ["optix"], "newton_mjwarp|newton_optix|full": ["optix"], "newton_mjwarp|newton_optix|randomized": ["optix"], "newton_mjwarp|newton_optix|rgb": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|newton_warp|albedo": [], "newton_mjwarp|newton_warp|full": [], "newton_mjwarp|newton_warp|randomized": [], "newton_mjwarp|newton_warp|rgb": [], "newton_mjwarp|newton_warp|semantic_segmentation": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp|ovrtx|albedo": ["ovrtx"], "newton_mjwarp|ovrtx|full": ["ovrtx"], "newton_mjwarp|ovrtx|randomized": ["ovrtx"], "newton_mjwarp|ovrtx|rgb": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl": ["ovrtx"], "newton_mjwarp||": [], "newton_mjwarp||albedo": [], "newton_mjwarp||full": [], "newton_mjwarp||randomized": [], "newton_mjwarp||rgb": [], "newton_mjwarp||semantic_segmentation": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo": ["optix", "ovphysx"], "ovphysx|newton_optix|full": ["optix", "ovphysx"], "ovphysx|newton_optix|randomized": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|newton_warp|albedo": ["ovphysx"], "ovphysx|newton_warp|full": ["ovphysx"], "ovphysx|newton_warp|randomized": ["ovphysx"], "ovphysx|newton_warp|rgb": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|full": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|randomized": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "ovphysx||albedo": ["ovphysx"], "ovphysx||full": ["ovphysx"], "ovphysx||randomized": ["ovphysx"], "ovphysx||rgb": ["ovphysx"], "ovphysx||semantic_segmentation": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_optix|albedo": ["optix"], "|newton_optix|full": ["optix"], "|newton_optix|randomized": ["optix"], "|newton_optix|rgb": ["optix"], "|newton_optix|semantic_segmentation": ["optix"], "|newton_warp|": [], "|newton_warp|albedo": [], "|newton_warp|full": [], "|newton_warp|randomized": [], "|newton_warp|rgb": [], "|newton_warp|semantic_segmentation": [], "|ovrtx|": ["ovrtx"], "|ovrtx|albedo": ["ovrtx"], "|ovrtx|full": ["ovrtx"], "|ovrtx|randomized": ["ovrtx"], "|ovrtx|rgb": ["ovrtx"], "|ovrtx|semantic_segmentation": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl": ["ovrtx"], "|ovrtx|simple_shading_full_mdl": ["ovrtx"], "||": [], "||albedo": [], "||full": [], "||randomized": [], "||rgb": [], "||semantic_segmentation": []}, [], "", [[["||", "||albedo", "||full", "||randomized", "||rgb", "||semantic_segmentation", "|newton_warp|", "|newton_warp|albedo", "|newton_warp|full", "|newton_warp|randomized", "|newton_warp|rgb", "|newton_warp|semantic_segmentation", "newton_mjwarp||", "newton_mjwarp||albedo", "newton_mjwarp||full", "newton_mjwarp||randomized", "newton_mjwarp||rgb", "newton_mjwarp||semantic_segmentation", "newton_mjwarp|newton_warp|", "newton_mjwarp|newton_warp|albedo", "newton_mjwarp|newton_warp|full", "newton_mjwarp|newton_warp|randomized", "newton_mjwarp|newton_warp|rgb", "newton_mjwarp|newton_warp|semantic_segmentation"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "|newton_optix|albedo", "|newton_optix|full", "|newton_optix|randomized", "|newton_optix|rgb", "|newton_optix|semantic_segmentation", "newton_mjwarp|newton_optix|", "newton_mjwarp|newton_optix|albedo", "newton_mjwarp|newton_optix|full", "newton_mjwarp|newton_optix|randomized", "newton_mjwarp|newton_optix|rgb", "newton_mjwarp|newton_optix|semantic_segmentation"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "|ovrtx|albedo", "|ovrtx|full", "|ovrtx|randomized", "|ovrtx|rgb", "|ovrtx|semantic_segmentation", "|ovrtx|simple_shading_constant_diffuse", "|ovrtx|simple_shading_diffuse_mdl", "|ovrtx|simple_shading_full_mdl", "newton_mjwarp|ovrtx|", "newton_mjwarp|ovrtx|albedo", "newton_mjwarp|ovrtx|full", "newton_mjwarp|ovrtx|randomized", "newton_mjwarp|ovrtx|rgb", "newton_mjwarp|ovrtx|semantic_segmentation", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl", "newton_mjwarp|ovrtx|simple_shading_full_mdl"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx||albedo", "ovphysx||full", "ovphysx||randomized", "ovphysx||rgb", "ovphysx||semantic_segmentation", "ovphysx|newton_warp|", "ovphysx|newton_warp|albedo", "ovphysx|newton_warp|full", "ovphysx|newton_warp|randomized", "ovphysx|newton_warp|rgb", "ovphysx|newton_warp|semantic_segmentation"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|", "ovphysx|newton_optix|albedo", "ovphysx|newton_optix|full", "ovphysx|newton_optix|randomized", "ovphysx|newton_optix|rgb", "ovphysx|newton_optix|semantic_segmentation"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|", "ovphysx|ovrtx|albedo", "ovphysx|ovrtx|full", "ovphysx|ovrtx|randomized", "ovphysx|ovrtx|rgb", "ovphysx|ovrtx|semantic_segmentation", "ovphysx|ovrtx|simple_shading_constant_diffuse", "ovphysx|ovrtx|simple_shading_diffuse_mdl", "ovphysx|ovrtx|simple_shading_full_mdl"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Reorient-KukaAllegro", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "cube,shapes,simready", "environment-previews/kuka_allegro_reorient.jpg", {"*": ["shapes"]}, {}, {"newton_mjwarp||": [], "newton_mjwarp||cube": [], "newton_mjwarp||shapes": [], "newton_mjwarp||simready": [], "newton_steel||": [], "newton_steel||cube": [], "newton_steel||shapes": [], "newton_steel||simready": [], "ovphysx||": ["ovphysx"], "ovphysx||cube": ["ovphysx"], "ovphysx||shapes": ["ovphysx"], "ovphysx||simready": ["ovphysx"], "||": [], "||cube": [], "||shapes": [], "||simready": []}, [], "", [[["||", "||cube", "||shapes", "||simready", "newton_mjwarp||", "newton_mjwarp||cube", "newton_mjwarp||shapes", "newton_mjwarp||simready", "newton_steel||", "newton_steel||cube", "newton_steel||shapes", "newton_steel||simready"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||cube", "ovphysx||shapes", "ovphysx||simready"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Reorient-KukaAllegro-Camera", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "newton_optix,newton_warp,ovrtx", "albedo128,albedo256,albedo64,cube,depth128,depth256,depth64,duo_camera,raycaster_depth128,raycaster_depth256,raycaster_depth64,rgb128,rgb256,rgb64,semantic_segmentation128,semantic_segmentation256,semantic_segmentation64,shapes,simple_shading_constant_diffuse128,simple_shading_constant_diffuse256,simple_shading_constant_diffuse64,simple_shading_diffuse_mdl128,simple_shading_diffuse_mdl256,simple_shading_diffuse_mdl64,simple_shading_full_mdl128,simple_shading_full_mdl256,simple_shading_full_mdl64,simready,single_camera", "environment-previews/kuka_allegro_reorient.jpg", {"*": ["rgb64", "shapes", "single_camera"]}, {}, {"newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_optix|albedo128": ["optix"], "newton_mjwarp|newton_optix|albedo256": ["optix"], "newton_mjwarp|newton_optix|albedo64": ["optix"], "newton_mjwarp|newton_optix|cube": ["optix"], "newton_mjwarp|newton_optix|depth128": ["optix"], "newton_mjwarp|newton_optix|depth256": ["optix"], "newton_mjwarp|newton_optix|depth64": ["optix"], "newton_mjwarp|newton_optix|duo_camera": ["optix"], "newton_mjwarp|newton_optix|rgb128": ["optix"], "newton_mjwarp|newton_optix|rgb256": ["optix"], "newton_mjwarp|newton_optix|rgb64": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation128": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation256": ["optix"], "newton_mjwarp|newton_optix|semantic_segmentation64": ["optix"], "newton_mjwarp|newton_optix|shapes": ["optix"], "newton_mjwarp|newton_optix|simready": ["optix"], "newton_mjwarp|newton_optix|single_camera": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|newton_warp|albedo128": [], "newton_mjwarp|newton_warp|albedo256": [], "newton_mjwarp|newton_warp|albedo64": [], "newton_mjwarp|newton_warp|cube": [], "newton_mjwarp|newton_warp|depth128": [], "newton_mjwarp|newton_warp|depth256": [], "newton_mjwarp|newton_warp|depth64": [], "newton_mjwarp|newton_warp|duo_camera": [], "newton_mjwarp|newton_warp|rgb128": [], "newton_mjwarp|newton_warp|rgb256": [], "newton_mjwarp|newton_warp|rgb64": [], "newton_mjwarp|newton_warp|semantic_segmentation128": [], "newton_mjwarp|newton_warp|semantic_segmentation256": [], "newton_mjwarp|newton_warp|semantic_segmentation64": [], "newton_mjwarp|newton_warp|shapes": [], "newton_mjwarp|newton_warp|simready": [], "newton_mjwarp|newton_warp|single_camera": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp|ovrtx|albedo128": ["ovrtx"], "newton_mjwarp|ovrtx|albedo256": ["ovrtx"], "newton_mjwarp|ovrtx|albedo64": ["ovrtx"], "newton_mjwarp|ovrtx|cube": ["ovrtx"], "newton_mjwarp|ovrtx|depth128": ["ovrtx"], "newton_mjwarp|ovrtx|depth256": ["ovrtx"], "newton_mjwarp|ovrtx|depth64": ["ovrtx"], "newton_mjwarp|ovrtx|duo_camera": ["ovrtx"], "newton_mjwarp|ovrtx|rgb128": ["ovrtx"], "newton_mjwarp|ovrtx|rgb256": ["ovrtx"], "newton_mjwarp|ovrtx|rgb64": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation128": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation256": ["ovrtx"], "newton_mjwarp|ovrtx|semantic_segmentation64": ["ovrtx"], "newton_mjwarp|ovrtx|shapes": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse128": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse256": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_constant_diffuse64": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl128": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl256": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl64": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl128": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl256": ["ovrtx"], "newton_mjwarp|ovrtx|simple_shading_full_mdl64": ["ovrtx"], "newton_mjwarp|ovrtx|simready": ["ovrtx"], "newton_mjwarp|ovrtx|single_camera": ["ovrtx"], "newton_mjwarp||": [], "newton_mjwarp||albedo128": [], "newton_mjwarp||albedo256": [], "newton_mjwarp||albedo64": [], "newton_mjwarp||cube": [], "newton_mjwarp||depth128": [], "newton_mjwarp||depth256": [], "newton_mjwarp||depth64": [], "newton_mjwarp||duo_camera": [], "newton_mjwarp||raycaster_depth128": [], "newton_mjwarp||raycaster_depth256": [], "newton_mjwarp||raycaster_depth64": [], "newton_mjwarp||rgb128": [], "newton_mjwarp||rgb256": [], "newton_mjwarp||rgb64": [], "newton_mjwarp||semantic_segmentation128": [], "newton_mjwarp||semantic_segmentation256": [], "newton_mjwarp||semantic_segmentation64": [], "newton_mjwarp||shapes": [], "newton_mjwarp||simready": [], "newton_mjwarp||single_camera": [], "newton_steel|newton_optix|": ["optix"], "newton_steel|newton_optix|albedo128": ["optix"], "newton_steel|newton_optix|albedo256": ["optix"], "newton_steel|newton_optix|albedo64": ["optix"], "newton_steel|newton_optix|cube": ["optix"], "newton_steel|newton_optix|depth128": ["optix"], "newton_steel|newton_optix|depth256": ["optix"], "newton_steel|newton_optix|depth64": ["optix"], "newton_steel|newton_optix|duo_camera": ["optix"], "newton_steel|newton_optix|rgb128": ["optix"], "newton_steel|newton_optix|rgb256": ["optix"], "newton_steel|newton_optix|rgb64": ["optix"], "newton_steel|newton_optix|semantic_segmentation128": ["optix"], "newton_steel|newton_optix|semantic_segmentation256": ["optix"], "newton_steel|newton_optix|semantic_segmentation64": ["optix"], "newton_steel|newton_optix|shapes": ["optix"], "newton_steel|newton_optix|simready": ["optix"], "newton_steel|newton_optix|single_camera": ["optix"], "newton_steel|newton_warp|": [], "newton_steel|newton_warp|albedo128": [], "newton_steel|newton_warp|albedo256": [], "newton_steel|newton_warp|albedo64": [], "newton_steel|newton_warp|cube": [], "newton_steel|newton_warp|depth128": [], "newton_steel|newton_warp|depth256": [], "newton_steel|newton_warp|depth64": [], "newton_steel|newton_warp|duo_camera": [], "newton_steel|newton_warp|rgb128": [], "newton_steel|newton_warp|rgb256": [], "newton_steel|newton_warp|rgb64": [], "newton_steel|newton_warp|semantic_segmentation128": [], "newton_steel|newton_warp|semantic_segmentation256": [], "newton_steel|newton_warp|semantic_segmentation64": [], "newton_steel|newton_warp|shapes": [], "newton_steel|newton_warp|simready": [], "newton_steel|newton_warp|single_camera": [], "newton_steel|ovrtx|": ["ovrtx"], "newton_steel|ovrtx|albedo128": ["ovrtx"], "newton_steel|ovrtx|albedo256": ["ovrtx"], "newton_steel|ovrtx|albedo64": ["ovrtx"], "newton_steel|ovrtx|cube": ["ovrtx"], "newton_steel|ovrtx|depth128": ["ovrtx"], "newton_steel|ovrtx|depth256": ["ovrtx"], "newton_steel|ovrtx|depth64": ["ovrtx"], "newton_steel|ovrtx|duo_camera": ["ovrtx"], "newton_steel|ovrtx|rgb128": ["ovrtx"], "newton_steel|ovrtx|rgb256": ["ovrtx"], "newton_steel|ovrtx|rgb64": ["ovrtx"], "newton_steel|ovrtx|semantic_segmentation128": ["ovrtx"], "newton_steel|ovrtx|semantic_segmentation256": ["ovrtx"], "newton_steel|ovrtx|semantic_segmentation64": ["ovrtx"], "newton_steel|ovrtx|shapes": ["ovrtx"], "newton_steel|ovrtx|simple_shading_constant_diffuse128": ["ovrtx"], "newton_steel|ovrtx|simple_shading_constant_diffuse256": ["ovrtx"], "newton_steel|ovrtx|simple_shading_constant_diffuse64": ["ovrtx"], "newton_steel|ovrtx|simple_shading_diffuse_mdl128": ["ovrtx"], "newton_steel|ovrtx|simple_shading_diffuse_mdl256": ["ovrtx"], "newton_steel|ovrtx|simple_shading_diffuse_mdl64": ["ovrtx"], "newton_steel|ovrtx|simple_shading_full_mdl128": ["ovrtx"], "newton_steel|ovrtx|simple_shading_full_mdl256": ["ovrtx"], "newton_steel|ovrtx|simple_shading_full_mdl64": ["ovrtx"], "newton_steel|ovrtx|simready": ["ovrtx"], "newton_steel|ovrtx|single_camera": ["ovrtx"], "newton_steel||": [], "newton_steel||albedo128": [], "newton_steel||albedo256": [], "newton_steel||albedo64": [], "newton_steel||cube": [], "newton_steel||depth128": [], "newton_steel||depth256": [], "newton_steel||depth64": [], "newton_steel||duo_camera": [], "newton_steel||raycaster_depth128": [], "newton_steel||raycaster_depth256": [], "newton_steel||raycaster_depth64": [], "newton_steel||rgb128": [], "newton_steel||rgb256": [], "newton_steel||rgb64": [], "newton_steel||semantic_segmentation128": [], "newton_steel||semantic_segmentation256": [], "newton_steel||semantic_segmentation64": [], "newton_steel||shapes": [], "newton_steel||simready": [], "newton_steel||single_camera": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo128": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo256": ["optix", "ovphysx"], "ovphysx|newton_optix|albedo64": ["optix", "ovphysx"], "ovphysx|newton_optix|cube": ["optix", "ovphysx"], "ovphysx|newton_optix|depth128": ["optix", "ovphysx"], "ovphysx|newton_optix|depth256": ["optix", "ovphysx"], "ovphysx|newton_optix|depth64": ["optix", "ovphysx"], "ovphysx|newton_optix|duo_camera": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb128": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb256": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb64": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation128": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation256": ["optix", "ovphysx"], "ovphysx|newton_optix|semantic_segmentation64": ["optix", "ovphysx"], "ovphysx|newton_optix|shapes": ["optix", "ovphysx"], "ovphysx|newton_optix|simready": ["optix", "ovphysx"], "ovphysx|newton_optix|single_camera": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|newton_warp|albedo128": ["ovphysx"], "ovphysx|newton_warp|albedo256": ["ovphysx"], "ovphysx|newton_warp|albedo64": ["ovphysx"], "ovphysx|newton_warp|cube": ["ovphysx"], "ovphysx|newton_warp|depth128": ["ovphysx"], "ovphysx|newton_warp|depth256": ["ovphysx"], "ovphysx|newton_warp|depth64": ["ovphysx"], "ovphysx|newton_warp|duo_camera": ["ovphysx"], "ovphysx|newton_warp|rgb128": ["ovphysx"], "ovphysx|newton_warp|rgb256": ["ovphysx"], "ovphysx|newton_warp|rgb64": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation128": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation256": ["ovphysx"], "ovphysx|newton_warp|semantic_segmentation64": ["ovphysx"], "ovphysx|newton_warp|shapes": ["ovphysx"], "ovphysx|newton_warp|simready": ["ovphysx"], "ovphysx|newton_warp|single_camera": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|albedo64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|cube": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|depth128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|depth256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|depth64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|duo_camera": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|semantic_segmentation64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|shapes": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_constant_diffuse64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_diffuse_mdl64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl128": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl256": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simple_shading_full_mdl64": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|simready": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|single_camera": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "ovphysx||albedo128": ["ovphysx"], "ovphysx||albedo256": ["ovphysx"], "ovphysx||albedo64": ["ovphysx"], "ovphysx||cube": ["ovphysx"], "ovphysx||depth128": ["ovphysx"], "ovphysx||depth256": ["ovphysx"], "ovphysx||depth64": ["ovphysx"], "ovphysx||duo_camera": ["ovphysx"], "ovphysx||raycaster_depth128": ["ovphysx"], "ovphysx||raycaster_depth256": ["ovphysx"], "ovphysx||raycaster_depth64": ["ovphysx"], "ovphysx||rgb128": ["ovphysx"], "ovphysx||rgb256": ["ovphysx"], "ovphysx||rgb64": ["ovphysx"], "ovphysx||semantic_segmentation128": ["ovphysx"], "ovphysx||semantic_segmentation256": ["ovphysx"], "ovphysx||semantic_segmentation64": ["ovphysx"], "ovphysx||shapes": ["ovphysx"], "ovphysx||simready": ["ovphysx"], "ovphysx||single_camera": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_optix|albedo128": ["optix"], "|newton_optix|albedo256": ["optix"], "|newton_optix|albedo64": ["optix"], "|newton_optix|cube": ["optix"], "|newton_optix|depth128": ["optix"], "|newton_optix|depth256": ["optix"], "|newton_optix|depth64": ["optix"], "|newton_optix|duo_camera": ["optix"], "|newton_optix|rgb128": ["optix"], "|newton_optix|rgb256": ["optix"], "|newton_optix|rgb64": ["optix"], "|newton_optix|semantic_segmentation128": ["optix"], "|newton_optix|semantic_segmentation256": ["optix"], "|newton_optix|semantic_segmentation64": ["optix"], "|newton_optix|shapes": ["optix"], "|newton_optix|simready": ["optix"], "|newton_optix|single_camera": ["optix"], "|newton_warp|": [], "|newton_warp|albedo128": [], "|newton_warp|albedo256": [], "|newton_warp|albedo64": [], "|newton_warp|cube": [], "|newton_warp|depth128": [], "|newton_warp|depth256": [], "|newton_warp|depth64": [], "|newton_warp|duo_camera": [], "|newton_warp|rgb128": [], "|newton_warp|rgb256": [], "|newton_warp|rgb64": [], "|newton_warp|semantic_segmentation128": [], "|newton_warp|semantic_segmentation256": [], "|newton_warp|semantic_segmentation64": [], "|newton_warp|shapes": [], "|newton_warp|simready": [], "|newton_warp|single_camera": [], "|ovrtx|": ["ovrtx"], "|ovrtx|albedo128": ["ovrtx"], "|ovrtx|albedo256": ["ovrtx"], "|ovrtx|albedo64": ["ovrtx"], "|ovrtx|cube": ["ovrtx"], "|ovrtx|depth128": ["ovrtx"], "|ovrtx|depth256": ["ovrtx"], "|ovrtx|depth64": ["ovrtx"], "|ovrtx|duo_camera": ["ovrtx"], "|ovrtx|rgb128": ["ovrtx"], "|ovrtx|rgb256": ["ovrtx"], "|ovrtx|rgb64": ["ovrtx"], "|ovrtx|semantic_segmentation128": ["ovrtx"], "|ovrtx|semantic_segmentation256": ["ovrtx"], "|ovrtx|semantic_segmentation64": ["ovrtx"], "|ovrtx|shapes": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse128": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse256": ["ovrtx"], "|ovrtx|simple_shading_constant_diffuse64": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl128": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl256": ["ovrtx"], "|ovrtx|simple_shading_diffuse_mdl64": ["ovrtx"], "|ovrtx|simple_shading_full_mdl128": ["ovrtx"], "|ovrtx|simple_shading_full_mdl256": ["ovrtx"], "|ovrtx|simple_shading_full_mdl64": ["ovrtx"], "|ovrtx|simready": ["ovrtx"], "|ovrtx|single_camera": ["ovrtx"], "||": [], "||albedo128": [], "||albedo256": [], "||albedo64": [], "||cube": [], "||depth128": [], "||depth256": [], "||depth64": [], "||duo_camera": [], "||raycaster_depth128": [], "||raycaster_depth256": [], "||raycaster_depth64": [], "||rgb128": [], "||rgb256": [], "||rgb64": [], "||semantic_segmentation128": [], "||semantic_segmentation256": [], "||semantic_segmentation64": [], "||shapes": [], "||simready": [], "||single_camera": []}, [], "", [[["||", "||albedo128", "||albedo256", "||albedo64", "||cube", "||depth128", "||depth256", "||depth64", "||duo_camera", "||raycaster_depth128", "||raycaster_depth256", "||raycaster_depth64", "||rgb128", "||rgb256", "||rgb64", "||semantic_segmentation128", "||semantic_segmentation256", "||semantic_segmentation64", "||shapes", "||simready", "||single_camera", "|newton_warp|", "|newton_warp|albedo128", "|newton_warp|albedo256", "|newton_warp|albedo64", "|newton_warp|cube", "|newton_warp|depth128", "|newton_warp|depth256", "|newton_warp|depth64", "|newton_warp|duo_camera", "|newton_warp|rgb128", "|newton_warp|rgb256", "|newton_warp|rgb64", "|newton_warp|semantic_segmentation128", "|newton_warp|semantic_segmentation256", "|newton_warp|semantic_segmentation64", "|newton_warp|shapes", "|newton_warp|simready", "|newton_warp|single_camera", "newton_mjwarp||", "newton_mjwarp||albedo128", "newton_mjwarp||albedo256", "newton_mjwarp||albedo64", "newton_mjwarp||cube", "newton_mjwarp||depth128", "newton_mjwarp||depth256", "newton_mjwarp||depth64", "newton_mjwarp||duo_camera", "newton_mjwarp||raycaster_depth128", "newton_mjwarp||raycaster_depth256", "newton_mjwarp||raycaster_depth64", "newton_mjwarp||rgb128", "newton_mjwarp||rgb256", "newton_mjwarp||rgb64", "newton_mjwarp||semantic_segmentation128", "newton_mjwarp||semantic_segmentation256", "newton_mjwarp||semantic_segmentation64", "newton_mjwarp||shapes", "newton_mjwarp||simready", "newton_mjwarp||single_camera", "newton_mjwarp|newton_warp|", "newton_mjwarp|newton_warp|albedo128", "newton_mjwarp|newton_warp|albedo256", "newton_mjwarp|newton_warp|albedo64", "newton_mjwarp|newton_warp|cube", "newton_mjwarp|newton_warp|depth128", "newton_mjwarp|newton_warp|depth256", "newton_mjwarp|newton_warp|depth64", "newton_mjwarp|newton_warp|duo_camera", "newton_mjwarp|newton_warp|rgb128", "newton_mjwarp|newton_warp|rgb256", "newton_mjwarp|newton_warp|rgb64", "newton_mjwarp|newton_warp|semantic_segmentation128", "newton_mjwarp|newton_warp|semantic_segmentation256", "newton_mjwarp|newton_warp|semantic_segmentation64", "newton_mjwarp|newton_warp|shapes", "newton_mjwarp|newton_warp|simready", "newton_mjwarp|newton_warp|single_camera", "newton_steel||", "newton_steel||albedo128", "newton_steel||albedo256", "newton_steel||albedo64", "newton_steel||cube", "newton_steel||depth128", "newton_steel||depth256", "newton_steel||depth64", "newton_steel||duo_camera", "newton_steel||raycaster_depth128", "newton_steel||raycaster_depth256", "newton_steel||raycaster_depth64", "newton_steel||rgb128", "newton_steel||rgb256", "newton_steel||rgb64", "newton_steel||semantic_segmentation128", "newton_steel||semantic_segmentation256", "newton_steel||semantic_segmentation64", "newton_steel||shapes", "newton_steel||simready", "newton_steel||single_camera", "newton_steel|newton_warp|", "newton_steel|newton_warp|albedo128", "newton_steel|newton_warp|albedo256", "newton_steel|newton_warp|albedo64", "newton_steel|newton_warp|cube", "newton_steel|newton_warp|depth128", "newton_steel|newton_warp|depth256", "newton_steel|newton_warp|depth64", "newton_steel|newton_warp|duo_camera", "newton_steel|newton_warp|rgb128", "newton_steel|newton_warp|rgb256", "newton_steel|newton_warp|rgb64", "newton_steel|newton_warp|semantic_segmentation128", "newton_steel|newton_warp|semantic_segmentation256", "newton_steel|newton_warp|semantic_segmentation64", "newton_steel|newton_warp|shapes", "newton_steel|newton_warp|simready", "newton_steel|newton_warp|single_camera"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "|newton_optix|albedo128", "|newton_optix|albedo256", "|newton_optix|albedo64", "|newton_optix|cube", "|newton_optix|depth128", "|newton_optix|depth256", "|newton_optix|depth64", "|newton_optix|duo_camera", "|newton_optix|rgb128", "|newton_optix|rgb256", "|newton_optix|rgb64", "|newton_optix|semantic_segmentation128", "|newton_optix|semantic_segmentation256", "|newton_optix|semantic_segmentation64", "|newton_optix|shapes", "|newton_optix|simready", "|newton_optix|single_camera", "newton_mjwarp|newton_optix|", "newton_mjwarp|newton_optix|albedo128", "newton_mjwarp|newton_optix|albedo256", "newton_mjwarp|newton_optix|albedo64", "newton_mjwarp|newton_optix|cube", "newton_mjwarp|newton_optix|depth128", "newton_mjwarp|newton_optix|depth256", "newton_mjwarp|newton_optix|depth64", "newton_mjwarp|newton_optix|duo_camera", "newton_mjwarp|newton_optix|rgb128", "newton_mjwarp|newton_optix|rgb256", "newton_mjwarp|newton_optix|rgb64", "newton_mjwarp|newton_optix|semantic_segmentation128", "newton_mjwarp|newton_optix|semantic_segmentation256", "newton_mjwarp|newton_optix|semantic_segmentation64", "newton_mjwarp|newton_optix|shapes", "newton_mjwarp|newton_optix|simready", "newton_mjwarp|newton_optix|single_camera", "newton_steel|newton_optix|", "newton_steel|newton_optix|albedo128", "newton_steel|newton_optix|albedo256", "newton_steel|newton_optix|albedo64", "newton_steel|newton_optix|cube", "newton_steel|newton_optix|depth128", "newton_steel|newton_optix|depth256", "newton_steel|newton_optix|depth64", "newton_steel|newton_optix|duo_camera", "newton_steel|newton_optix|rgb128", "newton_steel|newton_optix|rgb256", "newton_steel|newton_optix|rgb64", "newton_steel|newton_optix|semantic_segmentation128", "newton_steel|newton_optix|semantic_segmentation256", "newton_steel|newton_optix|semantic_segmentation64", "newton_steel|newton_optix|shapes", "newton_steel|newton_optix|simready", "newton_steel|newton_optix|single_camera"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "|ovrtx|albedo128", "|ovrtx|albedo256", "|ovrtx|albedo64", "|ovrtx|cube", "|ovrtx|depth128", "|ovrtx|depth256", "|ovrtx|depth64", "|ovrtx|duo_camera", "|ovrtx|rgb128", "|ovrtx|rgb256", "|ovrtx|rgb64", "|ovrtx|semantic_segmentation128", "|ovrtx|semantic_segmentation256", "|ovrtx|semantic_segmentation64", "|ovrtx|shapes", "|ovrtx|simple_shading_constant_diffuse128", "|ovrtx|simple_shading_constant_diffuse256", "|ovrtx|simple_shading_constant_diffuse64", "|ovrtx|simple_shading_diffuse_mdl128", "|ovrtx|simple_shading_diffuse_mdl256", "|ovrtx|simple_shading_diffuse_mdl64", "|ovrtx|simple_shading_full_mdl128", "|ovrtx|simple_shading_full_mdl256", "|ovrtx|simple_shading_full_mdl64", "|ovrtx|simready", "|ovrtx|single_camera", "newton_mjwarp|ovrtx|", "newton_mjwarp|ovrtx|albedo128", "newton_mjwarp|ovrtx|albedo256", "newton_mjwarp|ovrtx|albedo64", "newton_mjwarp|ovrtx|cube", "newton_mjwarp|ovrtx|depth128", "newton_mjwarp|ovrtx|depth256", "newton_mjwarp|ovrtx|depth64", "newton_mjwarp|ovrtx|duo_camera", "newton_mjwarp|ovrtx|rgb128", "newton_mjwarp|ovrtx|rgb256", "newton_mjwarp|ovrtx|rgb64", "newton_mjwarp|ovrtx|semantic_segmentation128", "newton_mjwarp|ovrtx|semantic_segmentation256", "newton_mjwarp|ovrtx|semantic_segmentation64", "newton_mjwarp|ovrtx|shapes", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse128", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse256", "newton_mjwarp|ovrtx|simple_shading_constant_diffuse64", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl128", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl256", "newton_mjwarp|ovrtx|simple_shading_diffuse_mdl64", "newton_mjwarp|ovrtx|simple_shading_full_mdl128", "newton_mjwarp|ovrtx|simple_shading_full_mdl256", "newton_mjwarp|ovrtx|simple_shading_full_mdl64", "newton_mjwarp|ovrtx|simready", "newton_mjwarp|ovrtx|single_camera", "newton_steel|ovrtx|", "newton_steel|ovrtx|albedo128", "newton_steel|ovrtx|albedo256", "newton_steel|ovrtx|albedo64", "newton_steel|ovrtx|cube", "newton_steel|ovrtx|depth128", "newton_steel|ovrtx|depth256", "newton_steel|ovrtx|depth64", "newton_steel|ovrtx|duo_camera", "newton_steel|ovrtx|rgb128", "newton_steel|ovrtx|rgb256", "newton_steel|ovrtx|rgb64", "newton_steel|ovrtx|semantic_segmentation128", "newton_steel|ovrtx|semantic_segmentation256", "newton_steel|ovrtx|semantic_segmentation64", "newton_steel|ovrtx|shapes", "newton_steel|ovrtx|simple_shading_constant_diffuse128", "newton_steel|ovrtx|simple_shading_constant_diffuse256", "newton_steel|ovrtx|simple_shading_constant_diffuse64", "newton_steel|ovrtx|simple_shading_diffuse_mdl128", "newton_steel|ovrtx|simple_shading_diffuse_mdl256", "newton_steel|ovrtx|simple_shading_diffuse_mdl64", "newton_steel|ovrtx|simple_shading_full_mdl128", "newton_steel|ovrtx|simple_shading_full_mdl256", "newton_steel|ovrtx|simple_shading_full_mdl64", "newton_steel|ovrtx|simready", "newton_steel|ovrtx|single_camera"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx||albedo128", "ovphysx||albedo256", "ovphysx||albedo64", "ovphysx||cube", "ovphysx||depth128", "ovphysx||depth256", "ovphysx||depth64", "ovphysx||duo_camera", "ovphysx||raycaster_depth128", "ovphysx||raycaster_depth256", "ovphysx||raycaster_depth64", "ovphysx||rgb128", "ovphysx||rgb256", "ovphysx||rgb64", "ovphysx||semantic_segmentation128", "ovphysx||semantic_segmentation256", "ovphysx||semantic_segmentation64", "ovphysx||shapes", "ovphysx||simready", "ovphysx||single_camera", "ovphysx|newton_warp|", "ovphysx|newton_warp|albedo128", "ovphysx|newton_warp|albedo256", "ovphysx|newton_warp|albedo64", "ovphysx|newton_warp|cube", "ovphysx|newton_warp|depth128", "ovphysx|newton_warp|depth256", "ovphysx|newton_warp|depth64", "ovphysx|newton_warp|duo_camera", "ovphysx|newton_warp|rgb128", "ovphysx|newton_warp|rgb256", "ovphysx|newton_warp|rgb64", "ovphysx|newton_warp|semantic_segmentation128", "ovphysx|newton_warp|semantic_segmentation256", "ovphysx|newton_warp|semantic_segmentation64", "ovphysx|newton_warp|shapes", "ovphysx|newton_warp|simready", "ovphysx|newton_warp|single_camera"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|", "ovphysx|newton_optix|albedo128", "ovphysx|newton_optix|albedo256", "ovphysx|newton_optix|albedo64", "ovphysx|newton_optix|cube", "ovphysx|newton_optix|depth128", "ovphysx|newton_optix|depth256", "ovphysx|newton_optix|depth64", "ovphysx|newton_optix|duo_camera", "ovphysx|newton_optix|rgb128", "ovphysx|newton_optix|rgb256", "ovphysx|newton_optix|rgb64", "ovphysx|newton_optix|semantic_segmentation128", "ovphysx|newton_optix|semantic_segmentation256", "ovphysx|newton_optix|semantic_segmentation64", "ovphysx|newton_optix|shapes", "ovphysx|newton_optix|simready", "ovphysx|newton_optix|single_camera"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|", "ovphysx|ovrtx|albedo128", "ovphysx|ovrtx|albedo256", "ovphysx|ovrtx|albedo64", "ovphysx|ovrtx|cube", "ovphysx|ovrtx|depth128", "ovphysx|ovrtx|depth256", "ovphysx|ovrtx|depth64", "ovphysx|ovrtx|duo_camera", "ovphysx|ovrtx|rgb128", "ovphysx|ovrtx|rgb256", "ovphysx|ovrtx|rgb64", "ovphysx|ovrtx|semantic_segmentation128", "ovphysx|ovrtx|semantic_segmentation256", "ovphysx|ovrtx|semantic_segmentation64", "ovphysx|ovrtx|shapes", "ovphysx|ovrtx|simple_shading_constant_diffuse128", "ovphysx|ovrtx|simple_shading_constant_diffuse256", "ovphysx|ovrtx|simple_shading_constant_diffuse64", "ovphysx|ovrtx|simple_shading_diffuse_mdl128", "ovphysx|ovrtx|simple_shading_diffuse_mdl256", "ovphysx|ovrtx|simple_shading_diffuse_mdl64", "ovphysx|ovrtx|simple_shading_full_mdl128", "ovphysx|ovrtx|simple_shading_full_mdl256", "ovphysx|ovrtx|simple_shading_full_mdl64", "ovphysx|ovrtx|simready", "ovphysx|ovrtx|single_camera"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Shadow-Handover-Direct", "rl_games,rsl_rl,skrl", "newton_mjwarp,ovphysx", "", "", "environment-previews/shadow_hand_over.jpg", {}, {"skrl": "MAPPO"}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Shadow-Handover", "rsl_rl", "newton_mjwarp,ovphysx", "", "randomized", "environment-previews/shadow_hand_over.jpg", {}, {}, {"newton_mjwarp||": [], "newton_mjwarp||randomized": [], "ovphysx||": ["ovphysx"], "ovphysx||randomized": ["ovphysx"], "||": [], "||randomized": []}, [], "", [[["||", "||randomized", "newton_mjwarp||", "newton_mjwarp||randomized"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||randomized"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Stack-Cube-Franka-Camera-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "newton_optix,newton_warp,ovrtx", "", "environment-previews/franka_stack.jpg", {}, {}, {"newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp||": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_warp|": [], "|ovrtx|": ["ovrtx"], "||": []}, [], "", [[["||", "|newton_warp|", "newton_mjwarp||", "newton_mjwarp|newton_warp|"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "newton_mjwarp|newton_optix|"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "newton_mjwarp|ovrtx|"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Stack-Cube-Franka-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-AnymalD", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/anymal_d_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-AnymalD-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/anymal_d_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "Isaac-Velocity-Flat-AnymalD", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-Cassie", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/cassie_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-Cassie-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/cassie_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "Isaac-Velocity-Flat-Cassie", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-G1", "rsl_rl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/g1_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-G1-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/g1_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "Isaac-Velocity-Flat-G1", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-H1", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/h1_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-H1-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/h1_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "Isaac-Velocity-Flat-H1", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-H2", "rsl_rl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-MicroDuck-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/microduck_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-UnitreeGo2", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/go2_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-UnitreeGo2-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/go2_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "Isaac-Velocity-Flat-UnitreeGo2", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Flat-WalkStand-UnitreeGo2-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Rough-AnymalD", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/anymal_d_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Rough-Cassie", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/cassie_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Rough-G1", "rsl_rl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/g1_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Rough-G1-29DoF", "rsl_rl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/g1_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Rough-G1-Depth-Student", "rsl_rl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "newton_optix,newton_warp,ovrtx", "", "environments/previews/locomotion/g1_rough.jpg", {}, {}, {"newton_kamino|newton_optix|": ["optix"], "newton_kamino|newton_warp|": [], "newton_kamino|ovrtx|": ["ovrtx"], "newton_kamino||": [], "newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp||": [], "newton_steel|newton_optix|": ["optix"], "newton_steel|newton_warp|": [], "newton_steel|ovrtx|": ["ovrtx"], "newton_steel||": [], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx"], "|newton_optix|": ["optix"], "|newton_warp|": [], "|ovrtx|": ["ovrtx"], "||": []}, ["rsl_rl"], "", [[["||", "|newton_warp|", "newton_kamino||", "newton_kamino|newton_warp|", "newton_mjwarp||", "newton_mjwarp|newton_warp|", "newton_steel||", "newton_steel|newton_warp|"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["|newton_optix|", "newton_kamino|newton_optix|", "newton_mjwarp|newton_optix|", "newton_steel|newton_optix|"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["|ovrtx|", "newton_kamino|ovrtx|", "newton_mjwarp|ovrtx|", "newton_steel|ovrtx|"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["Isaac-Velocity-Rough-H1", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/h1_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Rough-H2", "rsl_rl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["Isaac-Velocity-Rough-UnitreeGo2", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/go2_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Assemble-Trocar-G129-Dex3", "rlinf", "newton_mjwarp,ovphysx", "", "", "environments/previews/manipulation/g1_assemble_trocar.jpg", {}, {}, {"newton_mjwarp||": ["ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}], [["newton_mjwarp||"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}]]],
            ["IsaacContrib-AutoMate-Assembly-Direct", "rl_games", "", "", "", "environment-previews/automate_assembly.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-AutoMate-Disassembly-Direct", "rl_games", "", "", "", "environment-previews/automate_disassembly.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Cartpole-Camera-Showcase-Direct", "skrl", "", "", "box_box,box_discrete,box_multidiscrete,dict_box,dict_discrete,dict_multidiscrete,tuple_box,tuple_discrete,tuple_multidiscrete", "", {}, {}, {"||": ["ovphysx", "ovrtx"], "||box_box": ["ovphysx", "ovrtx"], "||box_discrete": ["ovphysx", "ovrtx"], "||box_multidiscrete": ["ovphysx", "ovrtx"], "||dict_box": ["ovphysx", "ovrtx"], "||dict_discrete": ["ovphysx", "ovrtx"], "||dict_multidiscrete": ["ovphysx", "ovrtx"], "||tuple_box": ["ovphysx", "ovrtx"], "||tuple_discrete": ["ovphysx", "ovrtx"], "||tuple_multidiscrete": ["ovphysx", "ovrtx"]}, [], "", [[["||", "||box_box", "||box_discrete", "||box_multidiscrete", "||dict_box", "||dict_discrete", "||dict_multidiscrete", "||tuple_box", "||tuple_discrete", "||tuple_multidiscrete"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["IsaacContrib-Cartpole-Lidar-Direct", "rl_games,rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/classic/cartpole.jpg", {}, {}, {"newton_kamino||": ["ovrtx"], "newton_mjwarp||": ["ovrtx"], "newton_steel||": ["ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "||": ["ovrtx"]}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["IsaacContrib-Cartpole-Lidar", "rl_games,rsl_rl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/classic/cartpole.jpg", {}, {}, {"newton_kamino||": ["ovrtx"], "newton_mjwarp||": ["ovrtx"], "newton_steel||": ["ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "||": ["ovrtx"]}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["ovphysx||"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["IsaacContrib-Cartpole-Showcase-Direct", "skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "box_box,box_discrete,box_multidiscrete,dict_box,dict_discrete,dict_multidiscrete,discrete_box,discrete_discrete,discrete_multidiscrete,multidiscrete_box,multidiscrete_discrete,multidiscrete_multidiscrete,tuple_box,tuple_discrete,tuple_multidiscrete", "environment-previews/cartpole.jpg", {}, {}, {"newton_kamino||": [], "newton_kamino||box_box": [], "newton_kamino||box_discrete": [], "newton_kamino||box_multidiscrete": [], "newton_kamino||dict_box": [], "newton_kamino||dict_discrete": [], "newton_kamino||dict_multidiscrete": [], "newton_kamino||discrete_box": [], "newton_kamino||discrete_discrete": [], "newton_kamino||discrete_multidiscrete": [], "newton_kamino||multidiscrete_box": [], "newton_kamino||multidiscrete_discrete": [], "newton_kamino||multidiscrete_multidiscrete": [], "newton_kamino||tuple_box": [], "newton_kamino||tuple_discrete": [], "newton_kamino||tuple_multidiscrete": [], "newton_mjwarp||": [], "newton_mjwarp||box_box": [], "newton_mjwarp||box_discrete": [], "newton_mjwarp||box_multidiscrete": [], "newton_mjwarp||dict_box": [], "newton_mjwarp||dict_discrete": [], "newton_mjwarp||dict_multidiscrete": [], "newton_mjwarp||discrete_box": [], "newton_mjwarp||discrete_discrete": [], "newton_mjwarp||discrete_multidiscrete": [], "newton_mjwarp||multidiscrete_box": [], "newton_mjwarp||multidiscrete_discrete": [], "newton_mjwarp||multidiscrete_multidiscrete": [], "newton_mjwarp||tuple_box": [], "newton_mjwarp||tuple_discrete": [], "newton_mjwarp||tuple_multidiscrete": [], "newton_steel||": [], "newton_steel||box_box": [], "newton_steel||box_discrete": [], "newton_steel||box_multidiscrete": [], "newton_steel||dict_box": [], "newton_steel||dict_discrete": [], "newton_steel||dict_multidiscrete": [], "newton_steel||discrete_box": [], "newton_steel||discrete_discrete": [], "newton_steel||discrete_multidiscrete": [], "newton_steel||multidiscrete_box": [], "newton_steel||multidiscrete_discrete": [], "newton_steel||multidiscrete_multidiscrete": [], "newton_steel||tuple_box": [], "newton_steel||tuple_discrete": [], "newton_steel||tuple_multidiscrete": [], "ovphysx||": ["ovphysx"], "ovphysx||box_box": ["ovphysx"], "ovphysx||box_discrete": ["ovphysx"], "ovphysx||box_multidiscrete": ["ovphysx"], "ovphysx||dict_box": ["ovphysx"], "ovphysx||dict_discrete": ["ovphysx"], "ovphysx||dict_multidiscrete": ["ovphysx"], "ovphysx||discrete_box": ["ovphysx"], "ovphysx||discrete_discrete": ["ovphysx"], "ovphysx||discrete_multidiscrete": ["ovphysx"], "ovphysx||multidiscrete_box": ["ovphysx"], "ovphysx||multidiscrete_discrete": ["ovphysx"], "ovphysx||multidiscrete_multidiscrete": ["ovphysx"], "ovphysx||tuple_box": ["ovphysx"], "ovphysx||tuple_discrete": ["ovphysx"], "ovphysx||tuple_multidiscrete": ["ovphysx"], "||": [], "||box_box": [], "||box_discrete": [], "||box_multidiscrete": [], "||dict_box": [], "||dict_discrete": [], "||dict_multidiscrete": [], "||discrete_box": [], "||discrete_discrete": [], "||discrete_multidiscrete": [], "||multidiscrete_box": [], "||multidiscrete_discrete": [], "||multidiscrete_multidiscrete": [], "||tuple_box": [], "||tuple_discrete": [], "||tuple_multidiscrete": []}, [], "", [[["||", "||box_box", "||box_discrete", "||box_multidiscrete", "||dict_box", "||dict_discrete", "||dict_multidiscrete", "||discrete_box", "||discrete_discrete", "||discrete_multidiscrete", "||multidiscrete_box", "||multidiscrete_discrete", "||multidiscrete_multidiscrete", "||tuple_box", "||tuple_discrete", "||tuple_multidiscrete", "newton_kamino||", "newton_kamino||box_box", "newton_kamino||box_discrete", "newton_kamino||box_multidiscrete", "newton_kamino||dict_box", "newton_kamino||dict_discrete", "newton_kamino||dict_multidiscrete", "newton_kamino||discrete_box", "newton_kamino||discrete_discrete", "newton_kamino||discrete_multidiscrete", "newton_kamino||multidiscrete_box", "newton_kamino||multidiscrete_discrete", "newton_kamino||multidiscrete_multidiscrete", "newton_kamino||tuple_box", "newton_kamino||tuple_discrete", "newton_kamino||tuple_multidiscrete", "newton_mjwarp||", "newton_mjwarp||box_box", "newton_mjwarp||box_discrete", "newton_mjwarp||box_multidiscrete", "newton_mjwarp||dict_box", "newton_mjwarp||dict_discrete", "newton_mjwarp||dict_multidiscrete", "newton_mjwarp||discrete_box", "newton_mjwarp||discrete_discrete", "newton_mjwarp||discrete_multidiscrete", "newton_mjwarp||multidiscrete_box", "newton_mjwarp||multidiscrete_discrete", "newton_mjwarp||multidiscrete_multidiscrete", "newton_mjwarp||tuple_box", "newton_mjwarp||tuple_discrete", "newton_mjwarp||tuple_multidiscrete", "newton_steel||", "newton_steel||box_box", "newton_steel||box_discrete", "newton_steel||box_multidiscrete", "newton_steel||dict_box", "newton_steel||dict_discrete", "newton_steel||dict_multidiscrete", "newton_steel||discrete_box", "newton_steel||discrete_discrete", "newton_steel||discrete_multidiscrete", "newton_steel||multidiscrete_box", "newton_steel||multidiscrete_discrete", "newton_steel||multidiscrete_multidiscrete", "newton_steel||tuple_box", "newton_steel||tuple_discrete", "newton_steel||tuple_multidiscrete"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||box_box", "ovphysx||box_discrete", "ovphysx||box_multidiscrete", "ovphysx||dict_box", "ovphysx||dict_discrete", "ovphysx||dict_multidiscrete", "ovphysx||discrete_box", "ovphysx||discrete_discrete", "ovphysx||discrete_multidiscrete", "ovphysx||multidiscrete_box", "ovphysx||multidiscrete_discrete", "ovphysx||multidiscrete_multidiscrete", "ovphysx||tuple_box", "ovphysx||tuple_discrete", "ovphysx||tuple_multidiscrete"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-GearAssembly-Rizon4s-Grav", "rsl_rl", "", "", "", "environment-previews/rizon4s_gear_assembly.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-GearAssembly-Rizon4s-Grav-ROS-Inference", "rsl_rl", "", "", "", "environment-previews/rizon4s_gear_assembly.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-GearAssembly-UR10e-2F140", "rsl_rl", "", "", "", "environment-previews/ur10e_2f140_gear_assembly.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-GearAssembly-UR10e-2F140-ROS-Inference", "rsl_rl", "", "", "", "environment-previews/ur10e_2f140_gear_assembly.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-GearAssembly-UR10e-2F85", "rsl_rl", "", "", "", "environment-previews/ur10e_2f85_gear_assembly.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-GearAssembly-UR10e-2F85-ROS-Inference", "rsl_rl", "", "", "", "environment-previews/ur10e_2f85_gear_assembly.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-Reach-Rizon4s", "rsl_rl", "", "", "", "environment-previews/rizon4s_reach.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-Reach-Rizon4s-ROS-Inference", "rsl_rl", "", "", "", "environment-previews/rizon4s_reach.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-Reach-UR10e", "rsl_rl", "", "", "", "environment-previews/ur10e_reach.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Deploy-Reach-UR10e-ROS-Inference", "rsl_rl", "", "", "", "environment-previews/ur10e_reach.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-DrLegs-HoldPose", "rsl_rl", "newton_kamino,ovphysx", "", "", "environment-previews/dr_legs.jpg", {}, {}, {"newton_kamino||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-DrLegs-Walk", "rsl_rl", "newton_kamino,ovphysx", "", "", "environment-previews/dr_legs.jpg", {}, {}, {"newton_kamino||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-ExhaustPipe-GR1T2-Pink-IK-Abs", "", "", "", "", "environment-previews/gr1_exhaust_pipe.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Factory-GearMesh-Direct", "rl_games", "", "", "", "environment-previews/gear_mesh.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Factory-NutThread-Direct", "rl_games", "", "", "", "environment-previews/nut_thread.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Factory-PegInsert-Direct", "rl_games", "", "", "", "environment-previews/peg_insert.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Forge-GearMesh-Direct", "rl_games", "", "", "", "environment-previews/gear_mesh.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Forge-NutThread-Direct", "rl_games", "", "", "", "environment-previews/nut_thread.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Forge-PegInsert-Direct", "rl_games", "", "", "", "environment-previews/peg_insert.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Franka-Pour", "rsl_rl", "", "", "", "environment-previews/franka_pour.jpg", {}, {}, {"||": []}, [], "", [[["||"], {"none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-G1-Terrain", "", "newton_mjwarp,ovphysx", "", "granular,platforms,ramps", "", {}, {}, {"newton_mjwarp||": [], "newton_mjwarp||granular": [], "newton_mjwarp||platforms": [], "newton_mjwarp||ramps": [], "ovphysx||": ["ovphysx"], "ovphysx||platforms": ["ovphysx"], "ovphysx||ramps": ["ovphysx"], "||": [], "||granular": [], "||platforms": [], "||ramps": []}, [], "", [[["||", "||granular", "||platforms", "||ramps", "newton_mjwarp||", "newton_mjwarp||granular", "newton_mjwarp||platforms", "newton_mjwarp||ramps"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||", "ovphysx||platforms", "ovphysx||ramps"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Humanoid-AMP-Dance-Direct", "skrl", "", "", "", "environment-previews/humanoid_amp.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Humanoid-AMP-Run-Direct", "skrl", "", "", "", "environment-previews/humanoid_amp.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Humanoid-AMP-Walk-Direct", "skrl", "", "", "", "environment-previews/humanoid_amp.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Keyboard-SO101", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/so101_keyboard.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Lift-Cube-Franka", "rl_games,rsl_rl,skrl,sb3", "", "", "", "environment-previews/franka_lift.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Lift-Cube-Franka-IK-Abs", "", "", "", "", "environment-previews/franka_lift.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Lift-Cube-Franka-IK-Rel", "", "", "", "", "environment-previews/franka_lift.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Lift-Cube-OpenArm", "rl_games,rsl_rl", "", "", "", "environment-previews/openarm_uni_lift.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Multitask-Manipulation", "rsl_rl", "", "", "", "environment-previews/multitask_manipulation.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-NIST-Franka", "rsl_rl", "", "", "", "environment-previews/nist_franka.jpg", {}, {}, {"||": []}, [], "", [[["||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Navigation-Flat-AnymalC", "rsl_rl,skrl", "", "", "", "environment-previews/anymal_c_nav.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-NutPour-GR1T2-Pink-IK-Abs", "", "", "", "", "environment-previews/gr1_nut_pour.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Open-Drawer-Franka-IK-Abs", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/franka_open_drawer.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Open-Drawer-Franka-IK-Rel", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/franka_open_drawer.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Open-Drawer-OpenArm", "rl_games,rsl_rl", "", "", "", "environment-previews/openarm_uni_open_drawer.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Pack-AGX-Orin-H2-Sharpa", "rlinf", "", "", "", "", {}, {}, {"||": ["ovphysx", "ovrtx"]}, [], "", [[["||"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["IsaacContrib-Pick-And-Place-Apple-H2-Sharpa", "rlinf", "", "", "", "", {}, {}, {"||": ["ovphysx", "ovrtx"]}, [], "", [[["||"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs", "", "newton_mjwarp,ovphysx", "newton_optix,newton_warp,ovrtx", "rgb", "environment-previews/g1_pick_place_fixed_base.jpg", {}, {}, {"newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_optix|rgb": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|newton_warp|rgb": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp|ovrtx|rgb": ["ovrtx"], "newton_mjwarp||": ["ovrtx"], "newton_mjwarp||rgb": ["ovrtx"], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_optix|rgb": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|newton_warp|rgb": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx|ovrtx|rgb": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "ovphysx||rgb": ["ovphysx", "ovrtx"], "|newton_optix|": ["optix", "ovphysx"], "|newton_optix|rgb": ["optix", "ovphysx"], "|newton_warp|": ["ovphysx"], "|newton_warp|rgb": ["ovphysx"], "|ovrtx|": ["ovphysx", "ovrtx"], "|ovrtx|rgb": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"], "||rgb": ["ovphysx", "ovrtx"]}, [], "", [[["||", "||rgb", "|ovrtx|", "|ovrtx|rgb", "ovphysx||", "ovphysx||rgb", "ovphysx|ovrtx|", "ovphysx|ovrtx|rgb"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}], [["|newton_optix|", "|newton_optix|rgb", "ovphysx|newton_optix|", "ovphysx|newton_optix|rgb"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["|newton_warp|", "|newton_warp|rgb", "ovphysx|newton_warp|", "ovphysx|newton_warp|rgb"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_mjwarp||", "newton_mjwarp||rgb", "newton_mjwarp|ovrtx|", "newton_mjwarp|ovrtx|rgb"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["newton_mjwarp|newton_optix|", "newton_mjwarp|newton_optix|rgb"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["newton_mjwarp|newton_warp|", "newton_mjwarp|newton_warp|rgb"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-PickPlace-G1-InspireFTP-Abs", "", "", "", "", "environment-previews/g1_pick_place.jpg", {}, {}, {"||": ["isaacsim"]}, [], "", [[["||"], {"newton": ["isaacsim"], "none": ["isaacsim"], "rerun": ["isaacsim", "rerun"], "viser": ["isaacsim", "viser"]}]]],
            ["IsaacContrib-PickPlace-GR1T2-Abs", "", "newton_mjwarp,ovphysx", "newton_optix,newton_warp,ovrtx", "", "environment-previews/gr_1_pick_place.jpg", {}, {}, {"newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp||": ["ovrtx"], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "|newton_optix|": ["optix", "ovphysx"], "|newton_warp|": ["ovphysx"], "|ovrtx|": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "|ovrtx|", "ovphysx||", "ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}], [["|newton_optix|", "ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["|newton_warp|", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_mjwarp||", "newton_mjwarp|ovrtx|"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["newton_mjwarp|newton_optix|"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["newton_mjwarp|newton_warp|"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs", "", "newton_mjwarp,ovphysx", "", "", "environment-previews/gr_1_pick_place_waist.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-PickPlace-Locomanipulation-G1-Abs", "", "newton_mjwarp,ovphysx", "newton_optix,newton_warp,ovrtx", "", "environment-previews/g1_pick_place_locomanipulation.jpg", {}, {}, {"newton_mjwarp|newton_optix|": ["optix"], "newton_mjwarp|newton_warp|": [], "newton_mjwarp|ovrtx|": ["ovrtx"], "newton_mjwarp||": ["ovrtx"], "ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "|newton_optix|": ["optix", "ovphysx"], "|newton_warp|": ["ovphysx"], "|ovrtx|": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "|ovrtx|", "ovphysx||", "ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}], [["|newton_optix|", "ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["|newton_warp|", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_mjwarp||", "newton_mjwarp|ovrtx|"], {"newton": ["ovrtx"], "none": ["ovrtx"], "rerun": ["ovrtx", "rerun"], "viser": ["ovrtx", "viser"]}], [["newton_mjwarp|newton_optix|"], {"newton": ["optix"], "none": ["optix"], "rerun": ["optix", "rerun"], "viser": ["optix", "viser"]}], [["newton_mjwarp|newton_warp|"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Place-Mug-Agibot-Left-Arm-IK-Rel", "", "ovphysx", "", "", "environment-previews/agibot_place_mug.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Place-Mug-Agibot-Left-Arm-RmpFlow", "", "ovphysx", "", "", "environment-previews/agibot_place_mug.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel", "", "ovphysx", "", "", "environment-previews/agibot_place_toy.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-RmpFlow", "", "ovphysx", "", "", "environment-previews/agibot_place_toy.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Reach-OneRobotics-A1", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/onerobotics_a1_reach.jpg", {}, {}, {"newton_mjwarp||": ["importers"], "newton_steel||": ["importers"], "ovphysx||": ["importers", "ovphysx"], "||": ["importers"]}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": ["importers"], "none": ["importers"], "rerun": ["importers", "rerun"], "viser": ["importers", "viser"]}], [["ovphysx||"], {"newton": ["importers", "ovphysx"], "none": ["importers", "ovphysx"], "rerun": ["importers", "ovphysx", "rerun"], "viser": ["importers", "ovphysx", "viser"]}]]],
            ["IsaacContrib-Reach-OneRobotics-A1-Bimanual", "rsl_rl", "newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/onerobotics_a1_bimanual_reach.jpg", {}, {}, {"newton_mjwarp||": ["importers"], "newton_steel||": ["importers"], "ovphysx||": ["importers", "ovphysx"], "||": ["importers"]}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": ["importers"], "none": ["importers"], "rerun": ["importers", "rerun"], "viser": ["importers", "viser"]}], [["ovphysx||"], {"newton": ["importers", "ovphysx"], "none": ["importers", "ovphysx"], "rerun": ["importers", "ovphysx", "rerun"], "viser": ["importers", "ovphysx", "viser"]}]]],
            ["IsaacContrib-Reach-OpenArm", "rl_games,rsl_rl,skrl", "", "", "", "environment-previews/openarm_uni_reach.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Reach-OpenArmBi", "rl_games,rsl_rl", "", "", "", "environment-previews/openarm_bi_reach.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Reorient-Cube-Shadow-OpenAI-FF-Direct", "rl_games,rsl_rl,skrl", "newton_mjwarp,ovphysx", "", "", "environment-previews/shadow_cube.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Reorient-Cube-Shadow-OpenAI-LSTM-Direct", "rl_games,rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/shadow_cube.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Shoelace-DualFranka", "rsl_rl", "", "", "", "environment-previews/shoelace_dual_franka.jpg", {}, {}, {"||": []}, [], "", [[["||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Stack-Cube-Bin-Franka-IK-Rel-Mimic", "", "ovphysx", "", "", "environment-previews/franka_bin_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-BlueGreen-Franka-IK-Rel", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-BlueGreenRed-Franka-IK-Rel", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Franka", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Franka-IK-Abs", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Franka-IK-Rel", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Franka-IK-Rel-Blueprint", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Franka-IK-Rel-Skillgen", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor-Cosmos", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel", "", "ovphysx", "", "", "environment-previews/galbot_stack_cube.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow", "", "ovphysx", "", "", "environment-previews/galbot_stack_cube.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor", "", "ovphysx", "newton_optix,newton_warp,ovrtx", "", "environment-previews/galbot_stack_cube.jpg", {}, {}, {"ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "|newton_optix|": ["optix", "ovphysx"], "|newton_warp|": ["ovphysx"], "|ovrtx|": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "|ovrtx|", "ovphysx||", "ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}], [["|newton_optix|", "ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["|newton_warp|", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel", "", "ovphysx", "newton_optix,newton_warp,ovrtx", "", "environment-previews/galbot_stack_cube.jpg", {}, {}, {"ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "|newton_optix|": ["optix", "ovphysx"], "|newton_warp|": ["ovphysx"], "|ovrtx|": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "|ovrtx|", "ovphysx||", "ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}], [["|newton_optix|", "ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["|newton_warp|", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-Joint-Position", "", "ovphysx", "newton_optix,newton_warp,ovrtx", "", "environment-previews/galbot_stack_cube.jpg", {}, {}, {"ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "|newton_optix|": ["optix", "ovphysx"], "|newton_warp|": ["ovphysx"], "|ovrtx|": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "|ovrtx|", "ovphysx||", "ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}], [["|newton_optix|", "ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["|newton_warp|", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-RmpFlow", "", "ovphysx", "newton_optix,newton_warp,ovrtx", "", "environment-previews/galbot_stack_cube.jpg", {}, {}, {"ovphysx|newton_optix|": ["optix", "ovphysx"], "ovphysx|newton_warp|": ["ovphysx"], "ovphysx|ovrtx|": ["ovphysx", "ovrtx"], "ovphysx||": ["ovphysx", "ovrtx"], "|newton_optix|": ["optix", "ovphysx"], "|newton_warp|": ["ovphysx"], "|ovrtx|": ["ovphysx", "ovrtx"], "||": ["ovphysx", "ovrtx"]}, [], "", [[["||", "|ovrtx|", "ovphysx||", "ovphysx|ovrtx|"], {"newton": ["ovphysx", "ovrtx"], "none": ["ovphysx", "ovrtx"], "rerun": ["ovphysx", "ovrtx", "rerun"], "viser": ["ovphysx", "ovrtx", "viser"]}], [["|newton_optix|", "ovphysx|newton_optix|"], {"newton": ["optix", "ovphysx"], "none": ["optix", "ovphysx"], "rerun": ["optix", "ovphysx", "rerun"], "viser": ["optix", "ovphysx", "viser"]}], [["|newton_warp|", "ovphysx|newton_warp|"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Rel", "", "", "", "", "environment-previews/galbot_right_suction_stack.jpg", {}, {}, {"||": []}, [], "", [[["||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow", "", "", "", "", "environment-previews/galbot_right_suction_stack.jpg", {}, {}, {"||": ["isaacsim"]}, [], "", [[["||"], {"newton": ["isaacsim"], "none": ["isaacsim"], "rerun": ["isaacsim", "rerun"], "viser": ["isaacsim", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Instance-Randomize-Franka", "", "", "", "", "environment-previews/franka_instance_randomize_stack.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-Instance-Randomize-Franka-IK-Rel", "", "", "", "", "environment-previews/franka_instance_randomize_stack.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-RedGreen-Franka-IK-Rel", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-RedGreenBlue-Franka-IK-Rel", "", "ovphysx", "", "", "environment-previews/franka_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-SO101-IK-Abs-v0", "", "ovphysx", "", "", "environment-previews/so101_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-SO101-Joint-Teleop-v0", "", "ovphysx", "", "", "environment-previews/so101_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-SO101-v0", "", "ovphysx", "", "", "environment-previews/so101_stack.jpg", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Stack-Cube-UR10-Long-Suction-IK-Rel", "", "", "", "", "environment-previews/ur10_stack_surface_gripper.jpg", {}, {}, {"||": []}, [], "", [[["||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Stack-Cube-UR10-Short-Suction-IK-Rel", "", "", "", "", "environment-previews/ur10_stack_surface_gripper.jpg", {}, {}, {"||": []}, [], "", [[["||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-TableTop-PickPlace-Franka", "", "newton_mjwarp,newton_steel", "", "", "environment-previews/heterogeneous_tabletop.jpg", {}, {}, {"newton_mjwarp||": [], "newton_steel||": [], "||": []}, [], "", [[["||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Tracking-LocoManip-Digit", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/agility_digit_loco_manip.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-UR10-Particle-Push", "rsl_rl", "", "", "", "environment-previews/ur10_particle_push.jpg", {}, {}, {"||": []}, [], "", [[["||"], {"none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Flat-AnymalB", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/anymal_b_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Flat-AnymalB-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/anymal_b_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "IsaacContrib-Velocity-Flat-AnymalB", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Flat-AnymalC-Direct", "rl_games,rsl_rl,skrl", "", "", "", "environment-previews/anymal_c_flat.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Flat-AnymalC", "rl_games,rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/anymal_c_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Flat-AnymalC-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/anymal_c_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "IsaacContrib-Velocity-Flat-AnymalC", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Flat-Digit", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/agility_digit_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Flat-MicroDuck", "rsl_rl", "", "", "backlash", "environment-previews/microduck_flat.jpg", {}, {}, {"||": [], "||backlash": []}, [], "", [[["||", "||backlash"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Flat-Spot", "rsl_rl,skrl", "newton_mjwarp,ovphysx", "", "", "environments/previews/locomotion/spot_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Flat-UnitreeA1", "rsl_rl,skrl,sb3", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/a1_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Flat-UnitreeA1-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/a1_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "IsaacContrib-Velocity-Flat-UnitreeA1", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Flat-UnitreeGo1", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environment-previews/go1_flat.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Flat-UnitreeGo1-MDP2", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environment-previews/go1_flat.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "IsaacContrib-Velocity-Flat-UnitreeGo1", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Rough-AnymalB", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/anymal_b_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Rough-AnymalC-Direct", "rl_games,rsl_rl,skrl", "", "", "", "environments/previews/locomotion/anymal_c_rough.jpg", {}, {}, {"||": ["ovphysx"]}, [], "", [[["||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Rough-AnymalC", "rl_games,rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/anymal_c_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Rough-Asimov1", "rsl_rl", "ovphysx", "", "", "", {}, {}, {"ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Rough-Digit", "rsl_rl", "newton_mjwarp,ovphysx", "", "", "environments/previews/locomotion/agility_digit_rough.jpg", {}, {}, {"newton_mjwarp||": [], "ovphysx||": ["ovphysx"], "||": ["ovphysx"]}, [], "", [[["||", "ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}], [["newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Rough-MicroDuck", "rsl_rl", "", "", "backlash", "environment-previews/microduck_flat.jpg", {}, {}, {"||": [], "||backlash": []}, [], "", [[["||", "||backlash"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
            ["IsaacContrib-Velocity-Rough-UnitreeA1", "rsl_rl,skrl,sb3", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/a1_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Rough-UnitreeGo1", "rsl_rl,skrl", "newton_kamino,newton_mjwarp,newton_steel,ovphysx", "", "", "environments/previews/locomotion/go1_rough.jpg", {}, {}, {"newton_kamino||": [], "newton_mjwarp||": [], "newton_steel||": [], "ovphysx||": ["ovphysx"], "||": []}, [], "", [[["||", "newton_kamino||", "newton_mjwarp||", "newton_steel||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}], [["ovphysx||"], {"newton": ["ovphysx"], "none": ["ovphysx"], "rerun": ["ovphysx", "rerun"], "viser": ["ovphysx", "viser"]}]]],
            ["IsaacContrib-Velocity-Trail-AnymalD-MDP2", "rsl_rl", "newton_mjwarp", "", "", "", {}, {}, {"newton_mjwarp||": [], "||": []}, [], "", [[["||", "newton_mjwarp||"], {"newton": [], "none": [], "rerun": ["rerun"], "viser": ["viser"]}]]],
        ];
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
        pretrainedCheckpointTask = "",
        visualizerRuns = [],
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
        pretrainedCheckpointTask: pretrainedCheckpointTask || task,
        visualizerRuns: new Map(visualizerRuns.flatMap(([runs, choices]) => runs.map((run) => [run, choices]))),
    }));

    const builder = document.querySelector("[data-environment-browser]");
    const preview = document.querySelector("[data-environment-preview]");
    const taskBrowser = document.querySelector("[data-environment-tasks]");
    const benchmarks = document.querySelector("[data-environment-benchmarks]");
    if (!builder || !preview || !taskBrowser) {
        return;
    }

    const fields = Object.fromEntries(
        [...builder.querySelectorAll("[data-environment-field]")].map((field) => [field.dataset.environmentField, field])
    );
    const commandOutput = builder.querySelector("[data-command-output]");
    const nonRlNote = builder.querySelector("[data-non-rl-note]");
    const optixNote = builder.querySelector("[data-optix-note]");
    const copyButton = builder.querySelector("[data-copy-command]");
    const copyStatus = builder.querySelector("[data-copy-status]");
    const modeButtons = [...builder.querySelectorAll("[data-command-mode]")];
    const scopeButtons = [...taskBrowser.querySelectorAll("[data-task-scope]")];
    const taskList = taskBrowser.querySelector("[data-task-list]");
    const taskSearch = taskBrowser.querySelector("[data-task-search]");
    const taskCategory = taskBrowser.querySelector("[data-task-category]");
    const taskCount = taskBrowser.querySelector("[data-task-count]");
    const taskEmpty = taskBrowser.querySelector("[data-task-empty]");
    const taskCardRefreshers = new WeakMap();
    const state = {
        mode: "train",
        scope: "core",
        task: "Isaac-Cartpole",
        benchmarkWorkload: "collection",
        benchmarkChannel: "develop",
    };
    const rlLibraryExtras = {rl_games: "rl-games", sb3: "sb3", skrl: "skrl", rlinf: "rlinf", torchrl: "torchrl"};
    let benchmarkRows = [];
    const benchmarkErrors = new Set();

    const categoryFor = (task) => {
        if (/Velocity|Navigation|TrackPosition|Locomanip|Humanoid/.test(task)) {
            return "locomotion";
        }
        if (/Lift|Reach|Reorient|Drawer|Handover|Keyboard|Assemble|Assembly|Factory|NIST|Forge|Stack|PickPlace|Place|Particle|Cabinet|Gear|Trocar/.test(task)) {
            return "manipulation";
        }
        return "classic";
    };

    // Direct/camera/MDP2 variants of the same task are folded into a single card; this only strips
    // exact trailing suffixes, so unrelated tasks that merely contain "Camera"/"Direct"/"MDP2"
    // elsewhere in their name are never merged.
    const variantOrder = ["manager", "direct", "camera", "direct-camera", "mdp2"];
    const variantLabels = {manager: "Manager", direct: "Direct", camera: "Camera", "direct-camera": "Direct-Camera", mdp2: "MDP2"};
    const variantOf = (task) => {
        if (task.endsWith("-MDP2")) {
            return "mdp2";
        }
        if (task.endsWith("-Camera-Direct")) {
            return "direct-camera";
        }
        if (task.endsWith("-Direct")) {
            return "direct";
        }
        if (task.endsWith("-Camera")) {
            return "camera";
        }
        return "manager";
    };
    const baseTaskName = (task) => task
        .replace(/-Camera-Direct$/, "")
        .replace(/-Direct$/, "")
        .replace(/-Camera$/, "")
        .replace(/-MDP2$/, "");

    const groupTasks = (taskList) => {
        const groups = new Map();
        for (const task of taskList) {
            const base = baseTaskName(task.task);
            if (!groups.has(base)) {
                groups.set(base, []);
            }
            groups.get(base).push(task);
        }
        for (const variants of groups.values()) {
            variants.sort((left, right) => (
                variantOrder.indexOf(variantOf(left.task)) - variantOrder.indexOf(variantOf(right.task))
            ));
        }
        return groups;
    };

    // Keep capability labels compact on the cards while retaining the full names in tooltips and
    // accessible labels.
    const capabilitySymbolSets = [
        ["physics", [
            ["newton_kamino", "kamino", "Newton Kamino"],
            ["newton_mjwarp", "mjwarp", "Newton MJWarp"],
            ["newton_mjwarp_vbd_proxy", "mjwarp vbd", "Newton MJWarp VBD proxy"],
            ["newton_steel", "steel", "Newton Steel"],
            ["ovphysx", "ovphysx", "OV PhysX"],
        ]],
        ["renderer", [
            ["newton_optix", "optix", "Newton OptiX"],
            ["newton_warp", "warp", "Newton Warp"],
            ["ovrtx", "ovrtx", "OV RTX"],
        ]],
        ["rl", [
            ["rl_games", "rl_games", "RL Games"],
            ["rsl_rl", "rsl_rl", "RSL-RL"],
            ["skrl", "skrl", "skrl"],
            ["sb3", "sb3", "Stable-Baselines3"],
            ["rlinf", "rlinf", "RLinf"],
        ]],
    ];

    const buildCapabilitySymbols = (task) => {
        const values = {physics: task.physics, renderer: task.renderer, rl: task.rl};
        const icons = {physics: "fa-gears", renderer: "fa-eye", rl: "fa-chart-line"};
        return capabilitySymbolSets.flatMap(([type, symbols]) => symbols
            .filter(([value]) => values[type].includes(value))
            .map(([, shortLabel, fullLabel]) => {
                const symbol = document.createElement("span");
                symbol.className = `environment-task-symbol environment-task-symbol-${type}`;
                symbol.title = fullLabel;
                symbol.setAttribute("aria-label", fullLabel);
                const icon = document.createElement("i");
                icon.className = `fa-solid ${icons[type]}`;
                icon.setAttribute("aria-hidden", "true");
                const label = document.createElement("span");
                label.textContent = shortLabel;
                symbol.replaceChildren(icon, label);
                return symbol;
            }));
    };

    const preferredValue = (values, preferred) => preferred.find((value) => value && values.includes(value)) || values[0] || "";

    const populateSelect = (select, values, preferred) => {
        const choices = values.length ? values : [""];
        select.replaceChildren(...choices.map((value) => new Option(value || "default", value)));
        select.value = preferredValue(values, preferred);
        select.disabled = values.length === 0;
        select.preferred = preferred;
    };

    const selectedTask = () => tasks.find((task) => task.task === state.task) || tasks[0];

    // The MDP2 tab lists the tasks the variant chips call MDP2, from Core and Contrib alike.
    const tasksForScope = (scope = state.scope) => tasks.filter((task) => (
        scope === "mdp2" ? variantOf(task.task) === "mdp2" : task.scope === scope
    ));

    const previewImageFor = (task) => {
        if (task.previewImage) {
            return task.previewImage;
        }
        const taskName = task.task;
        const imageRules = [
            [/Fourbar/, "environments/previews/classic/fourbar_pole.jpg"],
            [/Cartpole/, "environments/previews/classic/cartpole.jpg"],
            [/Pendulum/, "environments/previews/classic/cart_double_pendulum.jpg"],
            [/^Isaac-Ant/, "environments/previews/classic/ant.jpg"],
            [/^Isaac-Humanoid/, "environments/previews/classic/humanoid.jpg"],
            [/Lift-Cable-Franka/, "environments/previews/manipulation/franka_lift_cable.jpg"],
            [/Lift-Cloth-Franka/, "environments/previews/manipulation/franka_lift_cloth.jpg"],
            [/Lift-Soft-Franka/, "environment-previews/franka_lift_soft.jpg"],
            [/Lift-(Cube-)?Franka/, "environments/previews/manipulation/franka_lift.jpg"],
            [/Lift-KukaAllegro/, "environments/previews/manipulation/kuka_allegro_lift.jpg"],
            [/Open-Drawer-Franka/, "environments/previews/manipulation/franka_open_drawer.jpg"],
            [/Reach-Franka/, "environments/previews/manipulation/franka_reach.jpg"],
            [/Reach-UR10/, "environments/previews/manipulation/ur10_reach.jpg"],
            [/Reorient-Cube-Allegro/, "environments/previews/manipulation/allegro_cube.jpg"],
            [/Reorient-Cube-Shadow/, "environments/previews/manipulation/shadow_cube.jpg"],
            [/Reorient-KukaAllegro/, "environments/previews/manipulation/kuka_allegro_reorient.jpg"],
            [/Shadow-Handover/, "environments/previews/manipulation/shadow_hand_over.jpg"],
            [/AnymalB/, "environments/previews/locomotion/anymal_b_flat.jpg"],
            [/AnymalC/, "environments/previews/locomotion/anymal_c_flat.jpg"],
            [/AnymalD/, "environments/previews/locomotion/anymal_d_flat.jpg"],
            [/Cassie/, "environments/previews/locomotion/cassie_flat.jpg"],
            [/Digit/, "environments/previews/locomotion/agility_digit_flat.jpg"],
            [/Velocity-Flat-G1/, "environments/previews/locomotion/g1_flat.jpg"],
            [/Velocity-Rough-G1/, "environments/previews/locomotion/g1_rough.jpg"],
            [/Velocity-Flat-H1/, "environments/previews/locomotion/h1_flat.jpg"],
            [/Velocity-Rough-H1/, "environments/previews/locomotion/h1_rough.jpg"],
            [/Spot/, "environments/previews/locomotion/spot_flat.jpg"],
            [/UnitreeA1/, "environments/previews/locomotion/a1_flat.jpg"],
            [/UnitreeGo1/, "environments/previews/locomotion/go1_flat.jpg"],
            [/UnitreeGo2/, "environments/previews/locomotion/go2_flat.jpg"],
        ];
        return imageRules.find(([pattern]) => pattern.test(taskName))?.[1] || "environments/previews/classic/cartpole.jpg";
    };

    const previewBaseUrl = "https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/";
    const failedPreviewVideos = new Set();

    const previewImageUrl = (task) => {
        if (taskPreviewVideoUrls[task.task]) {
            return null;
        }
        const imagePath = previewImageFor(task);
        return imagePath.startsWith("environments/previews/")
            ? new URL(imagePath, previewBaseUrl).href
            : new URL(`../../_static/${imagePath}`, window.location.href).href;
    };

    // RL libraries · physics backends · renderers: the second line of a task's entry in the --task box.
    const taskDetail = (task) => [
        task.rl.join(", ") || "RL not supported",
        task.physics.join(", "),
        task.renderer.join(", "),
    ]
        .filter(Boolean)
        .join(" · ");

    // What the task browser and the --task box both search, as the browser always has: the name and the RL libraries,
    // physics backends and renderers, with "Default" for no physics or renderer presets and "Not supported" for no RL.
    const taskSearchText = (task) => [
        task.task,
        ...(task.physics.length ? task.physics : ["Default"]),
        ...(task.renderer.length ? task.renderer : ["Default"]),
        ...(task.rl.length ? task.rl : ["Not supported"]),
    ].join(" ");

    // Task dropdown entries, grouped like the category filter. The searchable picker shows the RL libraries, physics
    // backends and renderers as a second line and the preview image, if the task has one, as a thumbnail.
    const taskOptions = (scopedTasks) => [...taskCategory.options]
        .filter((categoryOption) => categoryOption.value !== "all")
        .map((categoryOption) => {
            const group = document.createElement("optgroup");
            group.label = categoryOption.text;
            group.append(...scopedTasks
                .filter((task) => categoryFor(task.task) === categoryOption.value)
                .map((task) => {
                    const option = new Option(task.task, task.task);
                    option.dataset.description = taskDetail(task);
                    option.dataset.search = taskSearchText(task);
                    option.dataset.image = previewImageUrl(task) || "";
                    return option;
                }));
            return group;
        })
        .filter((group) => group.children.length > 0);

    // Preview clips live next to the remote task images, one folder per category, and share the image's file name.
    // Tasks without an uploaded clip fall back to the image.
    const previewClipNames = {
        motion_tracking: ["g1_supermimic_dance"],
        classic: ["ant", "cart_double_pendulum", "cartpole", "fourbar_pole", "humanoid"],
        locomotion: ["agility_digit_flat", "anymal_d_flat", "anymal_d_rough", "cassie_flat", "cassie_rough", "dr_legs", "g1_flat", "g1_rough", "go2_flat", "go2_rough", "h1_flat", "h1_rough", "microduck_shuffle"],
        manipulation: ["allegro_cube", "franka_lift", "franka_lift_cable", "franka_lift_cloth", "franka_lift_soft", "franka_open_drawer", "franka_reach", "kuka_allegro_lift", "kuka_allegro_reorient", "shadow_cube", "shadow_hand_over", "ur10_reach"],
    };
    const previewClipFolders = Object.fromEntries(
        Object.entries(previewClipNames).flatMap(([folder, names]) => names.map((name) => [name, folder])),
    );

    const taskPreviewVideoUrls = {
        "Isaac-Velocity-Flat-H2": "https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/environments/previews/locomotion/h2_flat.mp4",
        "Isaac-Velocity-Rough-H2": "https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/environments/previews/locomotion/h2_rough.mp4",
        "Isaac-Motion-Tracking-G1": "https://huggingface.co/datasets/nvidia/isaaclab-docs-assets/resolve/main/environments/previews/locomotion/g1_jump_and_turn.mp4",
    };

    const previewVideoUrl = (task) => {
        if (taskPreviewVideoUrls[task.task]) {
            return taskPreviewVideoUrls[task.task];
        }
        const name = previewImageFor(task).split("/").pop().replace(/\.[^.]+$/, "");
        const folder = previewClipFolders[name];
        return folder ? new URL(`environments/previews/${folder}/${name}.mp4`, previewBaseUrl).href : null;
    };

    const updateTaskControls = () => {
        const task = selectedTask();
        populateSelect(fields.rl, task.rl, [fields.rl.value, "rsl_rl", "rl_games", "skrl", "sb3"]);
        // "" leaves the selector to the task's config; it is listed last so named options are preferred.
        const withDefault = (values) => (values.length ? [...values, ""] : []);
        populateSelect(fields.physics, withDefault(task.physics), [fields.physics.value, "newton_mjwarp", "ovphysx", "newton_kamino"]);
        const preferredRenderer = fields.physics.value === "ovphysx" ? "ovrtx" : "newton_warp";
        populateSelect(fields.renderer, withDefault(task.renderer), [fields.renderer.value, preferredRenderer, "ovrtx"]);
        populateSelect(fields.presets, withDefault(task.presets), [fields.presets.value, "joint", "ik", "rgb", "cube", "single_camera"]);
        settleSelectors("physics");
    };

    const updateModeControls = () => {
        const supportsRl = selectedTask().rl.length > 0;
        if (!supportsRl) {
            state.mode = "train";
        }
        for (const modeButton of modeButtons) {
            modeButton.disabled = !supportsRl;
            const isActive = supportsRl && modeButton.dataset.commandMode === state.mode;
            modeButton.classList.toggle("is-active", isActive);
            modeButton.setAttribute("aria-pressed", String(isActive));
        }
        nonRlNote.hidden = supportsRl;
        const task = selectedTask();
        const selectedPreset = fields.presets.value;
        const compatiblePresets = [
            ...(task.pretrainedCheckpointPresetCompatibility["*"] || []),
            ...(task.pretrainedCheckpointPresetCompatibility[fields.rl.value] || []),
        ];
        const checkpointTask = task.pretrainedCheckpointTask;
        const supportsPretrainedCheckpoint = supportsRl && !checkpointTask.startsWith("IsaacContrib-")
            && variantOf(checkpointTask) !== "mdp2"
            && (!selectedPreset || compatiblePresets.includes(selectedPreset));
        fields.checkpoint.disabled = !supportsPretrainedCheckpoint;
        if (!supportsPretrainedCheckpoint) {
            fields.checkpoint.checked = false;
        }
    };

    const visualizerChoices = () => selectedTask().visualizerRuns.get(runKey(selectorValues())) || {};

    const updateVisualizerControls = () => {
        const selected = fields.visualizer.value;
        const names = [...new Set([...selectedTask().visualizerRuns.values()].flatMap(Object.keys))];
        const choices = visualizerChoices();
        fields.visualizer.replaceChildren(
            new Option("Default", ""),
            ...names.map((name) => new Option(name === "none" ? "None" : name, name))
        );
        for (const option of fields.visualizer.options) {
            option.disabled = Boolean(option.value) && !Object.hasOwn(choices, option.value);
            option.title = option.disabled ? "Not available with the current selection" : "";
        }
        fields.visualizer.value = Object.hasOwn(choices, selected) ? selected : "";
    };

    const selectorValues = () => Object.fromEntries(selectors.map((selector) => [selector, fields[selector].value]));

    const isLaunchable = (task, values) => Object.hasOwn(task.runExtras, runKey(values));

    // Keep ``kept`` and move the other selectors to the first launchable choice, preferring their current values.
    const settleSelectors = (kept) => {
        const task = selectedTask();
        const current = selectorValues();
        if (!isLaunchable(task, current)) {
            // Current value first, then the preferred options, then the rest of the options.
            const choices = (selector) => {
                if (selector === kept) {
                    return [current[selector]];
                }
                const options = [...fields[selector].options].map((option) => option.value);
                const preferred = (fields[selector].preferred || []).filter((value) => options.includes(value));
                return [...new Set([current[selector], ...preferred, ...options])];
            };
            const [physicsChoices, rendererChoices, presetChoices] = selectors.map(choices);
            const settled = physicsChoices.flatMap((physics) => rendererChoices.flatMap((renderer) => (
                presetChoices.map((presets) => ({physics, renderer, presets}))
            ))).find((values) => isLaunchable(task, values));
            if (settled) {
                selectors.forEach((selector) => { fields[selector].value = settled[selector]; });
            }
        }
        const values = selectorValues();
        for (const selector of selectors) {
            for (const option of fields[selector].options) {
                option.disabled = !isLaunchable(task, {...values, [selector]: option.value});
                option.title = option.disabled ? "Not available with the current selection" : "";
            }
        }
    };

    const incompatibleBackends = () => !isLaunchable(selectedTask(), selectorValues());

    const updateCommand = () => {
        const incompatible = incompatibleBackends();
        commandOutput.textContent = currentCommand();
        commandOutput.closest(".environment-command-output").classList.toggle("is-disabled", incompatible);
        builder.querySelector("[data-backend-warning]").hidden = !incompatible;
        optixNote.hidden = fields.renderer.value !== "newton_optix";
        builder.querySelector("[data-training-checkpoint-note]").hidden = state.mode !== "train"
            || !selectedTask().trainingCheckpointLibraries.includes(fields.rl.value);
        copyButton.disabled = incompatible;
        copyStatus.textContent = "";
    };

    const currentCommand = () => {
        const task = selectedTask();
        const extras = new Set(
            fields.visualizer.value
                ? visualizerChoices()[fields.visualizer.value]
                : task.runExtras[runKey(selectorValues())] || []
        );
        if (rlLibraryExtras[fields.rl.value]) {
            extras.add(rlLibraryExtras[fields.rl.value]);
        }

        const parts = ["uv", "run"];
        if (extras.size) {
            parts.push("--extra", [...extras].join(","));
        }
        const supportsRl = task.rl.length > 0;
        parts.push("isaaclab", supportsRl ? state.mode : "zero_agent");
        if (supportsRl && fields.rl.value) {
            parts.push("--rl_library", fields.rl.value);
        }
        parts.push("--task", state.task);
        const selectedAlgorithm = task.defaultAlgorithms[fields.rl.value];
        if (selectedAlgorithm) {
            parts.push("--algorithm", selectedAlgorithm);
        }
        for (const selector of ["physics", "renderer", "presets"]) {
            if (fields[selector].value) {
                parts.push(`${selector}=${fields[selector].value}`);
            }
        }
        if (state.mode === "train" && task.trainingCheckpointLibraries.includes(fields.rl.value)) {
            parts.push("--checkpoint", "/path/to/teacher/model.pt");
        } else if (supportsRl && fields.checkpoint.checked) {
            parts.push("--checkpoint", "pretrained");
        }
        if (fields.visualizer.value) {
            parts.push("--viz", fields.visualizer.value);
        }
        return parts.join(" ");
    };

    const updatePreview = () => {
        const previewImage = preview.querySelector("[data-preview-image]");
        const previewVideo = preview.querySelector("[data-preview-video]");
        const videoUrl = previewVideoUrl(selectedTask());
        const imageUrl = previewImageUrl(selectedTask());
        if (imageUrl) {
            previewImage.src = imageUrl;
        } else {
            previewImage.removeAttribute("src");
        }
        previewImage.hidden = !imageUrl;
        previewImage.alt = `${state.task} preview`;
        // Keep the image up until the clip has a frame; tasks without a clip keep their image.
        const showVideo = () => {
            if (previewVideo.src === videoUrl) {
                previewVideo.hidden = false;
                previewImage.hidden = true;
                previewVideo.play().catch(() => {});
            }
        };
        if (videoUrl && !failedPreviewVideos.has(videoUrl)) {
            previewVideo.onerror = () => {
                if (previewVideo.src === videoUrl) {
                    failedPreviewVideos.add(videoUrl);
                    previewVideo.hidden = true;
                    previewImage.hidden = !imageUrl;
                }
            };
            previewVideo.onloadeddata = showVideo;
            previewVideo.setAttribute("aria-label", `${state.task} preview`);
            if (previewVideo.src !== videoUrl) {
                previewVideo.hidden = true;
                previewImage.hidden = !imageUrl;
                previewVideo.src = videoUrl;
            } else if (previewVideo.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
                showVideo();
            }
        } else {
            previewVideo.onerror = null;
            previewVideo.onloadeddata = null;
            previewVideo.pause();
            previewVideo.hidden = true;
            previewImage.hidden = !imageUrl;
        }
        preview.querySelector("[data-preview-task]").textContent = state.task;
        const supportsRl = selectedTask().rl.length > 0;
        preview.querySelector("[data-preview-mode]").textContent = supportsRl
            ? (state.mode === "train" ? "Train" : "Play")
            : "Zero agent";
        preview.querySelector("[data-preview-rl]").textContent = supportsRl ? fields.rl.value : "Not supported";
        preview.querySelector("[data-preview-physics]").textContent = fields.physics.value || "Default";
        preview.querySelector("[data-preview-renderer]").textContent = fields.renderer.value || "Default";
        preview.querySelector("[data-preview-presets]").textContent = fields.presets.value || "Default";
        const latestVramRow = benchmarkRows
            .filter((row) => row.task === state.task && row.physics_backend === fields.physics.value)
            .filter((row) => !selectedTask().renderer.length || row.rendering_backend === fields.renderer.value)
            .filter((row) => row.rl_library === fields.rl.value)
            .filter((row) => Number.isFinite(Number(row.vram_mean_gb)) && Number(row.vram_mean_gb) > 0)
            .sort((left, right) => right.recorded_at_utc.localeCompare(left.recorded_at_utc))[0];
        const vram = preview.querySelector("[data-preview-vram]");
        vram.textContent = latestVramRow
            ? `${Number(latestVramRow.vram_mean_gb).toFixed(1)}GB (${latestVramRow.num_envs} envs)`
            : "Not available";
        vram.title = latestVramRow
            ? `Peak VRAM: ${Number(latestVramRow.vram_peak_gb).toFixed(2)} GB · measured ${(latestVramRow.measurement_timestamp || latestVramRow.recorded_at_utc).slice(0, 10)}`
            : "";
        updateBenchmark();
    };

    const updateSelection = () => {
        updateTaskControls();
        updateModeControls();
        updateVisualizerControls();
        updateCommand();
        updatePreview();
        refreshTaskCards();
    };

    const refreshTaskCards = () => {
        fields.task.value = state.task;
        for (const card of taskList.querySelectorAll(".environment-task-card")) {
            taskCardRefreshers.get(card)?.();
        }
        for (const row of taskList.querySelectorAll("[data-task-name]")) {
            const isSelected = row.dataset.taskName === state.task;
            row.classList.toggle("is-selected", isSelected);
            row.setAttribute("aria-pressed", String(isSelected));
        }
    };

    const createTaskCard = (variants) => {
        const card = document.createElement("div");
        card.className = "environment-task-card";

        const selectButton = document.createElement("button");
        selectButton.type = "button";
        selectButton.className = "environment-task-card-select";

        const hasVideo = Boolean(taskPreviewVideoUrls[variants[0].task]);
        const media = document.createElement(hasVideo ? "video" : "img");
        if (hasVideo) {
            media.muted = true;
            media.playsInline = true;
            media.preload = "metadata";
            media.setAttribute("aria-hidden", "true");
        } else {
            media.alt = "";
            media.loading = "lazy";
        }

        const content = document.createElement("span");
        content.className = "environment-task-card-content";
        const nameEl = document.createElement("span");
        nameEl.className = "environment-task-name";
        const symbolsEl = document.createElement("span");
        symbolsEl.className = "environment-task-symbols";
        content.append(nameEl);
        selectButton.append(media, content);

        const variantsRow = document.createElement("div");
        variantsRow.className = "environment-task-variants";
        variantsRow.setAttribute("role", "group");
        variantsRow.setAttribute("aria-label", "Task variant");
        for (const variantTask of variants) {
            const variantButton = document.createElement("button");
            variantButton.type = "button";
            variantButton.textContent = variantLabels[variantOf(variantTask.task)];
            variantButton.dataset.taskName = variantTask.task;
            variantButton.addEventListener("click", (event) => {
                event.stopPropagation();
                state.task = variantTask.task;
                refreshCard();
                updateSelection();
            });
            variantsRow.append(variantButton);
        }

        const refreshCard = () => {
            const activeTask = variants.find((task) => task.task === state.task) || variants[0];
            const isSelected = variants.includes(activeTask) && activeTask.task === state.task;
            const mediaUrl = hasVideo ? previewVideoUrl(activeTask) : previewImageUrl(activeTask);
            if (media.src !== mediaUrl) {
                media.src = mediaUrl;
            }
            selectButton.dataset.taskName = activeTask.task;
            selectButton.setAttribute("aria-pressed", String(isSelected));
            nameEl.textContent = activeTask.task;
            symbolsEl.replaceChildren(...buildCapabilitySymbols(activeTask));
            card.classList.toggle("is-selected", isSelected);
            for (const button of variantsRow.querySelectorAll("[data-task-name]")) {
                const isActiveVariant = button.dataset.taskName === state.task;
                button.classList.toggle("is-selected", isActiveVariant);
                button.setAttribute("aria-pressed", String(isActiveVariant));
            }
        };

        selectButton.addEventListener("click", () => {
            state.task = selectButton.dataset.taskName;
            updateSelection();
        });

        taskCardRefreshers.set(card, refreshCard);
        refreshCard();
        card.append(selectButton, variantsRow, symbolsEl);
        return card;
    };

    const renderTasks = () => {
        const category = taskCategory.value;
        const matchesFilter = (task) => {
            // The --task box's search (select-picker.js) on the same text: every word, one letter off for four letters
            // or more.
            const matchesQuery = window.selectPicker.matches(taskSearch.value, taskSearchText(task));
            const matchesCategory = category === "all"
                || categoryFor(task.task) === category;
            return matchesQuery && matchesCategory;
        };
        const groups = groupTasks(tasksForScope());
        const visibleGroups = [...groups.values()]
            .map((variants) => variants.filter(matchesFilter))
            .filter((variants) => variants.length > 0);

        taskList.replaceChildren(...visibleGroups.map(createTaskCard));
        const matchingTaskCount = visibleGroups.reduce((total, variants) => total + variants.length, 0);
        taskCount.textContent = `${matchingTaskCount} ${matchingTaskCount === 1 ? "task" : "tasks"}`;
        taskEmpty.hidden = visibleGroups.length !== 0;
        taskList.hidden = visibleGroups.length === 0;
    };

    const initializeTasks = () => {
        fields.task.replaceChildren(...taskOptions(tasksForScope()));
        fields.task.value = state.task;
        renderTasks();
        updateSelection();
    };

    const formatFps = (value) => {
        if (value >= 1_000_000) {
            return `${Number((value / 1_000_000).toFixed(2))}M`;
        }
        if (value >= 1_000) {
            return `${Math.round(value / 1_000)}k`;
        }
        return Math.round(value).toString();
    };
    const standardFpsScale = (value) => {
        if (!Number.isFinite(value) || value <= 0) {
            return 1;
        }
        const paddedValue = value * 1.05;
        const magnitude = 10 ** Math.floor(Math.log10(paddedValue));
        return [1, 2, 5, 10].map((factor) => factor * magnitude)
            .find((candidate) => candidate >= paddedValue);
    };
    const backendLabels = {
        isaacsim_physx: "physx",
        newton_mjwarp: "mjwarp",
        newton_kamino: "kamino",
        newton_mjwarp_vbd_proxy: "mjwarp + vbd",
        newton_steel: "steel",
        ovphysx: "ovphysx",
    };
    const backendOrder = Object.keys(backendLabels);
    const backendClass = (backend) => `environment-chart-backend-${backend.replaceAll("_", "-")}`;
    const rendererLabels = {
        isaacsim_rtx: "rtx",
        newton_warp: "newton",
        ovrtx: "ovrtx",
    };
    const isBenchmarkPair = (physics, renderer) => renderer === "none"
        || (physics === "isaacsim_physx" && renderer === "isaacsim_rtx")
        || (physics === "ovphysx" && renderer === "ovrtx")
        || (["newton_mjwarp", "newton_mjwarp_vbd_proxy"].includes(physics)
            && ["newton_warp", "ovrtx"].includes(renderer));
    // Snapshots contain one fixed camera profile per physics/renderer pair.
    const seriesKey = (row) => JSON.stringify([row.physics_backend, row.rendering_backend]);
    const configurationLabel = (row) => [
        backendLabels[row.physics_backend] || row.physics_backend,
        rendererLabels[row.rendering_backend],
    ].filter(Boolean).join(" + ");
    const seriesLabel = (row) => [
        backendLabels[row.physics_backend] || row.physics_backend,
        rendererLabels[row.rendering_backend]
            || (row.task.includes("Camera") ? "Unspecified renderer" : ""),
        row.task_presets ? row.task_presets.split(",").join(", ")
            : (row.task.includes("Camera") ? "Presets not recorded" : ""),
        row.camera_resolution ? `${row.camera_resolution} px` : "",
        `${Number(row.num_envs).toLocaleString()} envs`,
        row.rl_library,
    ].filter(Boolean).join(" · ");
    const benchmarkSeries = (rows) => [...new Map(rows.map((row) => [seriesKey(row), row])).values()]
        .sort((left, right) => backendOrder.indexOf(left.physics_backend) - backendOrder.indexOf(right.physics_backend)
            || seriesKey(left).localeCompare(seriesKey(right)));
    const seriesColor = (row, rows) => {
        const index = benchmarkSeries(rows).findIndex((candidate) => seriesKey(candidate) === seriesKey(row));
        return `hsl(${(index * 137.508 + 30) % 360} 65% 42%)`;
    };

    const benchmarkDate = (row) => (row.snapshot_date_utc || row.benchmark_date_utc).slice(0, 10);
    const benchmarkFps = (row) => Number(row[state.benchmarkWorkload === "collection"
        ? "collection_fps_mean" : "total_fps_mean"]);
    const benchmarkMetricLabel = () => state.benchmarkWorkload === "collection" ? "Collection FPS" : "Training FPS";

    const renderBenchmarkChart = (rows, maximum) => {
        const namespace = "http://www.w3.org/2000/svg";
        const createSvgElement = (name, attributes = {}) => {
            const element = document.createElementNS(namespace, name);
            for (const [key, value] of Object.entries(attributes)) {
                element.setAttribute(key, value);
            }
            return element;
        };
        const svg = createSvgElement("svg", {viewBox: "0 0 600 360", role: "img"});
        const workloadLabel = state.benchmarkWorkload === "collection" ? "collection" : "training";
        svg.setAttribute("aria-label", `${state.task} ${workloadLabel} throughput history in frames per second`);
        const width = 600;
        const height = 360;
        const margins = {top: 38, right: 50, bottom: 60, left: 65};
        const plotWidth = width - margins.left - margins.right;
        const plotHeight = height - margins.top - margins.bottom;
        const snapshots = benchmarks.getAttribute(`data-benchmark-${state.benchmarkChannel}-dates`)
            .split(",").map((entry) => entry.split(":"));
        const dateKeys = snapshots.map(([date]) => date);
        const latestBySeriesAndDate = new Map();
        for (const row of rows) {
            const key = `${seriesKey(row)}:${benchmarkDate(row)}`;
            if (!latestBySeriesAndDate.has(key) || latestBySeriesAndDate.get(key).recorded_at_utc < row.recorded_at_utc) {
                latestBySeriesAndDate.set(key, row);
            }
        }
        const plottedRows = [...latestBySeriesAndDate.values()];
        const xPosition = (date) => dateKeys.length === 1
            ? margins.left + plotWidth / 2
            : margins.left + dateKeys.indexOf(date) * plotWidth / (dateKeys.length - 1);
        const yPosition = (value) => margins.top + plotHeight * (1 - value / maximum);

        for (let tick = 0; tick <= 4; tick += 1) {
            const value = maximum * tick / 4;
            const y = yPosition(value);
            svg.appendChild(createSvgElement("line", {
                x1: margins.left, y1: y, x2: width - margins.right, y2: y, class: "environment-chart-grid",
            }));
            const label = createSvgElement("text", {
                x: margins.left - 10, y: y + 4, class: "environment-chart-axis-label", "text-anchor": "end",
            });
            label.textContent = formatFps(value);
            svg.appendChild(label);
        }
        const axisTitle = createSvgElement("text", {
            x: 15, y: margins.top + plotHeight / 2, class: "environment-chart-axis-title",
            transform: `rotate(-90 15 ${margins.top + plotHeight / 2})`, "text-anchor": "middle",
        });
        axisTitle.textContent = benchmarkMetricLabel();
        svg.appendChild(axisTitle);

        const visibleDateIndexes = dateKeys.length <= 4
            ? dateKeys.map((_date, index) => index)
            : [0, Math.round((dateKeys.length - 1) / 3), Math.round(2 * (dateKeys.length - 1) / 3), dateKeys.length - 1];
        for (const index of [...new Set(visibleDateIndexes)]) {
            const date = dateKeys[index];
            const label = createSvgElement("text", {
                x: xPosition(date), y: height - 15, class: "environment-chart-axis-label", "text-anchor": "middle",
            });
            label.textContent = snapshots[index][1]
                || new Date(`${date}T00:00:00Z`).toLocaleDateString(undefined, {
                    month: "short", day: "numeric", year: "numeric", timeZone: "UTC",
                });
            svg.appendChild(label);
        }

        const configurations = benchmarkSeries(plottedRows);
        for (const representative of configurations) {
            const series = plottedRows
                .filter((row) => seriesKey(row) === seriesKey(representative))
                .sort((left, right) => benchmarkDate(left).localeCompare(benchmarkDate(right)));
            const seriesClass = backendClass(representative.physics_backend);
            const style = `--environment-series-color: ${seriesColor(representative, rows)}`;
            // Do not draw a trend through a snapshot with no measurement.
            for (let index = 1; index < series.length; index += 1) {
                const previous = series[index - 1];
                const current = series[index];
                if (dateKeys.indexOf(benchmarkDate(current)) - dateKeys.indexOf(benchmarkDate(previous)) !== 1) {
                    continue;
                }
                svg.appendChild(createSvgElement("line", {
                    x1: xPosition(benchmarkDate(previous)), y1: yPosition(benchmarkFps(previous)),
                    x2: xPosition(benchmarkDate(current)), y2: yPosition(benchmarkFps(current)),
                    class: `environment-chart-line ${seriesClass}`, style,
                }));
            }
            for (const [index, row] of series.entries()) {
                const date = benchmarkDate(row);
                const value = benchmarkFps(row);
                const x = xPosition(date);
                const y = yPosition(value);
                const circle = createSvgElement("circle", {
                    cx: x, cy: y, r: 5, class: `environment-chart-point ${seriesClass}`, style,
                });
                const title = createSvgElement("title");
                const tooltipWorkload = state.benchmarkWorkload === "collection" ? "Collection" : "Training";
                title.textContent = `${seriesLabel(row)} · ${tooltipWorkload}: ${Math.round(value).toLocaleString()} FPS · measured ${(row.measurement_timestamp || row.recorded_at_utc).slice(0, 10)}`;
                circle.appendChild(title);
                svg.appendChild(circle);
                // Dense camera charts expose exact values in tooltips without overlapping labels.
                if (index === series.length - 1 && configurations.length <= 3) {
                    const valueLabel = createSvgElement("text", {
                        x, y: y - 11, class: `environment-chart-value ${seriesClass}`, "text-anchor": "middle", style,
                    });
                    valueLabel.textContent = formatFps(value);
                    svg.appendChild(valueLabel);
                }
            }
        }
        return svg;
    };

    const renderBenchmarkTable = (rows) => {
        const container = benchmarks.querySelector("[data-benchmark-table]");
        container.hidden = rows.length === 0;
        const table = document.createElement("table");
        table.setAttribute("aria-label", `${state.task} · ${benchmarkMetricLabel()}`);
        const header = table.createTHead().insertRow();
        for (const label of ["Configuration", "Mean FPS"]) {
            const cell = document.createElement("th");
            cell.scope = "col";
            cell.textContent = label;
            header.appendChild(cell);
        }
        const body = table.createTBody();
        const configurations = benchmarkSeries(rows);
        for (const physics of selectedTask().physics) {
            for (const renderer of selectedTask().renderer.length ? selectedTask().renderer : ["none"]) {
                if (!isBenchmarkPair(physics, renderer)) {
                    continue;
                }
                if (!rows.some((row) => row.physics_backend === physics
                    && (renderer === "none" || row.rendering_backend === renderer))) {
                    configurations.push({physics_backend: physics, rendering_backend: renderer, missing: true});
                }
            }
        }
        for (const representative of configurations) {
            const entry = body.insertRow();
            const configuration = document.createElement("th");
            configuration.scope = "row";
            const label = document.createElement("span");
            const swatch = document.createElement("i");
            swatch.className = `environment-legend-swatch ${backendClass(representative.physics_backend)}`;
            swatch.style.setProperty("--environment-series-color", representative.missing
                ? "var(--environment-muted)" : seriesColor(representative, rows));
            swatch.setAttribute("aria-hidden", "true");
            label.append(swatch, configurationLabel(representative));
            configuration.title = representative.missing
                ? `${rendererLabels[representative.rendering_backend] || ""} 8,192-environment matching-profile run unavailable`.trim()
                : seriesLabel(representative);
            configuration.appendChild(label);
            entry.appendChild(configuration);
            const row = rows.filter((candidate) => seriesKey(candidate) === seriesKey(representative))
                .sort((left, right) => benchmarkDate(right).localeCompare(benchmarkDate(left))
                    || right.recorded_at_utc.localeCompare(left.recorded_at_utc))[0];
            const value = entry.insertCell();
            if (!row) {
                value.textContent = "Not available";
                value.className = "environment-benchmark-missing";
                continue;
            }
            value.textContent = Math.round(benchmarkFps(row)).toLocaleString();
            const measuredDate = (row.measurement_timestamp || row.recorded_at_utc).slice(0, 10);
            value.title = `Measured ${measuredDate} · source record ${row.source_record_id} · ${row.source_entry_key} · commit ${row.git_commit}`;
        }

        container.replaceChildren(table);
    };

    const updateBenchmark = () => {
        if (!benchmarks) {
            return;
        }
        const taskRows = benchmarkRows.filter((row) => row.task === state.task && row.channel === state.benchmarkChannel);
        const rows = taskRows;
        const chart = benchmarks.querySelector("[data-benchmark-chart]");
        const empty = benchmarks.querySelector("[data-benchmark-empty]");
        const failed = benchmarkErrors.has(state.benchmarkChannel);
        const maximum = standardFpsScale(Math.max(...taskRows.flatMap((row) => [Number(row.collection_fps_mean), Number(row.total_fps_mean)])));
        chart.hidden = rows.length === 0;
        empty.hidden = rows.length !== 0 || failed;
        benchmarks.querySelector("[data-benchmark-error]").hidden = !failed;
        renderBenchmarkTable(rows);
        chart.replaceChildren(...(rows.length ? [renderBenchmarkChart(rows, maximum)] : []));
    };

    const renderBenchmarks = () => {
        if (!benchmarks) {
            return;
        }
        const snapshots = JSON.parse(document.querySelector("[data-environment-benchmark-rows]").textContent);
        benchmarkRows = ["release", "develop"].flatMap((channel) => {
            try {
                return snapshots[channel]
                    .filter((row) => row.data_origin === "measured" && row.workload === "training")
                    .filter((row) => [row.collection_fps_mean, row.total_fps_mean]
                        .every((value) => Number.isFinite(Number(value)) && Number(value) > 0))
                    .filter((row) => row.task.startsWith("Isaac-"))
                    // Snapshots predating the rename record Newton Warp as ``newton_renderer``.
                    .map((row) => (row.rendering_backend === "newton_renderer" ? {...row, rendering_backend: "newton_warp"} : row))
                    .filter((row) => isBenchmarkPair(row.physics_backend, row.rendering_backend))
                    .map((row) => ({...row, channel}));
            } catch (error) {
                benchmarkErrors.add(channel);
                console.error(error);
                return [];
            }
        });
        updatePreview();
    };

    fields.task.addEventListener("change", () => {
        state.task = fields.task.value;
        updateSelection();
    });
    for (const selector of selectors) {
        fields[selector].addEventListener("change", () => settleSelectors(selector));
    }
    for (const field of [fields.rl, fields.physics, fields.renderer, fields.presets, fields.checkpoint, fields.visualizer]) {
        field.addEventListener("change", () => {
            updateModeControls();
            updateVisualizerControls();
            updateCommand();
            updatePreview();
        });
    }
    for (const button of modeButtons) {
        button.addEventListener("click", () => {
            state.mode = button.dataset.commandMode;
            if (state.mode === "train") {
                fields.checkpoint.checked = false;
            }
            for (const modeButton of modeButtons) {
                const isActive = modeButton === button;
                modeButton.classList.toggle("is-active", isActive);
                modeButton.setAttribute("aria-pressed", String(isActive));
            }
            updateModeControls();
            updateCommand();
            updatePreview();
        });
    }
    for (const button of scopeButtons) {
        button.disabled = tasksForScope(button.dataset.taskScope).length === 0;
        button.addEventListener("click", () => {
            const scope = button.dataset.taskScope;
            const scopedTasks = tasksForScope(scope);
            if (scopedTasks.length === 0) {
                return;
            }
            state.scope = scope;
            for (const scopeButton of scopeButtons) {
                const isActive = scopeButton === button;
                scopeButton.classList.toggle("is-active", isActive);
                scopeButton.setAttribute("aria-pressed", String(isActive));
            }
            // A tab only filters the list: a task it keeps keeps its selectors and command.
            const keepsTask = scopedTasks.some((task) => task.task === state.task);
            if (!keepsTask) {
                state.task = scopedTasks[0].task;
            }
            fields.task.replaceChildren(...taskOptions(scopedTasks));
            renderTasks();
            if (keepsTask) {
                refreshTaskCards();
            } else {
                updateSelection();
            }
        });
    }
    fields.checkpoint.addEventListener("change", () => {
        if (!fields.checkpoint.checked || state.mode === "play") {
            return;
        }
        state.mode = "play";
        for (const modeButton of modeButtons) {
            const isActive = modeButton.dataset.commandMode === "play";
            modeButton.classList.toggle("is-active", isActive);
            modeButton.setAttribute("aria-pressed", String(isActive));
        }
        updateCommand();
        updatePreview();
    });
    for (const button of benchmarks?.querySelectorAll("[data-benchmark-channel]") || []) {
        button.addEventListener("click", () => {
            state.benchmarkChannel = button.dataset.benchmarkChannel;
            for (const channelButton of benchmarks.querySelectorAll("[data-benchmark-channel]")) {
                const isActive = channelButton === button;
                channelButton.classList.toggle("is-active", isActive);
                channelButton.setAttribute("aria-pressed", String(isActive));
            }
            updatePreview();
        });
    }
    for (const button of benchmarks?.querySelectorAll("[data-benchmark-workload]") || []) {
        button.addEventListener("click", () => {
            state.benchmarkWorkload = button.dataset.benchmarkWorkload;
            for (const workloadButton of benchmarks.querySelectorAll("[data-benchmark-workload]")) {
                const isActive = workloadButton === button;
                workloadButton.classList.toggle("is-active", isActive);
                workloadButton.setAttribute("aria-pressed", String(isActive));
            }
            updateBenchmark();
        });
    }
    copyButton.addEventListener("click", async () => {
        if (incompatibleBackends()) {
            return;
        }
        const command = currentCommand();
        try {
            await navigator.clipboard.writeText(command);
        } catch (_error) {
            const textArea = document.createElement("textarea");
            textArea.value = command;
            textArea.style.position = "fixed";
            textArea.style.opacity = "0";
            document.body.appendChild(textArea);
            textArea.select();
            document.execCommand("copy");
            textArea.remove();
        }
        copyStatus.textContent = "Copied";
        copyButton.innerHTML = '<i class="fa-solid fa-check" aria-hidden="true"></i>';
        window.setTimeout(() => {
            copyStatus.textContent = "";
            copyButton.innerHTML = '<i class="fa-regular fa-copy" aria-hidden="true"></i>';
        }, 1600);
    });
    taskSearch.addEventListener("input", renderTasks);
    taskCategory.addEventListener("change", renderTasks);

        updateModeControls();
        initializeTasks();
        renderBenchmarks();
    };

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initializeEnvironmentBrowser, {once: true});
    } else {
        initializeEnvironmentBrowser();
    }
})();
