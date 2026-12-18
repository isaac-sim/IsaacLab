# Sharpa RJ45

Non-RL manager-based environment with a Rizon 4s / Sharpa hand, two sockets,
a spring-clip connector and a VBD cable. One end is fixed; the loose end starts
physically grasped. The example inserts, releases, regrasps, presses the clip and
extracts in one continuous simulation.
Newton GL shows the prepared GB300 switch front and ports. Newton RTX composes the full
data-center USD and eight foreground racks through USD-only scene cloning;
this scenery adds no physics bodies or colliders. Cinematic overlays remain local.

```bash
uv run isaaclab example sharpa-rj45
uv run --extra ovrtx isaaclab example sharpa-rj45 --viz newton_rtx
uv run --extra video isaaclab example sharpa-rj45 --video
```

The example supplies absolute palm/finger targets through Isaac Lab's Newton IK
and action manager. Native hydroelastic hand–housing/clip contact is enabled;
the VBD endpoint follows the measured plug without cable force feedback.
Cable dynamics run at 480 Hz with four VBD iterations. MJWarp takes two rigid substeps per cable step. The
native IK solve is CUDA-captured; the scripted state machine still reads measured state on the CPU.
There are no rewards, training presets, policy checkpoints or automatic episode resets.

## Requirements

- Visuals are under `Environments/RizonSharpaRJ45` on the standard Isaac Lab asset server.
  An alternate `ISAACLAB_SHARPA_RJ45_VISUAL_ROOT` must contain
  `Environments/GB300/switch_front_c0ddcdf9d4ef.usdc` for Newton GL and the Newton RTX viewer's
  GL fallback. The RTX camera also uses `Environments/GB300/external.usd` and
  `Environments/Datacenter/datacenter.usdc`. Keep their USD dependencies at their authored relative paths.
- This RJ45 example uses
  `Robots/Rizon4sSharpa/textures_512_2d4d295061de/rizon4s_sharpa_textures_512.usda` by default.
  Set `ISAACLAB_FABRICS_SIM_RIZON_SHARPA_ROOT` to a local USD bundle with its complete textures
  for offline use. Explicit local bundles retain the revision and integrity checks in `assets.py`.
- Connector: Newton's canonical `rj45_plug.usd`; set `ISAACLAB_RJ45_PLUG_USD`
  if it is absent from the installation. The resolver reports its pinned download URL.
- Use this revision's pinned Newton and MuJoCo Warp dependencies. The Newton pin includes the
  upstream [contact-gain fix](https://github.com/newton-physics/newton/pull/4649).

`--video` uses the standard recorder. `--failure_tail_s 8` keeps recording after
a controller fault without bypassing its guards. No robot/plug teleport, grasp
attachment or handoff reset is used.

## Rebuild the prepared assets

- **Switch front.** Use the SimReady GB300 `external.usd` revision recorded as
  `GB300_SIMREADY_EXTERNAL_USD_SHA256` in [`assets.py`](assets.py). Follow the
  [front-only mesh extraction](https://github.com/maxkra15/IsaacLab/blob/9b6d3046747382707f9e3b482fc0650c4de4efa2/source/isaaclab_tasks/isaaclab_tasks/contrib/gb300_sharpa_insertion/visual_scene.py#L66)
  to select the two switch rows, clip the rear chassis, apply the workcell placement, and group
  the triangles and normals by bound material. Export the resulting visual meshes in environment
  coordinates as USDC. Keep their materials, use an identity root transform, and omit collision schemas.
  Compare the port locations with the source CAD before replacing the prepared layer.
- **Robot textures.** Start with the `rizon4s_sharpa_no_spheres_generated.usd` bundle identified by
  `RIZON_SHARPA_BUNDLE_SHA256` in [`assets.py`](assets.py)
  (Fabrics-Sim revision `d0dbd1ddaefc4996db546949a7dfb37e39afcbeb`). Resize its 14 PNG maps to
  at most 512 pixels per side with Pillow's Lanczos thumbnail filter. Keep the filenames and UDIM
  tiles. Convert albedo maps to RGBA and retain the other image modes. Author a USDA layer with
  `../rizon4s_sharpa_no_spheres_generated.usd` as a sublayer, preserve the original units and
  default prim, and override the seven texture asset attributes to point at the sibling `textures/`
  directory. Compare the composed original and prepared stages to confirm geometry and physics
  attributes match.
