/*
 * Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

// Interactive 2D Point Contact vs. Hydroelastic Contact explorer for docs/source/concepts/sensors/tactile_sensor.rst.
(() => {
    "use strict";

    const DEG = Math.PI / 180;
    const X_MIN = -18;
    const X_MAX = 18;
    const Y_MIN = -11;
    const Y_MAX = 14;
    const GRID_X = 120;
    const GRID_Y = 84;
    const TRACE_LEN = 160;

    // -- Analytical 2D SDF primitives (all coordinates in mm, negative inside) ----------------------------------------

    const sdCircle = (px, py, r) => Math.hypot(px, py) - r;

    const sdRoundedBox = (px, py, bx, by, r) => {
        const qx = Math.abs(px) - (bx - r);
        const qy = Math.abs(py) - (by - r);
        const ox = Math.max(qx, 0);
        const oy = Math.max(qy, 0);
        return Math.hypot(ox, oy) + Math.min(Math.max(qx, qy), 0) - r;
    };

    const sdSegment = (px, py, ax, ay, bx, by) => {
        const pax = px - ax;
        const pay = py - ay;
        const bax = bx - ax;
        const bay = by - ay;
        const denom = bax * bax + bay * bay;
        const h = denom > 1e-12 ? Math.max(0, Math.min(1, (pax * bax + pay * bay) / denom)) : 0;
        return Math.hypot(pax - bax * h, pay - bay * h);
    };

    // Exact signed distance to a convex triangle (CCW vertices), rounded outward by radius r.
    const sdRoundedTriangle = (px, py, ax, ay, bx, by, cx, cy, r) => {
        const d0 = sdSegment(px, py, ax, ay, bx, by);
        const d1 = sdSegment(px, py, bx, by, cx, cy);
        const d2 = sdSegment(px, py, cx, cy, ax, ay);
        const d = Math.min(d0, d1, d2);
        const s0 = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        const s1 = (cx - bx) * (py - by) - (cy - by) * (px - bx);
        const s2 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx);
        const inside = s0 >= 0 && s1 >= 0 && s2 >= 0;
        return (inside ? -d : d) - r;
    };

    // Smooth polynomial minimum for blending bump dome into base plate without sharp interior creases.
    const smin = (a, b, k) => {
        const h = Math.max(k - Math.abs(a - b), 0) / k;
        return Math.min(a, b) - 0.25 * h * h * k;
    };

    // -- Scene presets ------------------------------------------------------------------------------------------------

    const PRESETS = {
        corner: {
            label: "Fingertip + Box corner",
            bodyAType: "pad",
            init: {x: 3.4, y: 1.55, tiltDeg: -10, khRatio: 5.0},
            rock: {cx: 3.6, ampX: 3.4, baseY: 1.65, ampY: 0.3, ampTilt: 16},
            sdfB: (x, y) => sdRoundedBox(x + 4.5, y + 6.4, 9.2, 5.2, 0.75),
            summary:
                "Dragging or tilting across a box corner causes point contact to snap abruptly between the top and side faces, whereas hydroelastic contact wraps continuously around the corner.",
        },
        thread: {
            label: "Fingertip + Bolt thread",
            bodyAType: "pad",
            init: {x: 0.7, y: 1.85, tiltDeg: 4, khRatio: 8.0},
            rock: {cx: 0.0, ampX: 4.8, baseY: 1.9, ampY: 0.25, ampTilt: 10},
            sdfB: (x, y) => {
                let d = sdRoundedBox(x, y + 8.0, 14.5, 4.4, 0.5);
                const pitch = 5.4;
                for (let k = -1; k <= 1; k++) {
                    const cx = k * pitch;
                    const dt = sdRoundedTriangle(x, y, cx - 2.6, -4.4, cx + 2.6, -4.4, cx, -0.45, 0.35);
                    d = Math.min(d, dt);
                }
                return d;
            },
            summary:
                "Sliding across bolt thread crests makes point contact hop discretely from tooth to tooth, while hydroelastic contact distributes pressure smoothly across every engaged thread flank.",
        },
        bump: {
            label: "Fingertip + Rounded bump",
            bodyAType: "pad",
            init: {x: 0.0, y: 2.0, tiltDeg: 0, khRatio: 5.0},
            rock: {cx: 0.0, ampX: 5.2, baseY: 2.15, ampY: 0.35, ampTilt: 14},
            sdfB: (x, y) => {
                const base = sdRoundedBox(x, y + 7.6, 14.5, 4.2, 0.6);
                const dome = sdCircle(x, y + 5.2, 5.2);
                return smin(base, dome, 1.4);
            },
            summary:
                "Pressing into a curved indenter produces a single deepest point under point contact versus a continuous parabolic pressure distribution and curved equilibrium surface under hydroelastic contact.",
        },
        circle: {
            label: "Two soft circles (stiffness ratio)",
            bodyAType: "circle",
            init: {x: 0.0, y: 2.35, tiltDeg: 0, khRatio: 1.0},
            rock: {cx: 0.0, ampX: 4.5, baseY: 2.55, ampY: 0.45, ampTilt: 0},
            sdfB: (x, y) => sdCircle(x, y + 5.0, 6.2),
            summary:
                "Sweep the stiffness ratio slider: at 1:1 the equilibrium surface is a flat plane between the two equal circles; lowering or raising k_h bends the contact surface toward the softer body.",
        },
    };

    const evalBodyALocal = (lx, ly, bodyAType) => {
        if (bodyAType === "circle") {
            return sdCircle(lx, ly, 5.6);
        }
        // Rounded elastomer fingertip pad (wide compliant lower face).
        return sdRoundedBox(lx, ly, 6.6, 4.2, 2.8);
    };

    const evalBodyA = (wx, wy, state, bodyAType) => {
        const dx = wx - state.x;
        const dy = wy - state.y;
        const c = Math.cos(-state.tilt);
        const s = Math.sin(-state.tilt);
        return evalBodyALocal(dx * c - dy * s, dx * s + dy * c, bodyAType);
    };

    const gradSdf = (fn, x, y) => {
        const eps = 0.04;
        const gx = (fn(x + eps, y) - fn(x - eps, y)) / (2 * eps);
        const gy = (fn(x, y + eps) - fn(x, y - eps)) / (2 * eps);
        const n = Math.hypot(gx, gy) || 1;
        return [gx / n, gy / n];
    };

    // Sample Body A's outer contour in world coordinates (CCW) for rendering and boundary queries.
    const sampleBodyAContour = (state, bodyAType, count = 160) => {
        const pts = [];
        const c = Math.cos(state.tilt);
        const s = Math.sin(state.tilt);
        for (let i = 0; i < count; i++) {
            const ang = (i / count) * Math.PI * 2;
            const ux = Math.cos(ang);
            const uy = Math.sin(ang);
            // Ray-march from origin along (ux, uy) to exact boundary phiA = 0.
            let lo = 0;
            let hi = 9.0;
            for (let it = 0; it < 18; it++) {
                const mid = 0.5 * (lo + hi);
                if (evalBodyALocal(ux * mid, uy * mid, bodyAType) < 0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const r = 0.5 * (lo + hi);
            const lx = ux * r;
            const ly = uy * r;
            pts.push([state.x + lx * c - ly * s, state.y + lx * s + ly * c, lx, ly]);
        }
        return pts;
    };

    // -- Point contact solver (deepest boundary penetration, matching single-point EPA / SDF) -------------------------

    const solvePointContact = (state, preset, contourA) => {
        const sdfA = (x, y) => evalBodyA(x, y, state, preset.bodyAType);
        const sdfB = preset.sdfB;

        let bestDepth = 0;
        let bestX = 0;
        let bestY = 0;
        let bestNx = 0;
        let bestNy = 1;

        // 1) Sample Body A's contour inside Body B.
        for (let i = 0; i < contourA.length; i++) {
            const px = contourA[i][0];
            const py = contourA[i][1];
            const dB = sdfB(px, py);
            if (-dB > bestDepth) {
                bestDepth = -dB;
                bestX = px;
                bestY = py;
                const g = gradSdf(sdfB, px, py);
                bestNx = g[0];
                bestNy = g[1];
            }
        }

        // 2) Also check sharp features of Body B inside Body A (e.g., box corner or thread crests).
        for (let ix = 0; ix < GRID_X; ix++) {
            const gx = X_MIN + ((ix + 0.5) / GRID_X) * (X_MAX - X_MIN);
            for (let iy = 0; iy < GRID_Y; iy++) {
                const gy = Y_MIN + ((iy + 0.5) / GRID_Y) * (Y_MAX - Y_MIN);
                const dB = sdfB(gx, gy);
                if (Math.abs(dB) > 0.35) {
                    continue;
                }
                const dA = sdfA(gx, gy);
                if (-dA > bestDepth) {
                    // Project onto Body B boundary for a clean contact point.
                    const gB = gradSdf(sdfB, gx, gy);
                    const bx = gx - dB * gB[0];
                    const by = gy - dB * gB[1];
                    const dA2 = sdfA(bx, by);
                    if (-dA2 > bestDepth) {
                        bestDepth = -dA2;
                        bestX = bx;
                        bestY = by;
                        const gA = gradSdf(sdfA, bx, by);
                        bestNx = -gA[0];
                        bestNy = -gA[1];
                    }
                }
            }
        }

        if (bestDepth <= 0.02) {
            return {inContact: false, depth: 0, x: 0, y: 0, nx: 0, ny: 1, fx: 0, fy: 0, forceMag: 0, torque: 0, normalDeg: 0};
        }

        // Effective spring stiffness k_eff = (kA * kB) / (kA + kB), scaled to comparable units with hydroelastic.
        const kA = 1.0;
        const kB = state.khRatio;
        const kEff = (kA * kB) / (kA + kB);
        const forceMag = 4.2 * kEff * bestDepth;
        const fx = forceMag * bestNx;
        const fy = forceMag * bestNy;
        const rx = bestX - state.x;
        const ry = bestY - state.y;
        const torque = rx * fy - ry * fx;
        const normalDeg = Math.atan2(bestNx, bestNy) / DEG;

        return {
            inContact: true,
            depth: bestDepth,
            x: bestX,
            y: bestY,
            nx: bestNx,
            ny: bestNy,
            fx,
            fy,
            forceMag,
            torque,
            normalDeg,
        };
    };

    // -- Hydroelastic contact solver (2D Marching Squares on p_A - p_B = 0 inside overlap) ----------------------------

    const solveHydroelastic = (state, preset) => {
        const sdfA = (x, y) => evalBodyA(x, y, state, preset.bodyAType);
        const sdfB = preset.sdfB;
        const kA = 1.0;
        const kB = state.khRatio;

        const nCols = GRID_X + 1;
        const nRows = GRID_Y + 1;
        const dx = (X_MAX - X_MIN) / GRID_X;
        const dy = (Y_MAX - Y_MIN) / GRID_Y;

        const phiA = new Float32Array(nCols * nRows);
        const phiB = new Float32Array(nCols * nRows);
        const diff = new Float32Array(nCols * nRows);
        const pMin = new Float32Array(nCols * nRows);
        let maxP = 0;

        for (let j = 0; j < nRows; j++) {
            const y = Y_MIN + j * dy;
            const row = j * nCols;
            for (let i = 0; i < nCols; i++) {
                const x = X_MIN + i * dx;
                const a = sdfA(x, y);
                const b = sdfB(x, y);
                const idx = row + i;
                phiA[idx] = a;
                phiB[idx] = b;
                // pA - pB = -kA * phiA + kB * phiB
                diff[idx] = -kA * a + kB * b;
                if (a < 0 && b < 0) {
                    const p = Math.min(-kA * a, -kB * b);
                    pMin[idx] = p;
                    if (p > maxP) {
                        maxP = p;
                    }
                }
            }
        }

        // Extract equilibrium curve segments where diff == 0 and both bodies overlap (phiA <= 0 and phiB <= 0).
        const segments = [];
        const interpEdge = (x0, y0, v0, x1, y1, v1) => {
            const dv = v1 - v0;
            const t = Math.abs(dv) > 1e-12 ? -v0 / dv : 0.5;
            const tc = Math.max(0, Math.min(1, t));
            return [x0 + tc * (x1 - x0), y0 + tc * (y1 - y0)];
        };

        for (let j = 0; j < GRID_Y; j++) {
            const y0 = Y_MIN + j * dy;
            const y1 = y0 + dy;
            const row0 = j * nCols;
            const row1 = (j + 1) * nCols;
            for (let i = 0; i < GRID_X; i++) {
                const i00 = row0 + i;
                const i10 = i00 + 1;
                const i11 = row1 + i + 1;
                const i01 = row1 + i;

                // Quick overlap reject: need at least one corner inside A and one inside B.
                if (phiA[i00] > 0 && phiA[i10] > 0 && phiA[i11] > 0 && phiA[i01] > 0) {
                    continue;
                }
                if (phiB[i00] > 0 && phiB[i10] > 0 && phiB[i11] > 0 && phiB[i01] > 0) {
                    continue;
                }

                const d00 = diff[i00];
                const d10 = diff[i10];
                const d11 = diff[i11];
                const d01 = diff[i01];
                const x0 = X_MIN + i * dx;
                const x1 = x0 + dx;

                const crossings = [];
                if ((d00 <= 0 && d10 > 0) || (d00 > 0 && d10 <= 0)) {
                    crossings.push(interpEdge(x0, y0, d00, x1, y0, d10));
                }
                if ((d10 <= 0 && d11 > 0) || (d10 > 0 && d11 <= 0)) {
                    crossings.push(interpEdge(x1, y0, d10, x1, y1, d11));
                }
                if ((d11 <= 0 && d01 > 0) || (d11 > 0 && d01 <= 0)) {
                    crossings.push(interpEdge(x1, y1, d11, x0, y1, d01));
                }
                if ((d01 <= 0 && d00 > 0) || (d01 > 0 && d00 <= 0)) {
                    crossings.push(interpEdge(x0, y1, d01, x0, y0, d00));
                }

                if (crossings.length >= 2) {
                    let p0 = crossings[0];
                    let p1 = crossings[1];
                    // Clip segment to overlap (phiA <= 0 and phiB <= 0) using midpoint check + endpoint clamp.
                    const mx = 0.5 * (p0[0] + p1[0]);
                    const my = 0.5 * (p0[1] + p1[1]);
                    const aM = sdfA(mx, my);
                    const bM = sdfB(mx, my);
                    if (aM > 0.08 || bM > 0.08) {
                        continue;
                    }
                    const pEq = Math.max(0, 0.5 * (-kA * aM + -kB * bM));
                    if (pEq <= 1e-4) {
                        continue;
                    }

                    // Normal pointing into Body A: grad(pA - pB) = -kA * grad(phiA) + kB * grad(phiB).
                    const gA = gradSdf(sdfA, mx, my);
                    const gB = gradSdf(sdfB, mx, my);
                    let nx = -kA * gA[0] + kB * gB[0];
                    let ny = -kA * gA[1] + kB * gB[1];
                    const nLen = Math.hypot(nx, ny) || 1;
                    nx /= nLen;
                    ny /= nLen;

                    const ds = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
                    segments.push({x0: p0[0], y0: p0[1], x1: p1[0], y1: p1[1], mx, my, ds, p: pEq, nx, ny});
                }
            }
        }

        // Integrate distributed pressure forces, torque about Body A center, and center of pressure.
        let fx = 0;
        let fy = 0;
        let torque = 0;
        let sumW = 0;
        let copX = 0;
        let copY = 0;

        for (let i = 0; i < segments.length; i++) {
            const seg = segments[i];
            const dF = seg.p * seg.ds * 0.55;
            const dfx = dF * seg.nx;
            const dfy = dF * seg.ny;
            fx += dfx;
            fy += dfy;
            torque += (seg.mx - state.x) * dfy - (seg.my - state.y) * dfx;
            sumW += seg.p * seg.ds;
            copX += seg.p * seg.ds * seg.mx;
            copY += seg.p * seg.ds * seg.my;
        }

        const inContact = segments.length > 0 && sumW > 1e-5;
        if (inContact) {
            copX /= sumW;
            copY /= sumW;
        }
        const forceMag = Math.hypot(fx, fy);
        const normalDeg = inContact ? Math.atan2(fx, fy) / DEG : 0;

        // Sort segments along x for evenly-spaced arrow sampling.
        segments.sort((a, b) => a.mx - b.mx);

        // Compute inward taxel rays along Body A's lower surface to the equilibrium surface.
        const taxels = [];
        const c = Math.cos(state.tilt);
        const s = Math.sin(state.tilt);
        const numTaxels = 19;
        for (let t = 0; t < numTaxels; t++) {
            const frac = (t + 0.5) / numTaxels;
            const ang = Math.PI + 0.14 * Math.PI + frac * (0.72 * Math.PI);
            const ux = Math.cos(ang);
            const uy = Math.sin(ang);
            let lo = 0;
            let hi = 9.0;
            for (let it = 0; it < 16; it++) {
                const mid = 0.5 * (lo + hi);
                if (evalBodyALocal(ux * mid, uy * mid, preset.bodyAType) < 0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const r = 0.5 * (lo + hi);
            const lx = ux * r;
            const ly = uy * r;
            const wx = state.x + lx * c - ly * s;
            const wy = state.y + lx * s + ly * c;
            // Outward normal of Body A at (wx, wy); taxel marches inward (-nx, -ny).
            const gA = gradSdf(sdfA, wx, wy);
            const inX = -gA[0];
            const inY = -gA[1];
            const dB0 = sdfB(wx, wy);
            if (dB0 >= 0) {
                taxels.push({wx, wy, hitX: wx, hitY: wy, depth: 0});
                continue;
            }
            // March inward until pA >= pB (diff >= 0).
            let stepT = 0;
            let hit = false;
            const maxDepth = 5.5;
            const stepSize = 0.12;
            for (let d = stepSize; d <= maxDepth; d += stepSize) {
                const qx = wx + inX * d;
                const qy = wy + inY * d;
                const f = -kA * sdfA(qx, qy) + kB * sdfB(qx, qy);
                if (f >= 0) {
                    // Refine root with bisection.
                    let a = d - stepSize;
                    let b = d;
                    for (let bi = 0; bi < 10; bi++) {
                        const m = 0.5 * (a + b);
                        const fm = -kA * sdfA(wx + inX * m, wy + inY * m) + kB * sdfB(wx + inX * m, wy + inY * m);
                        if (fm >= 0) {
                            b = m;
                        } else {
                            a = m;
                        }
                    }
                    stepT = 0.5 * (a + b);
                    hit = true;
                    break;
                }
            }
            taxels.push({
                wx,
                wy,
                hitX: wx + inX * (hit ? stepT : 0),
                hitY: wy + inY * (hit ? stepT : 0),
                depth: hit ? stepT : 0,
            });
        }

        return {
            inContact,
            phiA,
            phiB,
            pMin,
            maxP,
            segments,
            fx,
            fy,
            forceMag,
            torque,
            copX,
            copY,
            normalDeg,
            taxels,
        };
    };

    // -- Inferno-inspired palette for overlap pressure field ----------------------------------------------------------

    const INFERNO_STOPS = [
        [20, 11, 52],
        [101, 21, 110],
        [182, 54, 121],
        [237, 105, 37],
        [252, 205, 37],
    ];

    const sampleInferno = (t) => {
        const u = Math.max(0, Math.min(1, t)) * (INFERNO_STOPS.length - 1);
        const idx = Math.min(Math.floor(u), INFERNO_STOPS.length - 2);
        const f = u - idx;
        const a = INFERNO_STOPS[idx];
        const b = INFERNO_STOPS[idx + 1];
        return [
            Math.round(a[0] + (b[0] - a[0]) * f),
            Math.round(a[1] + (b[1] - a[1]) * f),
            Math.round(a[2] + (b[2] - a[2]) * f),
        ];
    };

    // -- Canvas rendering helpers -------------------------------------------------------------------------------------

    const readTheme = (root) => {
        const cs = getComputedStyle(root);
        const get = (v) => cs.getPropertyValue(v).trim();
        return {
            ink: get("--hydro-ink"),
            muted: get("--hydro-muted"),
            faint: get("--hydro-faint"),
            surface: get("--hydro-surface"),
            bodyA: get("--hydro-body-a"),
            bodyAFill: get("--hydro-body-a-fill"),
            bodyB: get("--hydro-body-b"),
            bodyBFill: get("--hydro-body-b-fill"),
            point: get("--hydro-point"),
            hydro: get("--hydro-hydro"),
            eq: get("--hydro-eq"),
            taxel: get("--hydro-taxel"),
            grid: get("--hydro-grid"),
        };
    };

    const drawArrow = (ctx, x0, y0, x1, y1, color, lineWidth = 2.0, headLen = 7.5) => {
        const dx = x1 - x0;
        const dy = y1 - y0;
        const len = Math.hypot(dx, dy);
        if (len < 1.5) {
            return;
        }
        const ux = dx / len;
        const uy = dy / len;
        const hl = Math.min(headLen, len * 0.45);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1 - ux * hl * 0.75, y1 - uy * hl * 0.75);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x1 - ux * hl - uy * hl * 0.45, y1 - uy * hl + ux * hl * 0.45);
        ctx.lineTo(x1 - ux * hl + uy * hl * 0.45, y1 - uy * hl - ux * hl * 0.45);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
    };

    // Draw zero-level or iso-level contour of a scalar grid using marching squares.
    const drawContour = (ctx, grid, nCols, nRows, level, toPx, color, lineWidth, dash = []) => {
        const dx = (X_MAX - X_MIN) / (nCols - 1);
        const dy = (Y_MAX - Y_MIN) / (nRows - 1);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.setLineDash(dash);
        ctx.beginPath();

        const lerpPt = (x0, y0, v0, x1, y1, v1) => {
            const dv = v1 - v0;
            const t = Math.abs(dv) > 1e-12 ? (level - v0) / dv : 0.5;
            const tc = Math.max(0, Math.min(1, t));
            return toPx(x0 + tc * (x1 - x0), y0 + tc * (y1 - y0));
        };

        for (let j = 0; j < nRows - 1; j++) {
            const y0 = Y_MIN + j * dy;
            const y1 = y0 + dy;
            const r0 = j * nCols;
            const r1 = (j + 1) * nCols;
            for (let i = 0; i < nCols - 1; i++) {
                const v00 = grid[r0 + i];
                const v10 = grid[r0 + i + 1];
                const v11 = grid[r1 + i + 1];
                const v01 = grid[r1 + i];
                const x0 = X_MIN + i * dx;
                const x1 = x0 + dx;

                const pts = [];
                if ((v00 <= level && v10 > level) || (v00 > level && v10 <= level)) {
                    pts.push(lerpPt(x0, y0, v00, x1, y0, v10));
                }
                if ((v10 <= level && v11 > level) || (v10 > level && v11 <= level)) {
                    pts.push(lerpPt(x1, y0, v10, x1, y1, v11));
                }
                if ((v11 <= level && v01 > level) || (v11 > level && v01 <= level)) {
                    pts.push(lerpPt(x1, y1, v11, x0, y1, v01));
                }
                if ((v01 <= level && v00 > level) || (v01 > level && v00 <= level)) {
                    pts.push(lerpPt(x0, y1, v01, x0, y0, v00));
                }
                if (pts.length >= 2) {
                    ctx.moveTo(pts[0][0], pts[0][1]);
                    ctx.lineTo(pts[1][0], pts[1][1]);
                }
            }
        }
        ctx.stroke();
        ctx.restore();
    };

    // -- Widget initialization ----------------------------------------------------------------------------------------

    const mountViewer = (root) => {
        const defaultPresetKey = root.dataset.preset && PRESETS[root.dataset.preset] ? root.dataset.preset : "corner";
        let presetKey = defaultPresetKey;
        let preset = PRESETS[presetKey];

        const state = {
            x: preset.init.x,
            y: preset.init.y,
            tilt: preset.init.tiltDeg * DEG,
            khRatio: preset.init.khRatio,
            showIsolines: false,
            showPressure: true,
            showTaxels: true,
            autoRock: false,
            hasInteracted: false,
            rockPhase: 0,
        };

        const history = {
            ptTorque: [],
            hyTorque: [],
        };

        root.innerHTML = `
            <div class="hydro-header">
                <p class="hydro-title">Interactive 2D Comparison: Point Contact vs. Hydroelastic Contact</p>
                <p class="hydro-hint">Drag the blue fingertip in either panel (or press Auto-rock) to feel how contact forces respond.</p>
            </div>
            <div class="hydro-controls">
                <label class="hydro-control">
                    <span class="hydro-control-label">Contact geometry</span>
                    <select data-role="preset"></select>
                </label>
                <label class="hydro-control">
                    <span class="hydro-control-label">Fingertip tilt</span>
                    <span class="hydro-control-value" data-role="tilt-val"></span>
                    <input type="range" min="-35" max="35" step="0.5" data-role="tilt">
                </label>
                <label class="hydro-control">
                    <span class="hydro-control-label">Stiffness ratio (k<sub>h,B</sub> / k<sub>h,A</sub>)</span>
                    <span class="hydro-control-value" data-role="kh-val"></span>
                    <input type="range" min="-0.7" max="1.3" step="0.01" data-role="kh">
                </label>
            </div>
            <div class="hydro-toolbar">
                <div class="hydro-toggles">
                    <label class="hydro-toggle"><input type="checkbox" data-role="pressure" checked> Pressure field</label>
                    <label class="hydro-toggle"><input type="checkbox" data-role="taxels" checked> Taxel rays</label>
                    <label class="hydro-toggle"><input type="checkbox" data-role="isolines"> SDF isolines</label>
                </div>
                <div class="hydro-actions">
                    <button type="button" class="hydro-btn" data-role="rock">Auto-rock</button>
                    <button type="button" class="hydro-btn" data-role="reset">Reset</button>
                </div>
            </div>
            <div class="hydro-panels">
                <div class="hydro-panel">
                    <div class="hydro-panel-bar">
                        <span class="hydro-panel-title"><span class="hydro-swatch hydro-swatch-point"></span>Point Contact</span>
                        <span class="hydro-panel-stat" data-role="stat-point"></span>
                    </div>
                    <canvas class="hydro-canvas" data-role="canvas-point" aria-label="Point contact 2D interactive viewport"></canvas>
                </div>
                <div class="hydro-panel">
                    <div class="hydro-panel-bar">
                        <span class="hydro-panel-title"><span class="hydro-swatch hydro-swatch-hydro"></span>Hydroelastic Contact</span>
                        <span class="hydro-panel-stat" data-role="stat-hydro"></span>
                    </div>
                    <canvas class="hydro-canvas" data-role="canvas-hydro" aria-label="Hydroelastic contact 2D interactive viewport"></canvas>
                </div>
            </div>
            <div class="hydro-trace-wrap">
                <div class="hydro-trace-bar">
                    <span class="hydro-trace-title">Net Contact Torque Over Time (Drag or Auto-rock to compare continuity)</span>
                    <div class="hydro-legend">
                        <span class="hydro-legend-item" style="color: var(--hydro-point);"><span class="hydro-legend-line is-dashed"></span>Point contact</span>
                        <span class="hydro-legend-item" style="color: var(--hydro-hydro);"><span class="hydro-legend-line"></span>Hydroelastic</span>
                    </div>
                </div>
                <canvas class="hydro-trace-canvas" data-role="canvas-trace" aria-label="Contact torque continuity trace"></canvas>
            </div>
            <div class="hydro-key">
                <span class="hydro-key-item"><span class="hydro-key-dot" style="background: var(--hydro-eq);"></span><span>Equilibrium surface (p<sub>A</sub> = p<sub>B</sub>) &amp; CoP</span></span>
                <span class="hydro-key-item"><span class="hydro-key-dot" style="background: var(--hydro-hydro);"></span><span>Distributed normal forces &amp; F<sub>net</sub></span></span>
                <span class="hydro-key-item"><span class="hydro-key-dot" style="background: var(--hydro-taxel);"></span><span>Inward taxel deformation d<sub>i</sub></span></span>
            </div>
            <p class="hydro-caption" data-role="caption"></p>
        `;

        const q = (role) => root.querySelector(`[data-role="${role}"]`);
        const presetSelect = q("preset");
        const tiltInput = q("tilt");
        const tiltVal = q("tilt-val");
        const khInput = q("kh");
        const khVal = q("kh-val");
        const pressureChk = q("pressure");
        const taxelsChk = q("taxels");
        const isolinesChk = q("isolines");
        const rockBtn = q("rock");
        const resetBtn = q("reset");
        const statPoint = q("stat-point");
        const statHydro = q("stat-hydro");
        const captionEl = q("caption");
        const canvasPoint = q("canvas-point");
        const canvasHydro = q("canvas-hydro");
        const canvasTrace = q("canvas-trace");

        Object.entries(PRESETS).forEach(([key, cfg]) => {
            const opt = document.createElement("option");
            opt.value = key;
            opt.textContent = cfg.label;
            if (key === presetKey) {
                opt.selected = true;
            }
            presetSelect.appendChild(opt);
        });

        const syncControls = () => {
            const tiltDeg = state.tilt / DEG;
            tiltInput.value = tiltDeg.toFixed(1);
            tiltVal.textContent = `${tiltDeg >= 0 ? "+" : ""}${tiltDeg.toFixed(0)}°`;
            khInput.value = Math.log10(state.khRatio).toFixed(2);
            khVal.textContent = `${state.khRatio.toFixed(1)}:1`;
            pressureChk.checked = state.showPressure;
            taxelsChk.checked = state.showTaxels;
            isolinesChk.checked = state.showIsolines;
            rockBtn.classList.toggle("is-active", state.autoRock);
            rockBtn.textContent = state.autoRock ? "Pause rock" : "Auto-rock";
            captionEl.textContent = preset.summary;
        };

        const applyPreset = (key) => {
            presetKey = key;
            preset = PRESETS[key];
            state.x = preset.init.x;
            state.y = preset.init.y;
            state.tilt = preset.init.tiltDeg * DEG;
            state.khRatio = preset.init.khRatio;
            state.rockPhase = 0;
            history.ptTorque.length = 0;
            history.hyTorque.length = 0;
            syncControls();
            render(true);
        };

        const sizeCanvas = (canvas) => {
            const rect = canvas.getBoundingClientRect();
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            const w = Math.max(1, Math.round(rect.width * dpr));
            const h = Math.max(1, Math.round(rect.height * dpr));
            if (canvas.width !== w || canvas.height !== h) {
                canvas.width = w;
                canvas.height = h;
            }
            return {w: rect.width, h: rect.height, dpr};
        };

        // Shared offscreen buffer for pixel-accurate overlap pressure heatmap & Body B fill.
        const fieldCanvas = document.createElement("canvas");
        fieldCanvas.width = GRID_X + 1;
        fieldCanvas.height = GRID_Y + 1;
        const fieldCtx = fieldCanvas.getContext("2d");
        const fieldImg = fieldCtx.createImageData(GRID_X + 1, GRID_Y + 1);

        const drawBaseScene = (ctx, w, h, theme, contourA, hydro, mode) => {
            const toPx = (wx, wy) => [
                ((wx - X_MIN) / (X_MAX - X_MIN)) * w,
                ((Y_MAX - wy) / (Y_MAX - Y_MIN)) * h,
            ];

            ctx.fillStyle = theme.surface;
            ctx.fillRect(0, 0, w, h);

            // Subtle millimeter background grid.
            ctx.save();
            ctx.strokeStyle = theme.grid;
            ctx.lineWidth = 1;
            ctx.beginPath();
            for (let gx = -15; gx <= 15; gx += 3) {
                const p0 = toPx(gx, Y_MIN);
                const p1 = toPx(gx, Y_MAX);
                ctx.moveTo(p0[0], p0[1]);
                ctx.lineTo(p1[0], p1[1]);
            }
            for (let gy = -9; gy <= 12; gy += 3) {
                const p0 = toPx(X_MIN, gy);
                const p1 = toPx(X_MAX, gy);
                ctx.moveTo(p0[0], p0[1]);
                ctx.lineTo(p1[0], p1[1]);
            }
            ctx.stroke();
            ctx.restore();

            // Render Body B interior fill + optional overlap pressure heatmap via ImageData.
            const nCols = GRID_X + 1;
            const nRows = GRID_Y + 1;
            const data = fieldImg.data;
            const isDark = document.documentElement.getAttribute("data-theme") === "dark";
            const bR = isDark ? 154 : 90;
            const bG = isDark ? 167 : 102;
            const bB = isDark ? 184 : 120;
            const bAlpha = isDark ? 44 : 42;
            const pScale = Math.max(hydro.maxP, 0.45);

            for (let j = 0; j < nRows; j++) {
                const imgRow = (nRows - 1 - j) * nCols;
                const gridRow = j * nCols;
                for (let i = 0; i < nCols; i++) {
                    const gIdx = gridRow + i;
                    const oIdx = (imgRow + i) * 4;
                    const a = hydro.phiA[gIdx];
                    const b = hydro.phiB[gIdx];
                    if (mode === "hydro" && state.showPressure && a < 0 && b < 0) {
                        const t = Math.pow(Math.min(1, hydro.pMin[gIdx] / pScale), 0.72);
                        const rgb = sampleInferno(t);
                        data[oIdx] = rgb[0];
                        data[oIdx + 1] = rgb[1];
                        data[oIdx + 2] = rgb[2];
                        data[oIdx + 3] = 205;
                    } else if (mode === "point" && a < 0 && b < 0) {
                        data[oIdx] = isDark ? 255 : 217;
                        data[oIdx + 1] = isDark ? 107 : 72;
                        data[oIdx + 2] = isDark ? 74 : 38;
                        data[oIdx + 3] = 68;
                    } else if (b < 0) {
                        data[oIdx] = bR;
                        data[oIdx + 1] = bG;
                        data[oIdx + 2] = bB;
                        data[oIdx + 3] = bAlpha;
                    } else {
                        data[oIdx + 3] = 0;
                    }
                }
            }
            fieldCtx.putImageData(fieldImg, 0, 0);
            ctx.drawImage(fieldCanvas, 0, 0, w, h);

            // Optional SDF isolines for Body A and Body B.
            if (state.showIsolines) {
                for (const iso of [-2.4, -1.2, 1.2, 2.4]) {
                    drawContour(ctx, hydro.phiA, nCols, nRows, iso, toPx, theme.bodyA, 0.8, iso > 0 ? [3, 3] : []);
                    drawContour(ctx, hydro.phiB, nCols, nRows, iso, toPx, theme.bodyB, 0.8, iso > 0 ? [3, 3] : []);
                }
            }

            // Body B outline.
            drawContour(ctx, hydro.phiB, nCols, nRows, 0, toPx, theme.bodyB, 2.0);

            // Body A translucent fill + crisp outline.
            ctx.save();
            ctx.beginPath();
            contourA.forEach((pt, idx) => {
                const p = toPx(pt[0], pt[1]);
                if (idx === 0) {
                    ctx.moveTo(p[0], p[1]);
                } else {
                    ctx.lineTo(p[0], p[1]);
                }
            });
            ctx.closePath();
            ctx.fillStyle = theme.bodyAFill;
            ctx.fill();
            ctx.strokeStyle = theme.bodyA;
            ctx.lineWidth = 2.1;
            ctx.stroke();
            ctx.restore();

            // Center drag crosshair on Body A.
            const cPx = toPx(state.x, state.y);
            ctx.save();
            ctx.strokeStyle = theme.bodyA;
            ctx.fillStyle = theme.surface;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(cPx[0], cPx[1], 4.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.restore();

            return toPx;
        };

        const renderPointPanel = (theme, contourA, pt, hydro) => {
            const {w, h, dpr} = sizeCanvas(canvasPoint);
            const ctx = canvasPoint.getContext("2d");
            ctx.save();
            ctx.scale(dpr, dpr);
            const toPx = drawBaseScene(ctx, w, h, theme, contourA, hydro, "point");
            const pxPerMm = w / (X_MAX - X_MIN);

            if (pt.inContact) {
                const p = toPx(pt.x, pt.y);
                const arrowLenMm = Math.min(8.5, 1.8 + pt.forceMag * 0.65);
                const tip = toPx(pt.x + pt.nx * arrowLenMm, pt.y + pt.ny * arrowLenMm);

                // Discrete contact force arrow.
                drawArrow(ctx, p[0], p[1], tip[0], tip[1], theme.point, 3.0, 9.5);

                // Glowing discrete contact point marker.
                ctx.save();
                ctx.fillStyle = theme.point;
                ctx.strokeStyle = theme.surface;
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.arc(p[0], p[1], 5.4, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
                ctx.restore();

                // Clean pill label below/beside contact point so it never collides with outlines.
                const lbl = `d = ${pt.depth.toFixed(2)} mm`;
                ctx.save();
                ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
                const tw = ctx.measureText(lbl).width;
                const lx = Math.min(w - tw - 14, Math.max(8, p[0] + 10));
                const ly = Math.min(h - 14, Math.max(20, p[1] + 16));
                ctx.fillStyle = theme.surface;
                ctx.globalAlpha = 0.88;
                ctx.fillRect(lx - 4, ly - 11, tw + 8, 15);
                ctx.globalAlpha = 1;
                ctx.fillStyle = theme.point;
                ctx.fillText(lbl, lx, ly);
                ctx.restore();
            } else {
                ctx.save();
                ctx.fillStyle = theme.muted;
                ctx.font = "500 12px system-ui, -apple-system, sans-serif";
                ctx.fillText("No contact (drag fingertip down)", 12, 22);
                ctx.restore();
            }

            if (!state.hasInteracted && !state.autoRock) {
                const hintP = toPx(state.x, state.y + 4.9);
                ctx.save();
                ctx.fillStyle = theme.muted;
                ctx.font = "500 11px system-ui, -apple-system, sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("Drag me", hintP[0], Math.max(16, hintP[1]));
                ctx.restore();
            }

            ctx.restore();
            statPoint.textContent = pt.inContact
                ? `1 pt | n=${pt.normalDeg >= 0 ? "+" : ""}${pt.normalDeg.toFixed(0)}° | τ=${pt.torque >= 0 ? "+" : ""}${pt.torque.toFixed(1)}`
                : "0 pts";
            void pxPerMm;
        };

        const renderHydroPanel = (theme, contourA, hydro) => {
            const {w, h, dpr} = sizeCanvas(canvasHydro);
            const ctx = canvasHydro.getContext("2d");
            ctx.save();
            ctx.scale(dpr, dpr);
            const toPx = drawBaseScene(ctx, w, h, theme, contourA, hydro, "hydro");

            // Optional inward taxel deformation rays (TactileSensor readout).
            if (state.showTaxels) {
                ctx.save();
                for (let i = 0; i < hydro.taxels.length; i++) {
                    const tx = hydro.taxels[i];
                    const p0 = toPx(tx.wx, tx.wy);
                    if (tx.depth > 0.05) {
                        const p1 = toPx(tx.hitX, tx.hitY);
                        ctx.strokeStyle = theme.taxel;
                        ctx.lineWidth = 1.6;
                        ctx.beginPath();
                        ctx.moveTo(p0[0], p0[1]);
                        ctx.lineTo(p1[0], p1[1]);
                        ctx.stroke();

                        ctx.fillStyle = theme.taxel;
                        ctx.beginPath();
                        ctx.arc(p1[0], p1[1], 2.2, 0, Math.PI * 2);
                        ctx.fill();
                    }
                    ctx.fillStyle = tx.depth > 0.05 ? theme.taxel : theme.bodyA;
                    ctx.globalAlpha = tx.depth > 0.05 ? 0.95 : 0.45;
                    ctx.beginPath();
                    ctx.arc(p0[0], p0[1], 1.9, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.globalAlpha = 1;
                }
                ctx.restore();
            }

            if (hydro.inContact) {
                // Draw continuous equilibrium pressure surface (p_A = p_B).
                ctx.save();
                ctx.strokeStyle = theme.eq;
                ctx.lineWidth = 3.0;
                ctx.lineCap = "round";
                ctx.beginPath();
                for (let i = 0; i < hydro.segments.length; i++) {
                    const seg = hydro.segments[i];
                    const p0 = toPx(seg.x0, seg.y0);
                    const p1 = toPx(seg.x1, seg.y1);
                    ctx.moveTo(p0[0], p0[1]);
                    ctx.lineTo(p1[0], p1[1]);
                }
                ctx.stroke();
                ctx.restore();

                // Sample evenly spaced distributed normal force arrows along the equilibrium surface.
                const maxArrows = 13;
                const stride = Math.max(1, Math.floor(hydro.segments.length / maxArrows));
                const pNorm = Math.max(hydro.maxP, 0.5);
                ctx.save();
                ctx.globalAlpha = 0.65;
                for (let i = Math.floor(stride / 2); i < hydro.segments.length; i += stride) {
                    const seg = hydro.segments[i];
                    const lenMm = 0.7 + (seg.p / pNorm) * 3.8;
                    const a0 = toPx(seg.mx, seg.my);
                    const a1 = toPx(seg.mx + seg.nx * lenMm, seg.my + seg.ny * lenMm);
                    drawArrow(ctx, a0[0], a0[1], a1[0], a1[1], theme.hydro, 1.5, 5.2);
                }
                ctx.restore();

                // Resultant net force anchored at Center of Pressure (CoP) with subtle halo for contrast.
                const copPx = toPx(hydro.copX, hydro.copY);
                const dirX = hydro.fx / (hydro.forceMag || 1);
                const dirY = hydro.fy / (hydro.forceMag || 1);
                const resLenMm = Math.min(8.5, 2.4 + hydro.forceMag * 0.45);
                const resTip = toPx(hydro.copX + dirX * resLenMm, hydro.copY + dirY * resLenMm);
                drawArrow(ctx, copPx[0], copPx[1], resTip[0], resTip[1], theme.surface, 5.6, 11.5);
                drawArrow(ctx, copPx[0], copPx[1], resTip[0], resTip[1], theme.hydro, 3.2, 9.8);

                ctx.save();
                ctx.fillStyle = theme.eq;
                ctx.strokeStyle = theme.surface;
                ctx.lineWidth = 2.0;
                ctx.beginPath();
                ctx.arc(copPx[0], copPx[1], 4.8, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
                ctx.restore();
            } else {
                ctx.save();
                ctx.fillStyle = theme.muted;
                ctx.font = "500 12px system-ui, -apple-system, sans-serif";
                ctx.fillText("No contact (drag fingertip down)", 12, 22);
                ctx.restore();
            }

            ctx.restore();
            statHydro.textContent = hydro.inContact
                ? `patch | n=${hydro.normalDeg >= 0 ? "+" : ""}${hydro.normalDeg.toFixed(0)}° | τ=${hydro.torque >= 0 ? "+" : ""}${hydro.torque.toFixed(1)}`
                : "no patch";
        };

        const renderTrace = (theme) => {
            const {w, h, dpr} = sizeCanvas(canvasTrace);
            const ctx = canvasTrace.getContext("2d");
            ctx.save();
            ctx.scale(dpr, dpr);
            ctx.fillStyle = theme.surface;
            ctx.fillRect(0, 0, w, h);

            const midY = h * 0.5;
            ctx.strokeStyle = theme.faint;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(0, midY);
            ctx.lineTo(w, midY);
            ctx.stroke();

            const n = history.ptTorque.length;
            if (n < 2) {
                ctx.fillStyle = theme.muted;
                ctx.font = "500 11px system-ui, -apple-system, sans-serif";
                ctx.fillText("Drag the fingertip or click Auto-rock to record net contact torque...", 12, midY + 4);
                ctx.restore();
                return;
            }

            let maxAbs = 8;
            for (let i = 0; i < n; i++) {
                maxAbs = Math.max(maxAbs, Math.abs(history.ptTorque[i]), Math.abs(history.hyTorque[i]));
            }
            const yScale = (h * 0.4) / maxAbs;
            const xStep = w / (TRACE_LEN - 1);
            const xStart = w - (n - 1) * xStep;

            const plotLine = (arr, color, dashed) => {
                ctx.save();
                ctx.strokeStyle = color;
                ctx.lineWidth = dashed ? 2.0 : 2.3;
                if (dashed) {
                    ctx.setLineDash([5, 4]);
                }
                ctx.beginPath();
                for (let i = 0; i < arr.length; i++) {
                    const px = xStart + i * xStep;
                    const py = midY - arr[i] * yScale;
                    if (i === 0) {
                        ctx.moveTo(px, py);
                    } else {
                        ctx.lineTo(px, py);
                    }
                }
                ctx.stroke();
                ctx.restore();
            };

            plotLine(history.ptTorque, theme.point, true);
            plotLine(history.hyTorque, theme.hydro, false);

            ctx.fillStyle = theme.muted;
            ctx.font = "500 10px ui-monospace, SFMono-Regular, Menlo, monospace";
            ctx.fillText("0", 6, midY - 3);
            ctx.restore();
        };

        const render = (recordSample = false) => {
            const theme = readTheme(root);
            const contourA = sampleBodyAContour(state, preset.bodyAType);
            const pt = solvePointContact(state, preset, contourA);
            const hydro = solveHydroelastic(state, preset);

            if (recordSample) {
                history.ptTorque.push(pt.torque);
                history.hyTorque.push(hydro.torque);
                if (history.ptTorque.length > TRACE_LEN) {
                    history.ptTorque.shift();
                    history.hyTorque.shift();
                }
            }

            renderPointPanel(theme, contourA, pt, hydro);
            renderHydroPanel(theme, contourA, hydro);
            renderTrace(theme);
        };

        // -- Pointer dragging on either canvas ------------------------------------------------------------------------

        const attachDrag = (canvas) => {
            let dragging = false;
            let offsetX = 0;
            let offsetY = 0;

            const clientToWorld = (ev) => {
                const rect = canvas.getBoundingClientRect();
                const u = (ev.clientX - rect.left) / rect.width;
                const v = (ev.clientY - rect.top) / rect.height;
                return [X_MIN + u * (X_MAX - X_MIN), Y_MAX - v * (Y_MAX - Y_MIN)];
            };

            canvas.addEventListener("pointerdown", (ev) => {
                const [wx, wy] = clientToWorld(ev);
                dragging = true;
                state.hasInteracted = true;
                if (state.autoRock) {
                    state.autoRock = false;
                    syncControls();
                }
                // If clicking near Body A, preserve offset; otherwise snap Body A smoothly to pointer.
                if (evalBodyA(wx, wy, state, preset.bodyAType) < 2.5) {
                    offsetX = state.x - wx;
                    offsetY = state.y - wy;
                } else {
                    offsetX = 0;
                    offsetY = 0;
                    state.x = Math.max(-13, Math.min(13, wx));
                    state.y = Math.max(-3.5, Math.min(10.5, wy));
                    render(true);
                }
                canvas.classList.add("is-dragging");
                canvas.setPointerCapture(ev.pointerId);
            });

            canvas.addEventListener("pointermove", (ev) => {
                if (!dragging) {
                    return;
                }
                const [wx, wy] = clientToWorld(ev);
                state.x = Math.max(-13, Math.min(13, wx + offsetX));
                state.y = Math.max(-3.5, Math.min(10.5, wy + offsetY));
                render(true);
            });

            const endDrag = (ev) => {
                if (!dragging) {
                    return;
                }
                dragging = false;
                canvas.classList.remove("is-dragging");
                if (canvas.hasPointerCapture(ev.pointerId)) {
                    canvas.releasePointerCapture(ev.pointerId);
                }
            };
            canvas.addEventListener("pointerup", endDrag);
            canvas.addEventListener("pointercancel", endDrag);
        };

        attachDrag(canvasPoint);
        attachDrag(canvasHydro);

        // -- Control listeners ----------------------------------------------------------------------------------------

        presetSelect.addEventListener("change", () => applyPreset(presetSelect.value));
        tiltInput.addEventListener("input", () => {
            state.autoRock = false;
            state.hasInteracted = true;
            state.tilt = parseFloat(tiltInput.value) * DEG;
            syncControls();
            render(true);
        });
        khInput.addEventListener("input", () => {
            state.khRatio = Math.pow(10, parseFloat(khInput.value));
            syncControls();
            render(true);
        });
        pressureChk.addEventListener("change", () => {
            state.showPressure = pressureChk.checked;
            render(false);
        });
        taxelsChk.addEventListener("change", () => {
            state.showTaxels = taxelsChk.checked;
            render(false);
        });
        isolinesChk.addEventListener("change", () => {
            state.showIsolines = isolinesChk.checked;
            render(false);
        });
        resetBtn.addEventListener("click", () => {
            state.autoRock = false;
            applyPreset(presetKey);
        });

        let rafId = null;
        let lastTime = 0;
        const stepRock = (now) => {
            if (!state.autoRock) {
                rafId = null;
                return;
            }
            const dt = lastTime ? Math.min(0.05, (now - lastTime) / 1000) : 0.016;
            lastTime = now;
            state.rockPhase += dt * 1.15;
            const r = preset.rock;
            state.x = r.cx + Math.sin(state.rockPhase) * r.ampX;
            state.y = r.baseY + Math.cos(state.rockPhase * 2.0) * r.ampY;
            state.tilt = Math.sin(state.rockPhase * 0.85) * r.ampTilt * DEG;
            syncControls();
            render(true);
            rafId = requestAnimationFrame(stepRock);
        };

        rockBtn.addEventListener("click", () => {
            state.autoRock = !state.autoRock;
            state.hasInteracted = true;
            syncControls();
            if (state.autoRock && rafId === null) {
                lastTime = 0;
                rafId = requestAnimationFrame(stepRock);
            }
        });

        // Re-render on resize or Sphinx light/dark theme toggle.
        const ro = new ResizeObserver(() => render(false));
        ro.observe(root);
        const mo = new MutationObserver(() => render(false));
        mo.observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});

        syncControls();
        render(true);
    };

    const boot = () => {
        document.querySelectorAll("[data-hydroelastic-viewer]").forEach(mountViewer);
    };

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", boot);
    } else {
        boot();
    }
})();
