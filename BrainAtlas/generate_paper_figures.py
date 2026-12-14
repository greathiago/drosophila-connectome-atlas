#!/usr/bin/env python3
"""
Generate 5 publication-grade 300-DPI English scientific figures for the
FlyWire v783 Drosophila melanogaster Whole-Brain Connectome Functional Atlas,
3D Volumetric Validation, Virtual Neurophysiology, Sensitivity Analysis, and
Causal In Silico Ablation manuscript.

Pure NumPy + Pillow (PIL) with Windows Segoe UI TrueType typography and
clean publication aesthetics. 100% reproducible from:
  - <FLYWIRE_ATLAS_DATA_DIR>/brain_atlas/flywire_v783_connectome_stats.json
  - <FLYWIRE_ATLAS_DATA_DIR>/brain_atlas/flywire_v783_experiments.json
  - <FLYWIRE_ATLAS_DATA_DIR>/brain_atlas/flywire_v783_geometry_validation.json
  - BrainAtlasViewer/data/atlases/flywire_v783/manifest.json
  - BrainAtlasViewer/data/atlases/flywire_v783/neurons_sample.bin
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("FLYWIRE_ATLAS_DATA_DIR", str(REPO_ROOT / "data")))
STATS_PATH = DATA_ROOT / "brain_atlas" / "flywire_v783_connectome_stats.json"
EXPERIMENTS_PATH = DATA_ROOT / "brain_atlas" / "flywire_v783_experiments.json"
GEOMETRY_PATH = DATA_ROOT / "brain_atlas" / "flywire_v783_geometry_validation.json"
ATLAS_DIR = REPO_ROOT / "BrainAtlasViewer" / "data" / "atlases" / "flywire_v783"
MANIFEST_PATH = ATLAS_DIR / "manifest.json"
NEURONS_BIN_PATH = ATLAS_DIR / "neurons_sample.bin"
NEURONS_META_PATH = ATLAS_DIR / "neurons_sample_meta.json"
OUT_DIR = REPO_ROOT / "papers" / "figures"

FONT_DIR = Path(r"C:\Windows\Fonts")


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / name
    if path.exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


F_TITLE = lambda s: load_font("segoeuib.ttf", s)
F_REG = lambda s: load_font("segoeui.ttf", s)
F_ITALIC = lambda s: load_font("segoeuii.ttf", s)
F_MONO = lambda s: load_font("consola.ttf", s)
F_MONO_B = lambda s: load_font("consolab.ttf", s)


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------
def hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def blend_rgb(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def cmap_plasma_light(val: float) -> Tuple[int, int, int]:
    """Perceptually clean white -> ice-blue -> indigo -> magenta -> crimson colormap."""
    stops = [
        (0.00, (248, 250, 252)),
        (0.12, (224, 242, 254)),
        (0.30, (125, 211, 252)),
        (0.50, (59, 130, 246)),
        (0.68, (99, 102, 241)),
        (0.84, (192, 38, 211)),
        (1.00, (225, 29, 72)),
    ]
    v = max(0.0, min(1.0, val))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if v <= t1:
            return blend_rgb(c0, c1, (v - t0) / max(1e-9, t1 - t0))
    return stops[-1][1]


def cmap_heat(val: float) -> Tuple[int, int, int]:
    """Clean scientific heatmap: off-white -> pale yellow -> orange -> crimson -> deep maroon."""
    stops = [
        (0.00, (248, 250, 252)),
        (0.15, (254, 243, 199)),
        (0.38, (253, 186, 116)),
        (0.62, (249, 115, 22)),
        (0.82, (220, 38, 38)),
        (1.00, (127, 29, 29)),
    ]
    v = max(0.0, min(1.0, val))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if v <= t1:
            return blend_rgb(c0, c1, (v - t0) / max(1e-9, t1 - t0))
    return stops[-1][1]


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
BG = (255, 255, 255)
PANEL_BG = (249, 250, 251)
BORDER = (203, 213, 225)
TEXT_DARK = (15, 23, 42)
TEXT_MED = (71, 85, 105)
TEXT_LIGHT = (100, 116, 139)
GRID = (226, 232, 240)


def draw_panel_box(draw: ImageDraw.ImageDraw, rect: Tuple[int, int, int, int], label: str, title: str):
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle(rect, radius=14, fill=PANEL_BG, outline=BORDER, width=2)
    draw.rounded_rectangle((x0 + 16, y0 + 14, x0 + 54, y0 + 52), radius=8, fill=TEXT_DARK)
    draw.text((x0 + 35, y0 + 33), label, fill=(255, 255, 255), font=F_TITLE(24), anchor="mm")
    draw.text((x0 + 68, y0 + 33), title, fill=TEXT_DARK, font=F_TITLE(23), anchor="lm")


def draw_header(draw: ImageDraw.ImageDraw, width: int, title: str, subtitle: str):
    draw.rectangle((0, 0, width, 118), fill=(15, 23, 42))
    draw.text((44, 40), title, fill=(255, 255, 255), font=F_TITLE(31), anchor="lm")
    draw.text((44, 84), subtitle, fill=(148, 163, 184), font=F_REG(20), anchor="lm")


def draw_footer(draw: ImageDraw.ImageDraw, width: int, height: int, text: str):
    draw.text((44, height - 22), text, fill=TEXT_LIGHT, font=F_REG(16), anchor="lm")


def draw_h_error_bar(draw: ImageDraw.ImageDraw, x_lo: int, x_hi: int, y: int, color: Tuple[int, int, int], cap: int = 5):
    if x_hi <= x_lo:
        return
    draw.line((x_lo, y, x_hi, y), fill=color, width=2)
    draw.line((x_lo, y - cap, x_lo, y + cap), fill=color, width=2)
    draw.line((x_hi, y - cap, x_hi, y + cap), fill=color, width=2)


def draw_v_error_bar(draw: ImageDraw.ImageDraw, x: int, y_lo: int, y_hi: int, color: Tuple[int, int, int], cap: int = 7):
    if y_hi <= y_lo:
        return
    draw.line((x, y_lo, x, y_hi), fill=color, width=3)
    draw.line((x - cap, y_lo, x + cap, y_lo), fill=color, width=3)
    draw.line((x - cap, y_hi, x + cap, y_hi), fill=color, width=3)


def format_drop_pct(drop: float) -> str:
    if 99.0 <= drop < 100.0:
        return f"-{drop:.2f}%"
    return f"-{drop:.1f}%"


SHORT_REGION_NAMES: Dict[str, str] = {
    "ol_visual_sensory": "OL: Photoreceptors (R1–R8)",
    "ol_lamina": "OL: Lamina (L1–L5)",
    "ol_medulla_intrinsic": "OL: Medulla Intrinsic (Mi/Dm)",
    "ol_medulla_lobula": "OL: Medulla→Lobula (Tm/T2–T3)",
    "ol_medulla_lobula_plate": "OL: Medulla→Lob. Plate (T4)",
    "ol_lobula_complex": "OL: Lobula Complex (T5/LPi)",
    "vp_lobula_columnar": "VP: Lobula Columnar (LC/LPLC)",
    "vp_medulla_anterior_optic": "VP: Anterior Optic (MeTu)",
    "vc_visual_centrifugal": "VC: Visual Centrifugal (cL/cLP)",
    "mb_kenyon_cells": "MB: Kenyon Cells (KC)",
    "mb_output_neurons": "MB: Output Neurons (MBON)",
    "mb_dopaminergic_modulatory": "MB: Dopaminergic (PAM/PPL1)",
    "cx_columnar_compass": "CX: Columnar/Compass (FS/vDelta)",
    "cx_ring_tangential": "CX: Ring/Tangential (EPG/PFN)",
    "cx_anterior_visual_tubu": "CX: Anterior Visual (TuBu)",
    "olf_sensory_receptors": "OLF: Receptors (ORN)",
    "olf_antennal_lobe": "OLF: Antennal Lobe (PN/LN)",
    "olf_lateral_horn": "OLF: Lateral Horn (LH)",
    "chemo_gustatory_sensory": "GUST: Receptors (GRN)",
    "sens_mechano_auditory": "MECH: Auditory/Wind (JO/BM)",
    "sens_ascending_body": "MECH: Ascending Sensory",
    "cb_ascending_interneurons": "MECH: Ascending Interneurons",
    "cb_superior_protocerebrum": "CB: Superior Protocerebrum",
    "cb_ventrolateral_protocerebrum": "CB: Ventrolateral Protocereb.",
    "cb_inferior_posterior_central": "CB: Inferior/Post. Central",
    "cb_gnathal_sez": "CB: Subesophageal Zone (SEZ)",
    "out_descending": "OUT: Descending Neurons (DN)",
    "out_motor": "OUT: Cranial Motor (MN)",
    "out_endocrine": "OUT: Neuroendocrine (IPC/NSC)",
}

LOBE_SHORT_EN: Dict[str, str] = {
    "optic_lobe": "Optic Lobe",
    "visual_pathways": "Visual Projection Pathways",
    "mushroom_body": "Mushroom Body (MB)",
    "central_complex": "Central Complex (CX)",
    "olfactory_chemosensory": "Olfactory & Chemosensory",
    "mechanosensory_multimodal": "Mechanosensory & Ascending",
    "central_protocerebrum": "Central Protocerebrum & SEZ",
    "motor_output_endocrine": "Motor & Endocrine Output",
}

LOBE_HUMAN_SHORT_EN: Dict[str, str] = {
    "optic_lobe": "Retina + Occipital Cortex (V1–V5)",
    "visual_pathways": "Pulvinar + Dorsal/Ventral Streams",
    "mushroom_body": "Hippocampus + Associative Striatum",
    "central_complex": "Basal Ganglia + Parietal Head-Direction",
    "olfactory_chemosensory": "Olfactory Bulb + Amygdala + Insula",
    "mechanosensory_multimodal": "Somatosensory + Auditory/Vestibular",
    "central_protocerebrum": "Prefrontal/Temporal + Brainstem",
    "motor_output_endocrine": "Corticospinal Tract + Hypothalamus",
}


# ---------------------------------------------------------------------------
# Figure 1: 3D Whole-Brain Anatomical Atlas + Macro-Lobe Breakdown
# ---------------------------------------------------------------------------
def generate_fig1(stats: dict, manifest: dict):
    W, H = 2800, 1820
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw_header(
        draw,
        W,
        "Figure 1. 3D Anatomical Atlas and Hierarchical Parcellation of the Drosophila Whole-Brain Connectome (FlyWire v783)",
        "Orthogonal projections of 17,999 sampled neurons (N = 139,248 neurons; 8 Macro-Lobes; 29 Sub-Regions; Reconstructed 3D Volume = 77.60 M µm³)",
    )

    with open(NEURONS_META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    raw = NEURONS_BIN_PATH.read_bytes()
    n_pts = meta["neuron_count"]
    pos = np.frombuffer(raw, dtype=np.float32, count=n_pts * 3, offset=meta["positions_byte_offset"]).reshape(n_pts, 3)
    reg_idx = np.frombuffer(raw, dtype=np.uint8, count=n_pts, offset=meta["region_idx_byte_offset"])

    reg_to_lobe = {r["id"]: r["macro_lobe_id"] for r in stats["regions"]}
    lobe_colors = {ml["id"]: hex_to_rgb(ml["color_hex"]) for ml in stats["macro_lobes"]}
    idx_to_color = [lobe_colors[reg_to_lobe[rid]] for rid in meta["region_ids"]]

    def render_projection(
        box: Tuple[int, int, int, int],
        u_vals: np.ndarray,
        v_vals: np.ndarray,
        depth_vals: np.ndarray,
        axis_h_neg: str,
        axis_h_pos: str,
        axis_v_neg: str,
        axis_v_pos: str,
        scale_um: float = 100.0,
    ):
        x0, y0, x1, y1 = box
        pad_l, pad_r, pad_t, pad_b = 34, 34, 72, 46
        px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
        pw, ph = px1 - px0, py1 - py0

        draw.rounded_rectangle(
            (px0 - 6, py0 - 6, px1 + 6, py1 + 6),
            radius=10,
            fill=(255, 255, 255),
            outline=(226, 232, 240),
            width=1,
        )

        u_min, u_max = float(u_vals.min()), float(u_vals.max())
        v_min, v_max = float(v_vals.min()), float(v_vals.max())
        u_span = max(1e-3, u_max - u_min)
        v_span = max(1e-3, v_max - v_min)
        scale = min((pw - 40) / u_span, (ph - 40) / v_span)

        cx = (px0 + px1) * 0.5
        cy = (py0 + py1) * 0.5
        u_mid = (u_min + u_max) * 0.5
        v_mid = (v_min + v_max) * 0.5

        sx = cx + (u_vals - u_mid) * scale
        sy = cy - (v_vals - v_mid) * scale

        order = np.argsort(depth_vals)
        d_min, d_max = float(depth_vals.min()), float(depth_vals.max())
        d_span = max(1e-3, d_max - d_min)

        for idx in order:
            px = int(sx[idx])
            py = int(sy[idx])
            if px < px0 or px >= px1 or py < py0 or py >= py1:
                continue
            d_norm = (float(depth_vals[idx]) - d_min) / d_span
            base_c = idx_to_color[int(reg_idx[idx])]
            c = blend_rgb((240, 245, 250), base_c, 0.55 + 0.45 * d_norm)
            r = 2 if d_norm > 0.35 else 1
            draw.ellipse((px - r, py - r, px + r, py + r), fill=c)

        # Scale bar (100 um)
        bar_px = int(round(scale_um * scale))
        bx1 = px1 - 24
        bx0 = bx1 - bar_px
        by = py1 - 22
        draw.line((bx0, by, bx1, by), fill=TEXT_DARK, width=4)
        draw.line((bx0, by - 6, bx0, by + 6), fill=TEXT_DARK, width=2)
        draw.line((bx1, by - 6, bx1, by + 6), fill=TEXT_DARK, width=2)
        draw.text(((bx0 + bx1) // 2, by - 16), f"{int(scale_um)} µm", fill=TEXT_DARK, font=F_TITLE(17), anchor="mb")

        # Orientation compass (unambiguous English anatomical axes: L/R, D/V, A/P)
        ox, oy = px0 + 48, py1 - 44
        arm = 24
        draw.line((ox - arm, oy, ox + arm, oy), fill=TEXT_MED, width=2)
        draw.line((ox, oy - arm, ox, oy + arm), fill=TEXT_MED, width=2)
        draw.text((ox - arm - 6, oy), axis_h_neg, fill=TEXT_DARK, font=F_TITLE(15), anchor="rm")
        draw.text((ox + arm + 6, oy), axis_h_pos, fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
        draw.text((ox, oy - arm - 4), axis_v_pos, fill=TEXT_DARK, font=F_TITLE(15), anchor="mb")
        draw.text((ox, oy + arm + 4), axis_v_neg, fill=TEXT_DARK, font=F_TITLE(15), anchor="mt")

    # Panel A: Coronal / Anterior-Posterior (X vs Y, depth = +Z Anterior front)
    pA = (36, 140, 1480, 960)
    draw_panel_box(draw, pA, "A", "Anterior–Posterior View (Coronal Plane X–Y, Dorsal Up)")
    render_projection(pA, pos[:, 0], pos[:, 1], pos[:, 2], "L", "R", "V", "D")

    # Panel B: Horizontal / Dorsal-Ventral (X vs Z, depth = +Y Dorsal front)
    pB = (36, 986, 980, 1768)
    draw_panel_box(draw, pB, "B", "Dorsal–Ventral View (Horizontal Plane X–Z)")
    render_projection(pB, pos[:, 0], pos[:, 2], pos[:, 1], "L", "R", "P", "A")

    # Panel C: Sagittal / Lateral (Z vs Y, depth = +X Right front)
    pC = (1004, 986, 1480, 1768)
    draw_panel_box(draw, pC, "C", "Lateral View (Sagittal Z–Y)")
    render_projection(pC, pos[:, 2], pos[:, 1], pos[:, 0], "P", "A", "V", "D")

    # Panel D: Macro-Lobe Neuron Counts, Volumes & Human Functional Analogies
    pD = (1508, 140, 2764, 1768)
    draw_panel_box(draw, pD, "D", "Neuron Counts, 3D Volumes & Human Functional Analogies (8 Macro-Lobes)")

    vol_by_lobe: Dict[str, float] = {}
    for r in manifest["regions"]:
        lid = r["macro_lobe_id"]
        vol_by_lobe[lid] = vol_by_lobe.get(lid, 0.0) + float(r.get("extra", {}).get("mesh_volume_um3", 0.0))

    lobes = sorted(stats["macro_lobes"], key=lambda m: m["neuron_count"], reverse=True)
    max_n = max(m["neuron_count"] for m in lobes)
    max_vol = max(vol_by_lobe[m["id"]] for m in lobes)

    bx0, by0 = pD[0] + 32, pD[1] + 82
    bx1 = pD[2] - 32
    draw.text(
        (bx0, by0),
        "Neuron Count (top bar, % of whole brain)   vs.   Reconstructed 3D Mesh Volume (bottom bar, M µm³)",
        fill=TEXT_MED,
        font=F_REG(18),
        anchor="lt",
    )

    row_y = by0 + 44
    row_h = 114
    bar_left = bx0 + 360
    bar_w = (bx1 - bar_left) - 185

    for ml in lobes:
        lid = ml["id"]
        col = hex_to_rgb(ml["color_hex"])
        col_light = blend_rgb((255, 255, 255), col, 0.42)
        n = ml["neuron_count"]
        frac = ml["brain_fraction"] * 100.0
        vol_m = vol_by_lobe[lid] / 1e6

        draw.rounded_rectangle((bx0, row_y + 6, bx0 + 18, row_y + 72), radius=5, fill=col)
        draw.text((bx0 + 28, row_y + 18), LOBE_SHORT_EN[lid], fill=TEXT_DARK, font=F_TITLE(19), anchor="lm")
        draw.text((bx0 + 28, row_y + 48), f"≈ {LOBE_HUMAN_SHORT_EN[lid]}", fill=TEXT_MED, font=F_ITALIC(15), anchor="lm")

        nw = max(8, int(round((n / max_n) * bar_w)))
        draw.rounded_rectangle((bar_left, row_y + 8, bar_left + bar_w, row_y + 36), radius=5, fill=(241, 245, 249))
        draw.rounded_rectangle((bar_left, row_y + 8, bar_left + nw, row_y + 36), radius=5, fill=col)
        draw.text((bar_left + nw + 10, row_y + 22), f"{n:,} ({frac:.2f}%)", fill=TEXT_DARK, font=F_TITLE(17), anchor="lm")

        vw = max(8, int(round((vol_by_lobe[lid] / max_vol) * bar_w)))
        draw.rounded_rectangle((bar_left, row_y + 44, bar_left + bar_w, row_y + 68), radius=5, fill=(241, 245, 249))
        draw.rounded_rectangle((bar_left, row_y + 44, bar_left + vw, row_y + 68), radius=5, fill=col_light, outline=col, width=1)
        draw.text((bar_left + vw + 10, row_y + 56), f"{vol_m:.2f} M µm³", fill=TEXT_MED, font=F_MONO(16), anchor="lm")

        draw.line((bx0, row_y + 92, bx1, row_y + 92), fill=(226, 232, 240), width=1)
        row_y += row_h

    ky0 = row_y + 12
    ky1 = pD[3] - 24
    draw.rounded_rectangle((bx0, ky0, bx1, ky1), radius=12, fill=(15, 23, 42))
    kpis = [
        ("139,248", "Neurons (100% Assigned)"),
        ("15.09 M", "Directed Edges"),
        ("54.49 M", "Chemical Synapses"),
        ("77.60 M µm³", "3D Volume (58 Sub-Meshes)"),
    ]
    kw = (bx1 - bx0) // 4
    for i, (val, lbl) in enumerate(kpis):
        kx = bx0 + i * kw + kw // 2
        kmid = (ky0 + ky1) // 2
        draw.text((kx, kmid - 16), val, fill=(56, 189, 248), font=F_TITLE(28), anchor="mm")
        draw.text((kx, kmid + 20), lbl, fill=(203, 213, 225), font=F_REG(15), anchor="mm")
        if i > 0:
            draw.line((bx0 + i * kw, ky0 + 18, bx0 + i * kw, ky1 - 18), fill=(51, 65, 85), width=1)

    draw_footer(
        draw,
        W,
        H,
        "Empirical source: FlyWire FAFB v783 (flywire_v783_connectome_stats.json, manifest.json, neurons_sample.bin). Dorsal-Up coordinates (µm): L = Left, R = Right, D = Dorsal, V = Ventral, A = Anterior, P = Posterior.",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig1_whole_brain_anatomical_atlas.png"
    img.save(out, dpi=(300, 300))
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Figure 2: 29x29 Synaptic Connectivity Matrix + NT Architecture + PageRank Hubs
# ---------------------------------------------------------------------------
def generate_fig2(stats: dict):
    W, H = 2800, 1880
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw_header(
        draw,
        W,
        "Figure 2. Whole-Brain Synaptic Connectivity Matrix (29 × 29), Neurotransmitter Architecture & Topological Hubs",
        "Mapped connectome: 54,490,417 chemical synapses (33.38% intra-regional; 66.62% inter-regional; global E/I ratio = 1.48 by synapses / 1.96 by neurons)",
    )

    cm = stats["connectivity_matrix"]
    rids: List[str] = cm["region_ids"]
    syn = np.array(cm["synapses"], dtype=np.float64)
    n_reg = len(rids)
    reg_map = {r["id"]: r for r in stats["regions"]}
    lobe_colors = {ml["id"]: hex_to_rgb(ml["color_hex"]) for ml in stats["macro_lobes"]}

    # Panel A: 29x29 Matrix Heatmap
    pA = (36, 140, 1660, 1824)
    draw_panel_box(draw, pA, "A", "Region-to-Region Synaptic Connectivity Matrix — log₁₀(synapses + 1)")

    cell = 38
    grid_w = cell * n_reg
    mx0 = pA[0] + 415
    my0 = pA[1] + 290
    mx1 = mx0 + grid_w
    my1 = my0 + grid_w

    log_syn = np.log10(syn + 1.0)
    vmax = float(log_syn.max())

    for i, rid in enumerate(rids):
        col = lobe_colors[reg_map[rid]["macro_lobe_id"]]
        draw.rectangle((mx0 - 16, my0 + i * cell + 1, mx0 - 4, my0 + (i + 1) * cell - 1), fill=col)
        draw.rectangle((mx0 + i * cell + 1, my0 - 16, mx0 + (i + 1) * cell - 1, my0 - 4), fill=col)
        lbl = SHORT_REGION_NAMES[rid]
        draw.text((mx0 - 24, my0 + i * cell + cell // 2), lbl, fill=TEXT_DARK, font=F_REG(15), anchor="rm")

    for j, rid in enumerate(rids):
        lbl = SHORT_REGION_NAMES[rid].split(": ")[-1]
        if len(lbl) > 22:
            lbl = lbl[:21] + "…"
        txt_img = Image.new("RGBA", (280, 32), (0, 0, 0, 0))
        td = ImageDraw.Draw(txt_img)
        td.text((4, 16), lbl, fill=TEXT_DARK + (255,), font=F_REG(15), anchor="lm")
        rot = txt_img.rotate(55, expand=True, resample=Image.BICUBIC)
        px = mx0 + j * cell + cell // 2 - 14
        py = my0 - 22 - rot.height
        img.paste(rot, (px, py), rot)

    for i in range(n_reg):
        for j in range(n_reg):
            val = log_syn[i, j]
            c = cmap_plasma_light(val / vmax) if syn[i, j] > 0 else (248, 250, 252)
            x0c = mx0 + j * cell
            y0c = my0 + i * cell
            draw.rectangle((x0c, y0c, x0c + cell - 1, y0c + cell - 1), fill=c, outline=(241, 245, 249), width=1)
            if i == j:
                draw.rectangle((x0c, y0c, x0c + cell - 1, y0c + cell - 1), outline=(15, 23, 42), width=1)

    for i in range(1, n_reg):
        if reg_map[rids[i]]["macro_lobe_id"] != reg_map[rids[i - 1]]["macro_lobe_id"]:
            draw.line((mx0, my0 + i * cell, mx1, my0 + i * cell), fill=(15, 23, 42), width=2)
            draw.line((mx0 + i * cell, my0, mx0 + i * cell, my1), fill=(15, 23, 42), width=2)

    draw.rectangle((mx0, my0, mx1, my1), outline=TEXT_DARK, width=2)

    draw.text((mx0 - 210, my0 - 38), "Source (Presynaptic) ↓", fill=TEXT_MED, font=F_TITLE(17), anchor="mm")
    draw.text(((mx0 + mx1) // 2, my1 + 30), "Target (Postsynaptic) →", fill=TEXT_MED, font=F_TITLE(18), anchor="mm")

    cb_x0, cb_y0, cb_x1, cb_y1 = mx0 + 60, my1 + 66, mx1 - 60, my1 + 92
    for px in range(cb_x0, cb_x1):
        t = (px - cb_x0) / max(1, cb_x1 - cb_x0)
        draw.line((px, cb_y0, px, cb_y1), fill=cmap_plasma_light(t))
    draw.rectangle((cb_x0, cb_y0, cb_x1, cb_y1), outline=TEXT_DARK, width=1)
    for tick_v, tick_lbl in [(0, "0"), (1, "10¹"), (2, "10²"), (3, "10³"), (4, "10⁴"), (5, "10⁵"), (6, "10⁶"), (vmax, f"{syn.max()/1e6:.1f}M")]:
        tx = cb_x0 + int((tick_v / vmax) * (cb_x1 - cb_x0))
        draw.line((tx, cb_y1, tx, cb_y1 + 6), fill=TEXT_DARK, width=2)
        draw.text((tx, cb_y1 + 12), tick_lbl, fill=TEXT_DARK, font=F_MONO(15), anchor="mt")

    # Panel B: Neurotransmitter Architecture across 8 Macro-Lobes
    pB = (1688, 140, 2764, 960)
    draw_panel_box(draw, pB, "B", "Neurotransmitter Architecture by Macro-Lobe")

    nt_order = [
        ("acetylcholine", "ACh (+)", (56, 189, 248)),
        ("glutamate", "Glu (-)", (249, 115, 22)),
        ("gaba", "GABA (-)", (239, 68, 68)),
        ("dopamine", "DA (mod)", (234, 179, 8)),
        ("serotonin", "5-HT (mod)", (168, 85, 247)),
        ("octopamine", "OA (mod)", (16, 185, 129)),
        ("unknown", "Unk.", (148, 163, 184)),
    ]

    lx = pB[0] + 34
    ly = pB[1] + 74
    for _, lbl, col in nt_order:
        draw.rounded_rectangle((lx, ly, lx + 20, ly + 20), radius=4, fill=col)
        draw.text((lx + 26, ly + 10), lbl, fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")
        lx += 145

    nt_by_lobe: Dict[str, Dict[str, int]] = {}
    for r in stats["regions"]:
        lid = r["macro_lobe_id"]
        for nt, c in r["nt_counts"].items():
            nt_by_lobe.setdefault(lid, {})[nt] = nt_by_lobe.get(lid, {}).get(nt, 0) + c

    rows_nt = [("GLOBAL (N = 139,248)", stats["global_stats"]["neurotransmitter_counts"])] + [
        (LOBE_SHORT_EN[ml["id"]] + (" *" if ml["id"] == "mushroom_body" else ""), nt_by_lobe[ml["id"]])
        for ml in stats["macro_lobes"]
    ]

    bx0 = pB[0] + 305
    bx1 = pB[2] - 36
    bw = bx1 - bx0
    ry = pB[1] + 120
    rh = 68

    for idx_r, (name, counts) in enumerate(rows_nt):
        tot = max(1, sum(counts.values()))
        is_glob = idx_r == 0
        draw.text((bx0 - 14, ry + 20), name, fill=TEXT_DARK if is_glob else TEXT_MED, font=F_TITLE(16 if is_glob else 15), anchor="rm")
        cx = bx0
        for nt_key, _, col in nt_order:
            frac = counts.get(nt_key, 0) / tot
            seg_w = int(round(frac * bw))
            if seg_w > 0:
                draw.rectangle((cx, ry + 4, min(bx1, cx + seg_w), ry + 36), fill=col)
                if frac >= 0.085:
                    pct_txt = f"{frac*100:.1f}%"
                    tc = (255, 255, 255) if nt_key in ("gaba", "glutamate", "serotonin") else TEXT_DARK
                    draw.text((cx + seg_w // 2, ry + 20), pct_txt, fill=tc, font=F_TITLE(14), anchor="mm")
                cx += seg_w
        draw.rectangle((bx0, ry + 4, bx1, ry + 36), outline=TEXT_DARK if is_glob else BORDER, width=2 if is_glob else 1)
        if is_glob:
            draw.line((pB[0] + 28, ry + 50, bx1, ry + 50), fill=BORDER, width=2)
            ry += 12
        ry += rh

    draw.text(
        (pB[0] + 32, pB[3] - 46),
        "Note: In Drosophila central brain, ACh is excitatory (+); GABA & Glutamate (GluClα) are inhibitory (-).",
        fill=TEXT_MED,
        font=F_ITALIC(15),
        anchor="lm",
    )
    draw.text(
        (pB[0] + 32, pB[3] - 22),
        "*Kenyon Cells (MB) are biologically cholinergic (ACh) despite raw EM CNN DA labeling; LIF assigns (+1).",
        fill=(180, 83, 9),
        font=F_TITLE(14),
        anchor="lm",
    )

    # Panel C: Top 10 PageRank Regions vs Neuron Fraction
    pC = (1688, 984, 2764, 1824)
    draw_panel_box(draw, pC, "C", "Top 10 Hubs: PageRank Mass vs. Neuron Fraction")

    top_pr = sorted(stats["regions"], key=lambda r: r["pagerank_neuron_sum"], reverse=True)[:10]
    max_val = max(max(r["pagerank_neuron_sum"], r["brain_fraction"]) for r in top_pr) * 100.0

    draw.rounded_rectangle((pC[0] + 34, pC[1] + 72, pC[0] + 56, pC[1] + 92), radius=4, fill=(79, 70, 229))
    draw.text((pC[0] + 64, pC[1] + 82), "PageRank Mass (%)", fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")
    draw.rounded_rectangle((pC[0] + 275, pC[1] + 72, pC[0] + 297, pC[1] + 92), radius=4, fill=(148, 163, 184))
    draw.text((pC[0] + 305, pC[1] + 82), "Neuron Fraction (%)", fill=TEXT_MED, font=F_REG(16), anchor="lm")
    draw.text((pC[2] - 32, pC[1] + 82), "PR / N Enrichment", fill=(220, 38, 38), font=F_TITLE(16), anchor="rm")

    cx0 = pC[0] + 340
    cx1 = pC[2] - 210
    cw = cx1 - cx0
    ry = pC[1] + 116
    rh = 67

    for r in top_pr:
        rid = r["id"]
        pr_pct = r["pagerank_neuron_sum"] * 100.0
        n_pct = r["brain_fraction"] * 100.0
        enrich = pr_pct / max(1e-6, n_pct)
        is_bottleneck = rid == "out_descending"

        lbl = SHORT_REGION_NAMES[rid]
        draw.text((cx0 - 14, ry + 22), lbl, fill=(220, 38, 38) if is_bottleneck else TEXT_DARK, font=F_TITLE(15) if is_bottleneck else F_REG(15), anchor="rm")

        pw_pr = max(4, int(round((pr_pct / max_val) * cw)))
        bar_c = (220, 38, 38) if is_bottleneck else (79, 70, 229)
        draw.rounded_rectangle((cx0, ry + 4, cx0 + pw_pr, ry + 24), radius=4, fill=bar_c)
        draw.text((cx0 + pw_pr + 8, ry + 14), f"{pr_pct:.2f}%", fill=bar_c, font=F_TITLE(15), anchor="lm")

        pw_n = max(4, int(round((n_pct / max_val) * cw)))
        draw.rounded_rectangle((cx0, ry + 28, cx0 + pw_n, ry + 44), radius=4, fill=(148, 163, 184))
        draw.text((cx0 + pw_n + 8, ry + 36), f"{n_pct:.2f}%", fill=TEXT_MED, font=F_MONO(14), anchor="lm")

        badge_bg = (254, 226, 226) if enrich >= 2.5 else (241, 245, 249)
        badge_fg = (185, 28, 28) if enrich >= 2.5 else TEXT_MED
        draw.rounded_rectangle((pC[2] - 116, ry + 8, pC[2] - 32, ry + 40), radius=8, fill=badge_bg)
        draw.text((pC[2] - 74, ry + 24), f"{enrich:.1f}×", fill=badge_fg, font=F_TITLE(16), anchor="mm")

        draw.line((pC[0] + 28, ry + 55, pC[2] - 28, ry + 55), fill=(241, 245, 249), width=1)
        ry += rh

    draw_footer(
        draw,
        W,
        H,
        "Empirical source: FlyWire FAFB v783 (flywire_v783_connectome_stats.json). Convergent executive bottleneck highlighted: out_descending (0.94% of neurons capture 6.76% of PageRank mass = 7.2×).",
    )

    out = OUT_DIR / "fig2_connectome_matrix_and_nt.png"
    img.save(out, dpi=(300, 300))
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Figure 3: Whole-Brain Virtual Neurophysiology Heatmaps + Latencies + Markers (n = 10)
# ---------------------------------------------------------------------------
def generate_fig3(stats: dict, exp_data: dict):
    W, H = 2800, 1880
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    n_trials = int(exp_data["model_parameters"]["n_trials"])
    draw_header(
        draw,
        W,
        "Figure 3. Whole-Brain Virtual Neurophysiology (138,639 LIF Neurons) Across 7 Ethological Scenarios",
        f"Regional firing rates (Hz), temporal propagation cascades (ms), and canonical marker responses (mean ± 95% CI, n = {n_trials} trials/scenario, dt = 0.2 ms)",
    )

    rids: List[str] = stats["connectivity_matrix"]["region_ids"]
    reg_map = {r["id"]: r for r in stats["regions"]}
    lobe_colors = {ml["id"]: hex_to_rgb(ml["color_hex"]) for ml in stats["macro_lobes"]}

    exps_by_id = {e["id"]: e for e in exp_data["experiments"]}
    scenario_order = [
        ("baseline_spontaneous", "Baseline\n(Resting)"),
        ("sugar_feeding_per", "Sugar\n(PER)"),
        ("bitter_avoidance", "Bitter\n(Avoidance)"),
        ("visual_looming_escape", "Visual\nLooming"),
        ("olfactory_food_attraction", "Olfactory\n(Food)"),
        ("antennal_grooming", "Antennal\nGrooming"),
        ("auditory_wind_navigation", "Auditory\n& Wind"),
    ]

    # Panel A: 29 x 7 Firing Rate Heatmap
    pA = (36, 140, 1620, 1824)
    draw_panel_box(draw, pA, "A", f"Regional Mean Firing Rate (Hz, n = {n_trials}) — Scale log₁₀(Hz + 1)")

    cell_w = 152
    cell_h = 46
    hx0 = pA[0] + 430
    hy0 = pA[1] + 150
    hx1 = hx0 + cell_w * len(scenario_order)
    hy1 = hy0 + cell_h * len(rids)

    rates = np.zeros((len(rids), len(scenario_order)), dtype=np.float64)
    for c_idx, (sid, _) in enumerate(scenario_order):
        e = exps_by_id[sid]
        for r_idx, rid in enumerate(rids):
            rates[r_idx, c_idx] = float(e["regions"][rid]["mean_firing_rate_hz"])

    log_rates = np.log10(rates + 1.0)
    vmax = float(log_rates.max())

    for c_idx, (sid, slbl) in enumerate(scenario_order):
        cx = hx0 + c_idx * cell_w + cell_w // 2
        lines = slbl.split("\n")
        draw.text((cx, hy0 - 44), lines[0], fill=TEXT_DARK, font=F_TITLE(17), anchor="mm")
        draw.text((cx, hy0 - 20), lines[1], fill=TEXT_MED, font=F_REG(15), anchor="mm")

    for r_idx, rid in enumerate(rids):
        y0r = hy0 + r_idx * cell_h
        col_l = lobe_colors[reg_map[rid]["macro_lobe_id"]]
        draw.rectangle((hx0 - 16, y0r + 2, hx0 - 4, y0r + cell_h - 2), fill=col_l)
        draw.text((hx0 - 24, y0r + cell_h // 2), SHORT_REGION_NAMES[rid], fill=TEXT_DARK, font=F_REG(15), anchor="rm")

        for c_idx, (sid, _) in enumerate(scenario_order):
            x0c = hx0 + c_idx * cell_w
            val = rates[r_idx, c_idx]
            lv = log_rates[r_idx, c_idx]
            fill_c = cmap_heat(lv / vmax) if val > 0.005 else (248, 250, 252)
            draw.rectangle((x0c, y0r, x0c + cell_w - 1, y0r + cell_h - 1), fill=fill_c, outline=(226, 232, 240), width=1)

            is_stim = rid in exps_by_id[sid].get("stimulated_regions", []) and sid != "baseline_spontaneous"
            if is_stim:
                draw.rectangle((x0c + 2, y0r + 2, x0c + cell_w - 3, y0r + cell_h - 3), outline=(15, 23, 42), width=2)

            if val >= 0.1:
                txt = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
                if is_stim:
                    txt += " *"
                tc = (255, 255, 255) if (lv / vmax) > 0.58 else TEXT_DARK
                draw.text((x0c + cell_w // 2, y0r + cell_h // 2), txt, fill=tc, font=F_TITLE(15) if val >= 5 else F_MONO(14), anchor="mm")
            elif val > 0.005:
                draw.text((x0c + cell_w // 2, y0r + cell_h // 2), "<0.1", fill=TEXT_LIGHT, font=F_MONO(13), anchor="mm")

    for i in range(1, len(rids)):
        if reg_map[rids[i]]["macro_lobe_id"] != reg_map[rids[i - 1]]["macro_lobe_id"]:
            draw.line((hx0, hy0 + i * cell_h, hx1, hy0 + i * cell_h), fill=(15, 23, 42), width=2)
    draw.rectangle((hx0, hy0, hx1, hy1), outline=TEXT_DARK, width=2)

    cb_x0, cb_y0, cb_x1, cb_y1 = hx0, hy1 + 38, hx0 + 520, hy1 + 64
    for px in range(cb_x0, cb_x1):
        t = (px - cb_x0) / max(1, cb_x1 - cb_x0)
        draw.line((px, cb_y0, px, cb_y1), fill=cmap_heat(t))
    draw.rectangle((cb_x0, cb_y0, cb_x1, cb_y1), outline=TEXT_DARK, width=1)
    for v_hz in [0, 1, 5, 20, 75, 154]:
        tx = cb_x0 + int((math.log10(v_hz + 1.0) / vmax) * (cb_x1 - cb_x0))
        draw.line((tx, cb_y1, tx, cb_y1 + 6), fill=TEXT_DARK, width=2)
        draw.text((tx, cb_y1 + 12), f"{v_hz} Hz", fill=TEXT_DARK, font=F_MONO(14), anchor="mt")
    draw.text((cb_x1 + 32, cb_y0 + 13), "* = Stimulated region (black border)", fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")

    # Panel B: Onset Latency Propagation Cascades (clean spacing, zero overlap)
    pB = (1648, 140, 2764, 1050)
    draw_panel_box(draw, pB, "B", "Temporal Propagation Cascades (Onset Latency, ms)")

    cascades = [
        (
            "Visual Looming Escape",
            "visual_looming_escape",
            (14, 165, 233),
            [
                ("ol_visual_sensory", "Photoreceptors (R1–R8)"),
                ("ol_lobula_complex", "Lobula Complex (T5/LPi)"),
                ("vp_lobula_columnar", "Lobula Columnar (LPLC2)"),
                ("out_descending", "Descending (DNp01 GF)"),
                ("vc_visual_centrifugal", "Visual Centrifugal Feedback"),
            ],
        ),
        (
            "Olfactory Food Attraction",
            "olfactory_food_attraction",
            (16, 185, 129),
            [
                ("olf_sensory_receptors", "Olfactory Receptors (ORN)"),
                ("olf_antennal_lobe", "Antennal Lobe (PN/LN)"),
                ("olf_lateral_horn", "Lateral Horn (Innate LH)"),
                ("mb_kenyon_cells", "Kenyon Cells (MB KC)"),
                ("mb_dopaminergic_modulatory", "Dopaminergic (PAM/PPL1)"),
                ("mb_output_neurons", "MB Output (MBON)"),
            ],
        ),
        (
            "Sugar Feeding Reflex (PER)",
            "sugar_feeding_per",
            (245, 158, 11),
            [
                ("chemo_gustatory_sensory", "Sugar GRNs (LB3)"),
                ("cb_gnathal_sez", "Gustatory Hub (SEZ)"),
                ("out_descending", "Descending (SEZ→VNC)"),
                ("out_motor", "Proboscis Motor (MN9)"),
            ],
        ),
        (
            "Antennal Grooming",
            "antennal_grooming",
            (236, 72, 153),
            [
                ("sens_mechano_auditory", "Johnston's Organ (JON)"),
                ("out_descending", "Descending (aDN1/aDN2)"),
                ("cb_gnathal_sez", "SEZ Interneurons (aBN1)"),
                ("out_motor", "Antennal Motor Neurons"),
            ],
        ),
    ]

    tx0 = pB[0] + 300
    tx1 = pB[2] - 210  # leave generous right margin so labels never clip
    tw = tx1 - tx0
    max_ms = 20.0

    gy_top = pB[1] + 72
    gy_bot = pB[3] - 42
    for ms in [0, 4, 8, 12, 16, 20]:
        gx = tx0 + int((ms / max_ms) * tw)
        draw.line((gx, gy_top, gx, gy_bot), fill=GRID, width=1)
        draw.text((gx, gy_bot + 16), f"{ms} ms", fill=TEXT_MED, font=F_MONO(14), anchor="mm")

    cy = gy_top + 4
    for title_c, sid, col_c, steps in cascades:
        e = exps_by_id[sid]
        draw.rounded_rectangle((pB[0] + 24, cy, pB[2] - 24, cy + 28), radius=6, fill=blend_rgb((255, 255, 255), col_c, 0.16))
        draw.text((pB[0] + 36, cy + 14), title_c, fill=col_c, font=F_TITLE(16), anchor="lm")
        cy += 34
        prev_pt = None
        for rid, nice_lbl in steps:
            lat = e["regions"][rid]["onset_latency_ms"]
            lat_v = 0.0 if lat is None else float(lat)
            rate_v = float(e["regions"][rid]["mean_firing_rate_hz"])
            px = tx0 + int((min(lat_v, max_ms) / max_ms) * tw)
            py = cy + 10

            draw.text((tx0 - 14, py), nice_lbl, fill=TEXT_DARK, font=F_REG(15), anchor="rm")
            if prev_pt is not None:
                draw.line((prev_pt[0], prev_pt[1], px, py), fill=blend_rgb((255, 255, 255), col_c, 0.55), width=3)
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=col_c, outline=(255, 255, 255), width=2)
            draw.text((px + 13, py), f"{lat_v:.0f} ms ({rate_v:.1f} Hz)", fill=TEXT_DARK, font=F_TITLE(14), anchor="lm")
            prev_pt = (px, py)
            cy += 28
        cy += 10

    # Panel C: Canonical Marker Neurons Firing Rates (n = 10 mean ± 95% CI)
    pC = (1648, 1076, 2764, 1824)
    draw_panel_box(draw, pC, "C", f"Canonical Marker Neurons (Mean ± 95% CI, n = {n_trials})")

    def get_m(sid: str, key: str) -> Tuple[float, float]:
        d = exps_by_id[sid]["canonical_markers_ci95"][key]
        return float(d["mean"]), float(d["ci95_half"])

    b_co = exps_by_id["bitter_avoidance"]["co_stimulation"]["canonical_markers_ci95"]["MN9_hz"]
    lplc2_n = int(round(exps_by_id["visual_looming_escape"]["canonical_markers_ci95"]["LPLC2_active_count"]["mean"]))

    markers_plot = [
        ("MN9 (Proboscis)", "Sugar (PER)", *get_m("sugar_feeding_per", "MN9_hz"), (245, 158, 11)),
        ("MN9 (Proboscis)", "Sugar + Bitter", float(b_co["mean"]), float(b_co["ci95_half"]), (217, 119, 6)),
        ("aBN1 (Grooming)", "Auditory & Wind", *get_m("auditory_wind_navigation", "aBN1_hz"), (236, 72, 153)),
        ("aBN1 (Grooming)", "Antennal Grooming", *get_m("antennal_grooming", "aBN1_hz"), (219, 39, 119)),
        ("DNp01 (Giant Fiber)", "Auditory & Wind (max)", *get_m("auditory_wind_navigation", "DNp01_giant_fiber_max_hz"), (99, 102, 241)),
        ("DNp01 (Giant Fiber)", "Visual Looming (max)", *get_m("visual_looming_escape", "DNp01_giant_fiber_max_hz"), (14, 165, 233)),
        ("aDN2 (Ant. Desc.)", "Auditory & Wind", *get_m("auditory_wind_navigation", "aDN2_hz"), (168, 85, 247)),
        ("aDN1 / aDN2", "Antennal Grooming", *get_m("antennal_grooming", "aDN1_hz"), (192, 132, 252)),
        (f"LPLC2 ({lplc2_n} active)", "Visual Looming (mean)", *get_m("visual_looming_escape", "LPLC2_mean_hz"), (6, 182, 212)),
    ]

    max_m = max(v + ci for _, _, v, ci, _ in markers_plot) * 1.04
    mx0_c = pC[0] + 340
    mx1_c = pC[2] - 190
    mw_c = mx1_c - mx0_c
    ry = pC[1] + 78
    rh = 70

    for m_name, m_ctx, m_val, m_ci, m_col in markers_plot:
        draw.text((mx0_c - 14, ry + 14), m_name, fill=TEXT_DARK, font=F_TITLE(16), anchor="rm")
        draw.text((mx0_c - 14, ry + 36), m_ctx, fill=TEXT_MED, font=F_ITALIC(14), anchor="rm")
        bw_m = max(6, int(round((m_val / max_m) * mw_c)))
        draw.rounded_rectangle((mx0_c, ry + 10, mx1_c, ry + 42), radius=6, fill=(241, 245, 249))
        draw.rounded_rectangle((mx0_c, ry + 10, mx0_c + bw_m, ry + 42), radius=6, fill=m_col)

        # 95% CI horizontal whisker
        x_lo = mx0_c + max(0, int(round(((m_val - m_ci) / max_m) * mw_c)))
        x_hi = mx0_c + min(mw_c, int(round(((m_val + m_ci) / max_m) * mw_c)))
        draw_h_error_bar(draw, x_lo, x_hi, ry + 26, TEXT_DARK, cap=5)

        txt_x = max(mx0_c + bw_m, x_hi) + 10
        draw.text((txt_x, ry + 26), f"{m_val:.1f} ± {m_ci:.1f} Hz", fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
        ry += rh

    draw_footer(
        draw,
        W,
        H,
        f"Empirical source: flywire_v783_experiments.json (138,639 LIF neurons, 15,091,983 edges, 500 ms/trial, n = {n_trials} random seeds [101–110], Student-t two-tailed 95% CI).",
    )

    out = OUT_DIR / "fig3_virtual_neurophysiology_heatmaps.png"
    img.save(out, dpi=(300, 300))
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Figure 4: Causal Virtual Lesions (A, B, C) + Sugar vs Sugar+Bitter (n = 10)
# ---------------------------------------------------------------------------
def generate_fig4(exp_data: dict):
    W, H = 2800, 1680
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    n_trials = int(exp_data["model_parameters"]["n_trials"])
    draw_header(
        draw,
        W,
        "Figure 4. Causal Validation via In Silico Synaptic Ablations (Lesions A–C) and Competitive Gustatory Suppression",
        f"Virtual optogenetic silencing (outgoing weights W_out = 0 mV) proving causal necessity of anatomical bottlenecks + bitter suppression of MN9 (mean ± 95% CI, n = {n_trials})",
    )

    exps_by_id = {e["id"]: e for e in exp_data["experiments"]}
    lesions = {l["id"]: l for l in exps_by_id["virtual_lesions_ablation"]["lesions"]}
    co_sup = exps_by_id["bitter_avoidance"]["co_stimulation"]["MN9_suppression"]

    def draw_lesion_panel(
        rect: Tuple[int, int, int, int],
        badge: str,
        title: str,
        subtitle: str,
        items: List[Tuple[str, float, float, float, float, float]],  # (label, pre, pre_ci, post, post_ci, drop_pct)
        accent_rgb: Tuple[int, int, int],
    ):
        draw_panel_box(draw, rect, badge, title)
        x0, y0, x1, y1 = rect
        draw.text((x0 + 30, y0 + 72), subtitle, fill=TEXT_MED, font=F_ITALIC(16), anchor="lm")

        draw.rounded_rectangle((x1 - 360, y0 + 62, x1 - 338, y0 + 82), radius=4, fill=accent_rgb)
        draw.text((x1 - 330, y0 + 72), "Pre-Lesion (Intact)", fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
        draw.rounded_rectangle((x1 - 165, y0 + 62, x1 - 143, y0 + 82), radius=4, fill=(148, 163, 184))
        draw.text((x1 - 135, y0 + 72), "Post-Lesion", fill=TEXT_MED, font=F_REG(15), anchor="lm")

        bx0 = x0 + 340
        bx1 = x1 - 285
        bw = bx1 - bx0
        max_hz = max(max(pre + pre_ci, post + post_ci) for _, pre, pre_ci, post, post_ci, _ in items)
        max_hz = max(max_hz, 0.01) * 1.05

        n = len(items)
        avail_h = (y1 - 32) - (y0 + 112)
        row_h = min(116, avail_h // max(1, n))
        ry = y0 + 118

        for lbl, pre, pre_ci, post, post_ci, drop in items:
            is_canon = "DNp01" in lbl or "MN9" in lbl
            draw.text((bx0 - 14, ry + 26), lbl, fill=(185, 28, 28) if is_canon else TEXT_DARK, font=F_TITLE(16) if is_canon else F_REG(16), anchor="rm")

            # Pre bar + CI
            w_pre = max(6, int(round((pre / max_hz) * bw)))
            draw.rounded_rectangle((bx0, ry + 4, bx1, ry + 28), radius=5, fill=(241, 245, 249))
            draw.rounded_rectangle((bx0, ry + 4, bx0 + w_pre, ry + 28), radius=5, fill=accent_rgb)
            x_lo = bx0 + max(0, int(round(((pre - pre_ci) / max_hz) * bw)))
            x_hi = bx0 + min(bw, int(round(((pre + pre_ci) / max_hz) * bw)))
            draw_h_error_bar(draw, x_lo, x_hi, ry + 16, TEXT_DARK, cap=4)
            pre_s = f"{pre:.1f} ± {pre_ci:.1f} Hz" if pre >= 1 else f"{pre:.3f} Hz"
            draw.text((max(bx0 + w_pre, x_hi) + 8, ry + 16), pre_s, fill=TEXT_DARK, font=F_TITLE(14), anchor="lm")

            # Post bar + CI
            w_post = int(round((post / max_hz) * bw))
            draw.rounded_rectangle((bx0, ry + 34, bx1, ry + 54), radius=5, fill=(241, 245, 249))
            if w_post > 0:
                draw.rounded_rectangle((bx0, ry + 34, bx0 + max(4, w_post), ry + 54), radius=5, fill=(148, 163, 184))
            post_s = f"{post:.2f} Hz" if post >= 0.01 else ("0.00 Hz" if post == 0 else f"{post:.3f} Hz")
            draw.text((bx0 + max(4, w_post) + 8, ry + 44), post_s, fill=TEXT_MED, font=F_MONO(14), anchor="lm")

            # Drop pill
            pill_bg = (254, 226, 226) if drop >= 90 else (254, 243, 199)
            pill_fg = (185, 28, 28) if drop >= 90 else (180, 83, 9)
            draw.rounded_rectangle((x1 - 142, ry + 12, x1 - 24, ry + 48), radius=9, fill=pill_bg)
            draw.text((x1 - 83, ry + 30), format_drop_pct(drop), fill=pill_fg, font=F_TITLE(17), anchor="mm")

            ry += row_h

    def pack_item(lbl: str, d: dict) -> Tuple[str, float, float, float, float, float]:
        return (
            lbl,
            float(d["pre_lesion_hz"]),
            float(d.get("pre_lesion_ci95_half_hz", 0.0)),
            float(d["post_lesion_hz"]),
            float(d.get("post_lesion_ci95_half_hz", 0.0)),
            float(d["reduction_pct"]),
        )

    # Panel A: Lesion A (vp_lobula_columnar)
    la = lesions["lesion_a_optic_central_bridge"]
    de_a = la["downstream_effects"]
    cn_a = la["canonical_neuron_effects"]["DNp01_giant_fiber_max_hz"]
    items_a = [
        pack_item("DNp01 Giant Fiber (max)", cn_a),
        pack_item("Descending (out_descending)", de_a["out_descending"]),
        pack_item("Inferior/Post. Central", de_a["cb_inferior_posterior_central"]),
        pack_item("Ventrolateral Protoc. (VLP)", de_a["cb_ventrolateral_protocerebrum"]),
        pack_item("Superior Protoc. (SLP/SMP)", de_a["cb_superior_protocerebrum"]),
    ]
    draw_lesion_panel(
        (36, 140, 1384, 880),
        "A",
        "Lesion A: Silencing the Optic-to-Central Bridge",
        "Ablation of vp_lobula_columnar (5,509 neurons) during Visual Looming Escape",
        items_a,
        (14, 165, 233),
    )

    # Panel B: Lesion B (olf_antennal_lobe)
    lb = lesions["lesion_b_antennal_lobe_relay"]
    de_b = lb["downstream_effects"]
    items_b = [
        pack_item("MB Output (mb_output_neurons)", de_b["mb_output_neurons"]),
        pack_item("Lateral Horn (olf_lateral_horn)", de_b["olf_lateral_horn"]),
        pack_item("Kenyon Cells (mb_kenyon_cells)", de_b["mb_kenyon_cells"]),
        pack_item("Superior Protoc. (SLP/SMP)", de_b["cb_superior_protocerebrum"]),
    ]
    draw_lesion_panel(
        (1416, 140, 2764, 880),
        "B",
        "Lesion B: Silencing the Olfactory Relay (Antennal Lobe)",
        "Ablation of olf_antennal_lobe (1,154 neurons) during Olfactory Food Attraction",
        items_b,
        (16, 185, 129),
    )

    # Panel C: Lesion C (cb_gnathal_sez)
    lc = lesions["lesion_c_sez_feeding_hub"]
    de_c = lc["downstream_effects"]
    cn_c = lc["canonical_neuron_effects"]["MN9_hz"]
    items_c = [
        pack_item("Proboscis Motor MN9 (PER)", cn_c),
        pack_item("Cranial Motor (out_motor)", de_c["out_motor"]),
        pack_item("Descending (out_descending)", de_c["out_descending"]),
    ]
    draw_lesion_panel(
        (36, 906, 1384, 1624),
        "C",
        "Lesion C: Silencing the Gustatory Hub (SEZ)",
        "Ablation of cb_gnathal_sez (4,228 neurons) during Sugar Feeding Reflex (PER)",
        items_c,
        (245, 158, 11),
    )

    # Panel D: Competitive Gustatory Integration (Sugar vs Sugar+Bitter vs Bitter)
    pD = (1416, 906, 2764, 1624)
    draw_panel_box(draw, pD, "D", "Competitive Integration: Bitter Suppression of MN9")
    draw.text(
        (pD[0] + 30, pD[1] + 72),
        "Simultaneous co-stimulation of 29 sugar GRNs (180 Hz) + 20 bitter GRNs (150 Hz)",
        fill=TEXT_MED,
        font=F_ITALIC(16),
        anchor="lm",
    )

    gx0, gy0, gx1, gy1 = pD[0] + 150, pD[1] + 130, pD[2] - 80, pD[3] - 110
    gh = gy1 - gy0
    max_y = 125.0

    for yv in [0, 25, 50, 75, 100, 125]:
        yy = gy1 - int((yv / max_y) * gh)
        draw.line((gx0, yy, gx1, yy), fill=GRID, width=1)
        draw.text((gx0 - 14, yy), f"{yv} Hz", fill=TEXT_MED, font=F_MONO(16), anchor="rm")
    draw.line((gx0, gy0, gx0, gy1), fill=TEXT_DARK, width=2)
    draw.line((gx0, gy1, gx1, gy1), fill=TEXT_DARK, width=2)

    sugar_val = float(co_sup["pre_lesion_hz"])
    sugar_ci = float(co_sup["pre_lesion_ci95_half_hz"])
    co_val = float(co_sup["post_lesion_hz"])
    co_ci = float(co_sup["post_lesion_ci95_half_hz"])
    sup_pct = float(co_sup["reduction_pct"])
    sup_ci = float(co_sup["reduction_pct_ci95_half"])

    conds = [
        ("Sugar Only\n(29 LB3 GRNs)", sugar_val, sugar_ci, (245, 158, 11)),
        ("Sugar + Bitter\n(Co-Stimulation)", co_val, co_ci, (239, 68, 68)),
        ("Bitter Only\n(20 LB1 GRNs)", 0.0, 0.0, (100, 116, 139)),
    ]
    slot_w = (gx1 - gx0) // 3
    bar_w_v = 160
    centers = []
    tops = []
    for i, (clbl, cval, cci, ccol) in enumerate(conds):
        cx = gx0 + i * slot_w + slot_w // 2
        bh = int((cval / max_y) * gh)
        by_top = gy1 - bh
        centers.append(cx)
        if bh > 0:
            draw.rounded_rectangle((cx - bar_w_v // 2, by_top, cx + bar_w_v // 2, gy1), radius=8, fill=ccol)
        else:
            draw.rectangle((cx - bar_w_v // 2, gy1 - 4, cx + bar_w_v // 2, gy1), fill=ccol)

        # Vertical 95% CI error bar
        y_hi = gy1 - int((max(0.0, cval - cci) / max_y) * gh)
        y_lo = gy1 - int((min(max_y, cval + cci) / max_y) * gh)
        if cci > 0:
            draw_v_error_bar(draw, cx, y_lo, y_hi, TEXT_DARK, cap=8)
            tops.append(y_lo)
            lbl_val = f"{cval:.1f} ± {cci:.1f} Hz"
        else:
            tops.append(by_top)
            lbl_val = "0.0 Hz"

        draw.text((cx, tops[-1] - 14), lbl_val, fill=TEXT_DARK, font=F_TITLE(19), anchor="mb")
        l1, l2 = clbl.split("\n")
        draw.text((cx, gy1 + 22), l1, fill=TEXT_DARK, font=F_TITLE(17), anchor="mt")
        draw.text((cx, gy1 + 46), l2, fill=TEXT_MED, font=F_REG(15), anchor="mt")

    # Bracket showing -87.10% ± 6.23% suppression
    b_y = min(tops[0], tops[1]) - 54
    draw.line((centers[0], tops[0] - 42, centers[0], b_y, centers[1], b_y, centers[1], tops[1] - 42), fill=(185, 28, 28), width=3)
    mid_x = (centers[0] + centers[1]) // 2
    draw.rounded_rectangle((mid_x - 190, b_y - 24, mid_x + 190, b_y + 20), radius=10, fill=(254, 226, 226), outline=(185, 28, 28), width=2)
    draw.text((mid_x, b_y - 2), f"Suppression: -{sup_pct:.2f}% ± {sup_ci:.2f}%", fill=(185, 28, 28), font=F_TITLE(17), anchor="mm")

    draw_footer(
        draw,
        W,
        H,
        f"Empirical source: flywire_v783_experiments.json (virtual_lesions_ablation & bitter_avoidance). All bars show mean ± Student-t 95% CI across n = {n_trials} seeds (500 ms/trial).",
    )

    out = OUT_DIR / "fig4_causal_virtual_lesions.png"
    img.save(out, dpi=(300, 300))
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Figure 5: Sensitivity Analysis (w_syn ±20%, dt Convergence) & 3D Geometry Validation
# ---------------------------------------------------------------------------
def generate_fig5(exp_data: dict, geom_data: dict):
    W, H = 2800, 1280
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    sa = exp_data["sensitivity_analysis"]
    sa_sum = sa["summary"]
    n_sa = int(sa["n_trials"])

    draw_header(
        draw,
        W,
        "Figure 5. Parameter Sensitivity, Numerical Timestep Convergence, and Quantitative 3D Volumetric Validation",
        f"LIF robustness across synaptic weight perturbations (w_syn ±20%, n = {n_sa}), timestep halving (dt = 0.1 vs. 0.2 ms), and 3D Surface Nets template validation (8 µm grid)",
    )

    # 3 equal-height panels side-by-side
    pA = (36, 140, 960, 1224)
    pB = (986, 140, 1860, 1224)
    pC = (1886, 140, 2764, 1224)

    # -----------------------------------------------------------------------
    # Panel A: Synaptic Weight Sensitivity (w_syn -20%, 0%, +20%)
    # -----------------------------------------------------------------------
    draw_panel_box(draw, pA, "A", "Synaptic Weight Sensitivity (w_syn ±20%)")

    # Summary badge showing 29-region Pearson r across 5 core scenarios
    draw.rounded_rectangle((pA[0] + 24, pA[1] + 66, pA[2] - 24, pA[1] + 118), radius=8, fill=(239, 246, 255), outline=(147, 197, 253), width=1)
    draw.text(
        ((pA[0] + pA[2]) // 2, pA[1] + 92),
        f"29-Region Mean Pearson r (5 scenarios):  -20%: r = {sa_sum['w_syn_minus20pct_mean_pearson_r']:.3f}   |   +20%: r = {sa_sum['w_syn_plus20pct_mean_pearson_r']:.3f}",
        fill=(30, 58, 138),
        font=F_TITLE(16),
        anchor="mm",
    )

    # Legend for 3 w_syn levels
    w_levels = [
        ("w_syn_0.220_mV_minus20pct", "-20% (0.220 mV)", (56, 189, 248)),
        ("w_syn_0.275_mV_nominal", "Nominal (0.275 mV)", (30, 64, 175)),
        ("w_syn_0.330_mV_plus20pct", "+20% (0.330 mV)", (249, 115, 22)),
    ]
    lx = pA[0] + 54
    ly = pA[1] + 138
    for _, wlbl, wcol in w_levels:
        draw.rounded_rectangle((lx, ly, lx + 20, ly + 20), radius=4, fill=wcol)
        draw.text((lx + 28, ly + 10), wlbl, fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
        lx += 280

    ws = sa["w_syn_sweep"]
    groups_a = [
        ("MN9\n(Sugar)", "sugar_feeding_per", "MN9_hz"),
        ("MN9\n(Sug+Bit)", "bitter_co_stimulation", "MN9_hz"),
        ("aBN1\n(Groom)", "antennal_grooming", "aBN1_hz"),
        ("DNp01\n(Loom)", "visual_looming_escape", "DNp01_giant_fiber_max_hz"),
        ("aDN1\n(Groom)", "antennal_grooming", "aDN1_hz"),
    ]

    ax0, ay0, ax1, ay1 = pA[0] + 95, pA[1] + 188, pA[2] - 32, pA[3] - 115
    ah = ay1 - ay0
    max_y_a = 135.0
    for yv in [0, 25, 50, 75, 100, 125]:
        yy = ay1 - int((yv / max_y_a) * ah)
        draw.line((ax0, yy, ax1, yy), fill=GRID, width=1)
        draw.text((ax0 - 12, yy), f"{yv}", fill=TEXT_MED, font=F_MONO(15), anchor="rm")
    draw.text((pA[0] + 28, (ay0 + ay1) // 2), "Hz", fill=TEXT_MED, font=F_TITLE(17), anchor="mm")
    draw.line((ax0, ay0, ax0, ay1), fill=TEXT_DARK, width=2)
    draw.line((ax0, ay1, ax1, ay1), fill=TEXT_DARK, width=2)

    gw = (ax1 - ax0) // len(groups_a)
    bw_a = 34
    gap_a = 6
    for gi, (glbl, sc_key, m_key) in enumerate(groups_a):
        gx_center = ax0 + gi * gw + gw // 2
        start_x = gx_center - (3 * bw_a + 2 * gap_a) // 2
        for wi, (wkey, _, wcol) in enumerate(w_levels):
            d = ws[sc_key][wkey]["canonical_markers_ci95"][m_key]
            val = float(d["mean"])
            ci = float(d["ci95_half"])
            bx = start_x + wi * (bw_a + gap_a)
            bh = int((val / max_y_a) * ah)
            by_top = ay1 - bh
            if bh > 0:
                draw.rounded_rectangle((bx, by_top, bx + bw_a, ay1), radius=4, fill=wcol)
            y_lo = ay1 - int((min(max_y_a, val + ci) / max_y_a) * ah)
            y_hi = ay1 - int((max(0.0, val - ci) / max_y_a) * ah)
            if ci > 0:
                draw_v_error_bar(draw, bx + bw_a // 2, y_lo, y_hi, TEXT_DARK, cap=5)
        l1, l2 = glbl.split("\n")
        draw.text((gx_center, ay1 + 18), l1, fill=TEXT_DARK, font=F_TITLE(16), anchor="mt")
        draw.text((gx_center, ay1 + 40), l2, fill=TEXT_MED, font=F_REG(14), anchor="mt")

    draw.text(
        ((ax0 + ax1) // 2, pA[3] - 26),
        "Canonical sensory-motor circuits preserve qualitative selectivity across ±20% weight shifts.",
        fill=TEXT_MED,
        font=F_ITALIC(14),
        anchor="mm",
    )

    # -----------------------------------------------------------------------
    # Panel B: Numerical Timestep Convergence (dt = 0.1 ms vs dt = 0.2 ms)
    # -----------------------------------------------------------------------
    draw_panel_box(draw, pB, "B", "Timestep Convergence (dt = 0.1 vs. 0.2 ms)")

    draw.rounded_rectangle((pB[0] + 24, pB[1] + 66, pB[2] - 24, pB[1] + 118), radius=8, fill=(236, 253, 245), outline=(110, 231, 183), width=1)
    draw.text(
        ((pB[0] + pB[2]) // 2, pB[1] + 92),
        f"29-Region Mean r = {sa_sum['dt_convergence_mean_pearson_r']:.4f}  (min {sa_sum['dt_convergence_min_pearson_r']:.4f})  |  MAE = {sa_sum['dt_convergence_mean_mae_hz']:.4f} Hz",
        fill=(6, 95, 70),
        font=F_TITLE(16),
        anchor="mm",
    )

    # Scatter plot of canonical markers (dt=0.1 ms on x, dt=0.2 ms on y)
    bx0, by0, bx1, by1 = pB[0] + 100, pB[1] + 148, pB[2] - 44, pB[1] + 740
    bw_b = bx1 - bx0
    bh_b = by1 - by0
    max_hz_b = 115.0

    for tick in [0, 20, 40, 60, 80, 100]:
        tx = bx0 + int((tick / max_hz_b) * bw_b)
        ty = by1 - int((tick / max_hz_b) * bh_b)
        draw.line((tx, by0, tx, by1), fill=GRID, width=1)
        draw.line((bx0, ty, bx1, ty), fill=GRID, width=1)
        draw.text((tx, by1 + 12), f"{tick}", fill=TEXT_MED, font=F_MONO(14), anchor="mt")
        draw.text((bx0 - 12, ty), f"{tick}", fill=TEXT_MED, font=F_MONO(14), anchor="rm")

    # Dashed y = x identity line
    steps_dash = 36
    for s in range(0, steps_dash, 2):
        t0 = s / steps_dash
        t1 = min(1.0, (s + 1) / steps_dash)
        draw.line(
            (bx0 + int(t0 * bw_b), by1 - int(t0 * bh_b), bx0 + int(t1 * bw_b), by1 - int(t1 * bh_b)),
            fill=(100, 116, 139),
            width=2,
        )
    draw.text((bx1 - 32, by0 + 12), "y = x", fill=TEXT_MED, font=F_ITALIC(16), anchor="rm")

    draw.line((bx0, by0, bx0, by1), fill=TEXT_DARK, width=2)
    draw.line((bx0, by1, bx1, by1), fill=TEXT_DARK, width=2)
    draw.text(((bx0 + bx1) // 2, by1 + 42), "Firing Rate at dt = 0.1 ms (Hz)", fill=TEXT_DARK, font=F_TITLE(16), anchor="mt")
    draw.text((pB[0] + 30, (by0 + by1) // 2), "dt=0.2\n(Hz)", fill=TEXT_DARK, font=F_TITLE(15), anchor="mm")

    dtc = sa["dt_convergence"]
    pts_b = [
        ("MN9 (Sugar)", "sugar_feeding_per", "MN9_hz", (245, 158, 11), (-18, -22), "rm"),
        ("MN9 (Sug+Bit)", "bitter_co_stimulation", "MN9_hz", (239, 68, 68), (14, -14), "lm"),
        ("aBN1 (Groom)", "antennal_grooming", "aBN1_hz", (236, 72, 153), (-14, -18), "rm"),
        ("DNp01 max", "visual_looming_escape", "DNp01_giant_fiber_max_hz", (14, 165, 233), (-14, -18), "rm"),
        ("DNp01 mean", "visual_looming_escape", "DNp01_giant_fiber_mean_hz", (2, 132, 199), (14, 14), "lm"),
        ("aDN1/2", "antennal_grooming", "aDN1_hz", (168, 85, 247), (14, 10), "lm"),
        ("LPLC2", "visual_looming_escape", "LPLC2_mean_hz", (6, 182, 212), (14, 4), "lm"),
    ]
    for plbl, sc_key, m_key, pcol, (dx, dy), anch in pts_b:
        d = dtc[sc_key]["dt_0.2_ms_vs_dt_0.1_ms"]
        x_val = float(d["canonical_markers_dt01"][m_key])
        y_val = float(d["canonical_markers_dt02"][m_key])
        px = bx0 + int((x_val / max_hz_b) * bw_b)
        py = by1 - int((y_val / max_hz_b) * bh_b)
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=pcol, outline=(255, 255, 255), width=2)
        draw.text((px + dx, py + dy), plbl, fill=TEXT_DARK, font=F_TITLE(14), anchor=anch)

    # Compact per-scenario convergence table below scatter
    ty0 = by1 + 78
    draw.rounded_rectangle((pB[0] + 24, ty0, pB[2] - 24, pB[3] - 20), radius=10, fill=(255, 255, 255), outline=BORDER, width=1)
    draw.text((pB[0] + 40, ty0 + 22), "Core Scenario (29 Regions)", fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
    draw.text((pB[0] + 470, ty0 + 22), "Pearson r", fill=TEXT_DARK, font=F_TITLE(15), anchor="mm")
    draw.text((pB[0] + 620, ty0 + 22), "MAE (Hz)", fill=TEXT_DARK, font=F_TITLE(15), anchor="mm")
    draw.text((pB[2] - 42, ty0 + 22), "Max Δ (Hz)", fill=TEXT_DARK, font=F_TITLE(15), anchor="rm")
    draw.line((pB[0] + 32, ty0 + 40, pB[2] - 32, ty0 + 40), fill=BORDER, width=1)

    sc_nice = [
        ("sugar_feeding_per", "Sugar Feeding (PER)"),
        ("bitter_co_stimulation", "Sugar + Bitter Co-Stim."),
        ("visual_looming_escape", "Visual Looming Escape"),
        ("olfactory_food_attraction", "Olfactory Food Attraction"),
        ("antennal_grooming", "Antennal Grooming"),
    ]
    ry = ty0 + 60
    for sc_key, sc_lbl in sc_nice:
        d = dtc[sc_key]["dt_0.2_ms_vs_dt_0.1_ms"]
        draw.text((pB[0] + 40, ry), sc_lbl, fill=TEXT_DARK, font=F_REG(15), anchor="lm")
        draw.text((pB[0] + 470, ry), f"{d['pearson_r_29_regions']:.5f}", fill=(6, 95, 70), font=F_MONO_B(15), anchor="mm")
        draw.text((pB[0] + 620, ry), f"{d['mae_hz_29_regions']:.4f}", fill=TEXT_MED, font=F_MONO(15), anchor="mm")
        draw.text((pB[2] - 42, ry), f"{d['max_abs_diff_hz']:.3f}", fill=TEXT_MED, font=F_MONO(15), anchor="rm")
        ry += 38

    # -----------------------------------------------------------------------
    # Panel C: 3D Volumetric Template Validation (Dice / IoU / Enclosure / Symmetry)
    # -----------------------------------------------------------------------
    draw_panel_box(draw, pC, "C", "3D Volumetric Validation vs. Templates")

    tc = geom_data["template_comparisons"]
    enc = geom_data["neuron_enclosure"]
    sym = geom_data["bilateral_symmetry"]

    # Legend
    draw.rounded_rectangle((pC[0] + 40, pC[1] + 74, pC[0] + 62, pC[1] + 94), radius=4, fill=(79, 70, 229))
    draw.text((pC[0] + 72, pC[1] + 84), "3D Dice (DSC)", fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")
    draw.rounded_rectangle((pC[0] + 255, pC[1] + 74, pC[0] + 277, pC[1] + 94), radius=4, fill=(14, 165, 233))
    draw.text((pC[0] + 287, pC[1] + 84), "3D IoU (Jaccard)", fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")
    draw.text((pC[2] - 32, pC[1] + 84), "8 µm Voxel Grid", fill=TEXT_MED, font=F_ITALIC(15), anchor="rm")

    cx0, cy0, cx1, cy1 = pC[0] + 95, pC[1] + 132, pC[2] - 34, pC[1] + 730
    ch = cy1 - cy0
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = cy1 - int(yv * ch)
        draw.line((cx0, yy, cx1, yy), fill=GRID, width=1)
        draw.text((cx0 - 12, yy), f"{yv:.1f}", fill=TEXT_MED, font=F_MONO(15), anchor="rm")
    draw.line((cx0, cy0, cx0, cy1), fill=TEXT_DARK, width=2)
    draw.line((cx0, cy1, cx1, cy1), fill=TEXT_DARK, width=2)

    tmpl_bars = [
        ("FLYWIRE\nWhole-Brain", tc["whole_brain_vs_FLYWIRE_whole_brain"]),
        ("FLYWIRE\nCentral Brain", tc["central_brain_vs_FLYWIRE_central"]),
        ("JRC2018F\n(Isotropic)", tc["whole_brain_vs_JRC2018F_isotropic_scaled"]),
    ]
    slot_c = (cx1 - cx0) // len(tmpl_bars)
    bw_c = 78
    gap_c = 14
    for ti, (tlbl, td) in enumerate(tmpl_bars):
        tcx = cx0 + ti * slot_c + slot_c // 2
        dice_v = float(td["dice_dsc"])
        iou_v = float(td["iou_jaccard"])
        hd95_v = float(td["hd95_um"])

        # Dice bar
        x_d = tcx - bw_c - gap_c // 2
        h_d = int(dice_v * ch)
        draw.rounded_rectangle((x_d, cy1 - h_d, x_d + bw_c, cy1), radius=6, fill=(79, 70, 229))
        draw.text((x_d + bw_c // 2, cy1 - h_d - 10), f"{dice_v:.4f}", fill=(49, 46, 129), font=F_TITLE(16), anchor="mb")

        # IoU bar
        x_i = tcx + gap_c // 2
        h_i = int(iou_v * ch)
        draw.rounded_rectangle((x_i, cy1 - h_i, x_i + bw_c, cy1), radius=6, fill=(14, 165, 233))
        draw.text((x_i + bw_c // 2, cy1 - h_i - 10), f"{iou_v:.4f}", fill=(3, 105, 161), font=F_TITLE(16), anchor="mb")

        l1, l2 = tlbl.split("\n")
        draw.text((tcx, cy1 + 16), l1, fill=TEXT_DARK, font=F_TITLE(16), anchor="mt")
        draw.text((tcx, cy1 + 38), l2, fill=TEXT_MED, font=F_REG(14), anchor="mt")
        draw.text((tcx, cy1 + 60), f"HD95 = {hd95_v:.1f} µm", fill=TEXT_LIGHT, font=F_MONO(13), anchor="mt")

    # KPI summary cards at bottom of Panel C
    ky0 = cy1 + 102
    ky1 = pC[3] - 24
    draw.rounded_rectangle((pC[0] + 24, ky0, pC[2] - 24, ky1), radius=12, fill=(15, 23, 42))
    geom_kpis = [
        (f"{enc['inside_strict_pct']:.2f}%", "Strict Neuron\nEnclosure", (56, 189, 248)),
        (f"{enc['inside_within_1vox_pct']:.1f}%", "1-Voxel (8 µm)\nEnclosure", (52, 211, 153)),
        (f"{sym['mean_volume_symmetry_index']:.4f}", "Bilateral Symmetry\n(27 Region Pairs)", (251, 191, 36)),
    ]
    gkw = (pC[2] - pC[0] - 48) // 3
    for i, (gval, glbl, gcol) in enumerate(geom_kpis):
        gx = pC[0] + 24 + i * gkw + gkw // 2
        gmid = (ky0 + ky1) // 2
        draw.text((gx, gmid - 38), gval, fill=gcol, font=F_TITLE(32), anchor="mm")
        l1, l2 = glbl.split("\n")
        draw.text((gx, gmid + 12), l1, fill=(226, 232, 240), font=F_TITLE(16), anchor="mm")
        draw.text((gx, gmid + 36), l2, fill=(148, 163, 184), font=F_REG(15), anchor="mm")
        if i > 0:
            draw.line((pC[0] + 24 + i * gkw, ky0 + 24, pC[0] + 24 + i * gkw, ky1 - 24), fill=(51, 65, 85), width=1)

    draw_footer(
        draw,
        W,
        H,
        "Empirical sources: flywire_v783_experiments.json (sensitivity_analysis, n = 5 seeds [101–105]) & flywire_v783_geometry_validation.json (FLYWIRE_whole_brain.ply, FLYWIRE.ply, JRC2018F.ply).",
    )

    out = OUT_DIR / "fig5_sensitivity_and_geometry_validation.png"
    img.save(out, dpi=(300, 300))
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")


def main():
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(EXPERIMENTS_PATH, "r", encoding="utf-8") as f:
        exp_data = json.load(f)
    with open(GEOMETRY_PATH, "r", encoding="utf-8") as f:
        geom_data = json.load(f)

    generate_fig1(stats, manifest)
    generate_fig2(stats)
    generate_fig3(stats, exp_data)
    generate_fig4(exp_data)
    generate_fig5(exp_data, geom_data)
    print("All 5 publication figures generated successfully.")


if __name__ == "__main__":
    main()
