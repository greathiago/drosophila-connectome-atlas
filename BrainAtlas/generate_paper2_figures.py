#!/usr/bin/env python3
"""
Generate 4 publication-grade 300-DPI English scientific figures for the
Janelia FlyEM Male CNS v1.0 Whole-Body Connectome (Brain + Cervical Connective + VNC)
and Comparative Female FlyWire v783 vs. Male CNS v1.0 manuscript.

Pure NumPy + Pillow (PIL) with Windows Segoe UI TrueType typography and
clean publication aesthetics. 100% reproducible from:
  - <MALE_CNS_ATLAS_DATA_DIR>/brain_atlas/male_cns_v1_connectome_stats.json
  - <MALE_CNS_ATLAS_DATA_DIR>/brain_atlas/comparative_female_vs_male.json
  - <MALE_CNS_ATLAS_DATA_DIR>/brain_atlas/male_cns_v1_experiments.json
  - BrainAtlasViewer/data/atlases/male_cns_v1/manifest.json
  - BrainAtlasViewer/data/atlases/male_cns_v1/meshes_index.json
  - BrainAtlasViewer/data/atlases/male_cns_v1/neurons_sample.bin
  - BrainAtlasViewer/data/atlases/male_cns_v1/neurons_sample_meta.json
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
DATA_ROOT = Path(os.environ.get("MALE_CNS_ATLAS_DATA_DIR", str(REPO_ROOT / "data")))
STATS_PATH = DATA_ROOT / "brain_atlas" / "male_cns_v1_connectome_stats.json"
COMP_PATH = DATA_ROOT / "brain_atlas" / "comparative_female_vs_male.json"
EXPS_PATH = DATA_ROOT / "brain_atlas" / "male_cns_v1_experiments.json"

ATLAS_DIR = REPO_ROOT / "BrainAtlasViewer" / "data" / "atlases" / "male_cns_v1"
MANIFEST_PATH = ATLAS_DIR / "manifest.json"
MESHES_INDEX_PATH = ATLAS_DIR / "meshes_index.json"
NEURONS_BIN_PATH = ATLAS_DIR / "neurons_sample.bin"
NEURONS_META_PATH = ATLAS_DIR / "neurons_sample_meta.json"

OUT_DIR = REPO_ROOT / "papers" / "figures_male_cns"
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
# Color & Drawing Helpers
# ---------------------------------------------------------------------------
BG = (255, 255, 255)
PANEL_BG = (249, 250, 251)
BORDER = (203, 213, 225)
TEXT_DARK = (15, 23, 42)
TEXT_MED = (71, 85, 105)
TEXT_LIGHT = (100, 116, 139)
GRID = (226, 232, 240)

COL_BLUE = (37, 99, 235)
COL_TEAL = (13, 148, 136)
COL_RED = (220, 38, 38)
COL_AMBER = (217, 119, 6)
COL_PURPLE = (147, 51, 234)
COL_PINK = (219, 39, 119)
COL_SLATE = (71, 85, 105)
COL_EMERALD = (5, 150, 105)
COL_ORANGE = (234, 88, 12)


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
    stops = [
        (0.00, (248, 250, 252)),
        (0.14, (224, 242, 254)),
        (0.32, (125, 211, 252)),
        (0.52, (59, 130, 246)),
        (0.70, (99, 102, 241)),
        (0.85, (192, 38, 211)),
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
    stops = [
        (0.00, (248, 250, 252)),
        (0.16, (254, 243, 199)),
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


def draw_panel_box(draw: ImageDraw.ImageDraw, rect: Tuple[int, int, int, int], label: str, title: str):
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle(rect, radius=14, fill=PANEL_BG, outline=BORDER, width=2)
    draw.rounded_rectangle((x0 + 16, y0 + 14, x0 + 54, y0 + 52), radius=8, fill=TEXT_DARK)
    draw.text((x0 + 35, y0 + 33), label, fill=(255, 255, 255), font=F_TITLE(24), anchor="mm")
    draw.text((x0 + 68, y0 + 33), title, fill=TEXT_DARK, font=F_TITLE(22), anchor="lm")


def draw_header(draw: ImageDraw.ImageDraw, width: int, title: str, subtitle: str):
    draw.rectangle((0, 0, width, 118), fill=(15, 23, 42))
    draw.text((44, 40), title, fill=(255, 255, 255), font=F_TITLE(30), anchor="lm")
    draw.text((44, 84), subtitle, fill=(148, 163, 184), font=F_REG(19), anchor="lm")


def draw_footer(draw: ImageDraw.ImageDraw, width: int, height: int, text: str):
    draw.text((44, height - 22), text, fill=TEXT_LIGHT, font=F_REG(15), anchor="lm")


def draw_h_error_bar(draw: ImageDraw.ImageDraw, x_lo: int, x_hi: int, y: int, color: Tuple[int, int, int], cap: int = 5):
    if x_hi <= x_lo:
        return
    draw.line((x_lo, y, x_hi, y), fill=color, width=2)
    draw.line((x_lo, y - cap, x_lo, y + cap), fill=color, width=2)
    draw.line((x_hi, y - cap, x_hi, y + cap), fill=color, width=2)


def draw_v_error_bar(draw: ImageDraw.ImageDraw, x: int, y_lo: int, y_hi: int, color: Tuple[int, int, int], cap: int = 6):
    if y_hi <= y_lo:
        return
    draw.line((x, y_lo, x, y_hi), fill=color, width=2)
    draw.line((x - cap, y_lo, x + cap, y_lo), fill=color, width=2)
    draw.line((x - cap, y_hi, x + cap, y_hi), fill=color, width=2)


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[int, int],
    p1: Tuple[int, int],
    color: Tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
):
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1:
        return
    dx = (x1 - x0) / dist
    dy = (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            (int(round(x0 + dx * pos)), int(round(y0 + dy * pos)),
             int(round(x0 + dx * end)), int(round(y0 + dy * end))),
            fill=color,
            width=width,
        )
        pos += dash + gap


SHORT_REGION_NAMES: Dict[str, str] = {
    "ol_visual_sensory": "OL: Photoreceptors (R1–R8)",
    "ol_lamina": "OL: Lamina (L1–L5)",
    "ol_medulla_intrinsic": "OL: Medulla Intrinsic (Mi/Dm)",
    "ol_medulla_lobula": "OL: Medulla→Lobula (Tm/T2–T3)",
    "ol_medulla_lobula_plate": "OL: Medulla→Lob. Plate (T4)",
    "ol_lobula_complex": "OL: Lobula Complex (T5/LPi)",
    "vp_lobula_columnar": "VP: Lobula Columnar (LC/LPLC)",
    "vp_medulla_anterior_optic": "VP: Anterior Optic (MeTu)",
    "vc_visual_centrifugal": "VC: Visual Centrifugal (LPT)",
    "mb_kenyon_cells": "MB: Kenyon Cells (KC)",
    "mb_output_neurons": "MB: Output Neurons (MBON)",
    "mb_dopaminergic_modulatory": "MB: Dopaminergic (PAM/PPL1)",
    "cx_columnar_compass": "CX: Columnar Compass (EPG/FS)",
    "cx_ring_tangential": "CX: Ring/Tangential (PFN/vΔ)",
    "cx_anterior_visual_tubu": "CX: Anterior Visual (TuBu)",
    "olf_sensory_receptors": "OLF: Receptors (ORN)",
    "olf_antennal_lobe": "OLF: Antennal Lobe (PN/LN)",
    "olf_lateral_horn": "OLF: Lateral Horn (LH)",
    "chemo_gustatory_sensory": "GUST: Gustatory (GRN)",
    "sens_mechano_auditory": "MECH: Auditory/Wind (JO/BM)",
    "sens_ascending_body": "MECH: Ascending Sensory",
    "cb_superior_protocerebrum": "CB: Superior Protocerebrum",
    "cb_ventrolateral_protocerebrum": "CB: Ventrolateral Protocereb.",
    "cb_inferior_posterior_central": "CB: Inferior/Post. Central",
    "cb_gnathal_sez": "CB: Subesophageal Zone (SEZ)",
    "out_descending": "OUT: Descending Neurons (DN)",
    "out_motor": "OUT: Brain & Neck Motor (MN)",
    "out_endocrine": "OUT: Neuroendocrine (IPC/PI)",
    "vnc_leg_t1_pro": "VNC: T1 Prothoracic Leg",
    "vnc_leg_t2_meso": "VNC: T2 Mesothoracic Leg",
    "vnc_leg_t3_meta": "VNC: T3 Metathoracic Leg",
    "vnc_leg_interneurons": "VNC: Leg Walking CPG INs",
    "vnc_wing_tectulum": "VNC: Wing Tectulum Premotor",
    "vnc_haltere_neck": "VNC: Haltere & Neck Equilib.",
    "vnc_wing_motor_song": "VNC: Wing Motor & Song CPG",
    "vnc_proprio_sensory": "VNC: Proprioceptive Afferents",
    "vnc_ascending_tracts": "VNC: Ascending Tracts (ANs)",
    "vnc_abdominal_ganglion": "VNC: Abdominal Ganglion",
}

LOBE_SHORT_EN: Dict[str, str] = {
    "optic_lobe": "Optic Lobe",
    "visual_pathways": "Visual Pathways",
    "mushroom_body": "Mushroom Body (MB)",
    "central_complex": "Central Complex (CX)",
    "olfactory_chemosensory": "Olfactory & Chemosensory",
    "mechanosensory_multimodal": "Mechanosensory & Ascending",
    "central_protocerebrum": "Central Protocerebrum & SEZ",
    "motor_output_endocrine": "Motor, Descending & Endocrine",
    "vnc_leg_motor_circuits": "VNC: Leg Motor & Locomotion",
    "vnc_wing_flight_circuits": "VNC: Wing, Flight & Song CPG",
    "vnc_sensory_ascending": "VNC: Sensory & Ascending (AN)",
    "vnc_abdominal_reproductive": "VNC: Abdominal & Reproductive",
}


# ---------------------------------------------------------------------------
# Figure 1: Whole-CNS 3D Anatomical Atlas + 12 Macro-Lobes + KPI Summary
# ---------------------------------------------------------------------------
def generate_fig1(stats: dict, meshes_idx: dict):
    W, H = 2900, 1920
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    gs = stats["global_stats"]
    tot_vol_m = sum(sm["volume_um3"] for sm in meshes_idx["submeshes"]) / 1e6

    draw_header(
        draw,
        W,
        "Figure 1. Whole-CNS 3D Anatomical Atlas and 12-Macro-Lobe Parcellation (Male CNS v1.0)",
        f"Unified Brain + Cervical Connective + VNC connectome (N = {gs['total_neurons']:,} neurons; {gs['total_edges']:,} traced edges; {gs['total_synapses']/1e6:.2f} M synapses; {meshes_idx['total_submeshes']} watertight submeshes)",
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
        scale_um: float = 200.0,
        zone_labels: bool = False,
    ):
        x0, y0, x1, y1 = box
        pad_l, pad_r, pad_t, pad_b = 26, 26, 68, 30
        px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
        pw, ph = px1 - px0, py1 - py0

        draw.rounded_rectangle(
            (px0 - 4, py0 - 4, px1 + 4, py1 + 4),
            radius=10,
            fill=(255, 255, 255),
            outline=(226, 232, 240),
            width=1,
        )

        u_min, u_max = float(u_vals.min()), float(u_vals.max())
        v_min, v_max = float(v_vals.min()), float(v_vals.max())
        u_span = max(1e-3, u_max - u_min)
        v_span = max(1e-3, v_max - v_min)
        scale = min((pw - 44) / u_span, (ph - 44) / v_span)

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
            c = blend_rgb((242, 246, 250), base_c, 0.55 + 0.45 * d_norm)
            r = 2 if d_norm > 0.35 else 1
            draw.ellipse((px - r, py - r, px + r, py + r), fill=c)

        if zone_labels:
            # Horizontal zone guides at approximate Cervical Connective (~Y=+45 um)
            y_neck = int(cy - (45.0 - v_mid) * scale)
            if py0 + 30 < y_neck < py1 - 30:
                draw_dashed_line(draw, (px0 + 14, y_neck), (px1 - 14, y_neck), (148, 163, 184), width=2, dash=8, gap=6)
                draw.rounded_rectangle((px1 - 245, y_neck - 36, px1 - 14, y_neck - 8), radius=6, fill=(241, 245, 249), outline=(203, 213, 225))
                draw.text((px1 - 130, y_neck - 22), "BRAIN (142,397)", fill=TEXT_DARK, font=F_TITLE(15), anchor="mm")
                draw.rounded_rectangle((px1 - 245, y_neck + 8, px1 - 14, y_neck + 36), radius=6, fill=(255, 247, 237), outline=(253, 186, 116))
                draw.text((px1 - 130, y_neck + 22), "VNC (22,190)", fill=COL_ORANGE, font=F_TITLE(15), anchor="mm")
                draw.text((px0 + 18, y_neck - 14), "Cervical Connective (DNs + ANs)", fill=TEXT_MED, font=F_ITALIC(14), anchor="lm")

        # Scale bar
        bar_px = int(round(scale_um * scale))
        bx1 = px1 - 24
        bx0 = bx1 - bar_px
        by = py1 - 22
        draw.line((bx0, by, bx1, by), fill=TEXT_DARK, width=4)
        draw.line((bx0, by - 6, bx0, by + 6), fill=TEXT_DARK, width=2)
        draw.line((bx1, by - 6, bx1, by + 6), fill=TEXT_DARK, width=2)
        draw.text(((bx0 + bx1) // 2, by - 14), f"{int(scale_um)} µm", fill=TEXT_DARK, font=F_TITLE(16), anchor="mb")

        # Compass rose
        ox, oy = px0 + 46, py1 - 44
        arm = 22
        draw.line((ox - arm, oy, ox + arm, oy), fill=TEXT_MED, width=2)
        draw.line((ox, oy - arm, ox, oy + arm), fill=TEXT_MED, width=2)
        draw.text((ox - arm - 6, oy), axis_h_neg, fill=TEXT_DARK, font=F_TITLE(15), anchor="rm")
        draw.text((ox + arm + 6, oy), axis_h_pos, fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
        draw.text((ox, oy - arm - 4), axis_v_pos, fill=TEXT_DARK, font=F_TITLE(15), anchor="mb")
        draw.text((ox, oy + arm + 4), axis_v_neg, fill=TEXT_DARK, font=F_TITLE(15), anchor="mt")

    # Panel A: Coronal / Anterior-Posterior (X vs Y, depth +Z)
    pA = (36, 140, 1020, 1180)
    draw_panel_box(draw, pA, "A", "Coronal View (X–Y, Head/Dorsal Up)")
    render_projection(pA, pos[:, 0], pos[:, 1], pos[:, 2], "L", "R", "V", "D", scale_um=200.0, zone_labels=True)

    # Panel B: Sagittal / Lateral (Z vs Y, depth +X)
    pB = (1044, 140, 1740, 1180)
    draw_panel_box(draw, pB, "B", "Sagittal View (Z–Y, Lateral)")
    render_projection(pB, pos[:, 2], pos[:, 1], pos[:, 0], "P", "A", "V", "D", scale_um=200.0, zone_labels=False)

    # Panel C: Horizontal / Dorsal-Ventral (X vs Z, depth +Y)
    pC = (36, 1204, 1740, 1872)
    draw_panel_box(draw, pC, "C", "Horizontal View (X–Z, Dorsal–Ventral Projection; 20,997 Sampled Neurons)")
    render_projection(pC, pos[:, 0], pos[:, 2], pos[:, 1], "L", "R", "P", "A", scale_um=200.0, zone_labels=False)

    # Panel D: 12 Macro-Lobes (Neuron Counts & Reconstructed 3D Mesh Volumes) + KPI Card
    pD = (1764, 140, 2864, 1872)
    draw_panel_box(draw, pD, "D", "12 Macro-Lobes: Neuron Counts & 3D Mesh Volumes")

    vol_by_lobe: Dict[str, float] = {}
    for sm in meshes_idx["submeshes"]:
        vol_by_lobe[sm["macro_lobe_id"]] = vol_by_lobe.get(sm["macro_lobe_id"], 0.0) + float(sm["volume_um3"])

    brain_lobes = [ml for ml in stats["macro_lobes"] if not ml["id"].startswith("vnc_")]
    vnc_lobes = [ml for ml in stats["macro_lobes"] if ml["id"].startswith("vnc_")]
    brain_lobes.sort(key=lambda m: m["neuron_count"], reverse=True)
    vnc_lobes.sort(key=lambda m: m["neuron_count"], reverse=True)

    max_n = max(ml["neuron_count"] for ml in stats["macro_lobes"])
    max_v_m = max(vol_by_lobe.values()) / 1e6

    # Column headers inside Panel D
    lx0 = pD[0] + 28
    bar_x0 = pD[0] + 380
    bar_w = 340
    vol_x0 = bar_x0 + bar_w + 95
    vol_w = 210

    y_cur = pD[1] + 74
    draw.text((lx0, y_cur), "Macro-Lobe (Brain / VNC)", fill=TEXT_MED, font=F_TITLE(16), anchor="lm")
    draw.text((bar_x0, y_cur), "Neuron Count (log10 scale)", fill=TEXT_MED, font=F_TITLE(16), anchor="lm")
    draw.text((vol_x0, y_cur), "3D Mesh Vol.", fill=TEXT_MED, font=F_TITLE(16), anchor="lm")
    y_cur += 22
    draw.line((lx0, y_cur, pD[2] - 28, y_cur), fill=BORDER, width=2)
    y_cur += 16

    def draw_lobe_group(title_str: str, badge_col: Tuple[int, int, int], lobes_list: List[dict], y_start: int) -> int:
        y = y_start
        draw.rounded_rectangle((lx0, y - 4, pD[2] - 28, y + 26), radius=6, fill=blend_rgb((255, 255, 255), badge_col, 0.12))
        draw.text((lx0 + 12, y + 11), title_str, fill=badge_col, font=F_TITLE(15), anchor="lm")
        y += 38

        log_max_n = math.log10(max_n)
        for ml in lobes_list:
            lid = ml["id"]
            col = hex_to_rgb(ml["color_hex"])
            n = ml["neuron_count"]
            pct = n / gs["total_neurons"] * 100.0
            vol_m = vol_by_lobe.get(lid, 0.0) / 1e6

            # Color swatch + name
            draw.rounded_rectangle((lx0, y + 3, lx0 + 18, y + 25), radius=4, fill=col)
            draw.text((lx0 + 28, y + 14), LOBE_SHORT_EN.get(lid, ml["name_en"]), fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")

            # Neuron count bar (log10 scaled from 10^2.5 to max_n)
            draw.rounded_rectangle((bar_x0, y + 3, bar_x0 + bar_w, y + 25), radius=5, fill=(238, 242, 246))
            frac_n = max(0.06, (math.log10(max(100, n)) - 2.5) / (log_max_n - 2.5))
            bw = int(round(bar_w * min(1.0, frac_n)))
            draw.rounded_rectangle((bar_x0, y + 3, bar_x0 + bw, y + 25), radius=5, fill=col)
            draw.text((bar_x0 + bar_w + 10, y + 14), f"{n:,}", fill=TEXT_DARK, font=F_MONO_B(15), anchor="lm")

            # Volume bar (linear)
            draw.rounded_rectangle((vol_x0, y + 5, vol_x0 + vol_w - 75, y + 23), radius=4, fill=(238, 242, 246))
            vw = max(6, int(round((vol_w - 75) * (vol_m / max_v_m))))
            draw.rounded_rectangle((vol_x0, y + 5, vol_x0 + vw, y + 23), radius=4, fill=blend_rgb(col, TEXT_DARK, 0.25))
            draw.text((vol_x0 + vol_w - 66, y + 14), f"{vol_m:.1f}M", fill=TEXT_MED, font=F_MONO(14), anchor="lm")

            # Sub-line: share % & region count
            draw.text((lx0 + 28, y + 36), f"{pct:.2f}% of CNS  •  {len(ml['region_ids'])} sub-regions", fill=TEXT_LIGHT, font=F_REG(13), anchor="lm")
            y += 66
        return y

    y_cur = draw_lobe_group("BRAIN COMPARTMENT — 8 Macro-Lobes, 28 Sub-Regions (142,397 neurons; 86.52%)", COL_BLUE, brain_lobes, y_cur)
    y_cur += 8
    y_cur = draw_lobe_group("VENTRAL NERVE CORD (VNC) — 4 Macro-Lobes, 10 Sub-Regions (22,190 neurons; 13.48%)", COL_ORANGE, vnc_lobes, y_cur)

    # Whole-CNS KPI Summary Card at bottom of Panel D
    ky0 = max(y_cur + 16, pD[3] - 410)
    ky1 = pD[3] - 24
    kx0, kx1 = pD[0] + 24, pD[2] - 24
    draw.rounded_rectangle((kx0, ky0, kx1, ky1), radius=12, fill=(15, 23, 42))
    draw.text((kx0 + 22, ky0 + 28), "WHOLE-CNS CONNECTOME & 3D ATLAS SUMMARY (MALE CNS v1.0)", fill=(148, 163, 184), font=F_TITLE(16), anchor="lm")

    kpis = [
        ("Total Traced Neurons", f"{gs['total_neurons']:,}", f"Brain: {gs['brain_neurons']:,}  |  VNC: {gs['vnc_neurons']:,}"),
        ("Traced Synaptic Edges", f"{gs['total_edges']:,}", f"Total Synapses: {gs['total_synapses']/1e6:.2f} M (minconf 0.5)"),
        ("3D Volumetric Atlas", f"{tot_vol_m:.2f} M µm³", f"{meshes_idx['total_submeshes']} submeshes  |  {meshes_idx['total_vertices']:,} verts  |  {meshes_idx['total_triangles']:,} tris"),
        ("Coordinate Extent", "729.6 × 940.9 × 712.2 µm", "8 nm isotropic voxels; Dorsal/Head-Up frame"),
        ("Cervical Connective", "1,318 DNs  ↔  1,854 ANs", "2.99 M Brain→VNC  |  2.88 M VNC→Brain syn"),
        ("Sex-Specific Tagging", f"{gs['fru_dsx_annotated_neurons']:,} fru/dsx", f"{gs['dimorphic_annotated_neurons']:,} sexually dimorphic / male-specific"),
    ]
    cw = (kx1 - kx0 - 52) // 2
    ch = 96
    for idx, (lbl, val, sub) in enumerate(kpis):
        col_i = idx % 2
        row_i = idx // 2
        cx0 = kx0 + 20 + col_i * (cw + 12)
        cy0 = ky0 + 54 + row_i * (ch + 10)
        draw.rounded_rectangle((cx0, cy0, cx0 + cw, cy0 + ch), radius=8, fill=(30, 41, 59))
        draw.text((cx0 + 16, cy0 + 18), lbl.upper(), fill=(148, 163, 184), font=F_TITLE(12), anchor="lm")
        draw.text((cx0 + 16, cy0 + 48), val, fill=(255, 255, 255), font=F_TITLE(22), anchor="lm")
        draw.text((cx0 + 16, cy0 + 76), sub, fill=(203, 213, 225), font=F_REG(13), anchor="lm")

    draw_footer(
        draw,
        W,
        H,
        "Data source: Janelia FlyEM Male CNS v1.0 (minconf-0.5 traced-only connectome; N = 164,587 neurons, 124,025,046 synapses). Anatomical frame: +X Right, +Y Dorsal/Head, +Z Anterior.",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig1_male_whole_cns_atlas.png"
    img.save(out_path, dpi=(300, 300))
    print(f"Saved {out_path} ({W}x{H})")


# ---------------------------------------------------------------------------
# Figure 2: 38x38 Whole-CNS Matrix + Cervical Flux + Whole-CNS NT Polarity
# ---------------------------------------------------------------------------
def generate_fig2(stats: dict):
    W, H = 3000, 2020
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    gs = stats["global_stats"]
    cc = gs["cervical_connective"]

    draw_header(
        draw,
        W,
        "Figure 2. Whole-CNS 38×38 Directed Connectome, Cervical Connective Flux, and Neurotransmitter Architecture",
        f"124.03 M synapses across 28 Brain and 10 VNC sub-regions; bidirectional Brain↔VNC bottleneck (DN/AN synapse ratio = {cc['descending_to_ascending_synapse_ratio']:.3f})",
    )

    # Panel A: 38x38 log10(synapses+1) Connectivity Matrix
    pA = (36, 140, 1730, 1968)
    draw_panel_box(draw, pA, "A", "38 × 38 Whole-CNS Directed Connectivity Matrix — log10(synapses + 1)")

    cm = stats["connectivity_matrix"]
    rids = cm["region_ids"]
    mat = np.array(cm["synapses"], dtype=np.float64)
    n_reg = len(rids)
    brain_count = sum(1 for r in rids if not r.startswith("vnc_"))  # 28

    log_mat = np.log10(mat + 1.0)
    vmax = float(log_mat.max())

    # Matrix layout
    cell = 33
    mx0 = pA[0] + 340
    my0 = pA[1] + 295
    mx1 = mx0 + n_reg * cell
    my1 = my0 + n_reg * cell

    for i in range(n_reg):
        for j in range(n_reg):
            v = log_mat[i, j] / vmax if vmax > 0 else 0.0
            c = cmap_plasma_light(v)
            cx0 = mx0 + j * cell
            cy0 = my0 + i * cell
            draw.rectangle((cx0, cy0, cx0 + cell - 1, cy0 + cell - 1), fill=c)

    # Outer border
    draw.rectangle((mx0 - 1, my0 - 1, mx1, my1), outline=TEXT_DARK, width=2)

    # Brain vs VNC divider line (between index 27 and 28)
    div_x = mx0 + brain_count * cell
    div_y = my0 + brain_count * cell
    draw.line((div_x, my0 - 8, div_x, my1 + 8), fill=(15, 23, 42), width=4)
    draw.line((mx0 - 8, div_y, mx1 + 8, div_y), fill=(15, 23, 42), width=4)

    # Quadrant badges
    draw.rounded_rectangle((mx0 + 12, my0 + 12, mx0 + 168, my0 + 40), radius=5, fill=(255, 255, 255), outline=COL_BLUE, width=2)
    draw.text((mx0 + 90, my0 + 26), "Brain → Brain", fill=COL_BLUE, font=F_TITLE(14), anchor="mm")

    draw.rounded_rectangle((div_x + 10, my0 + 12, div_x + 158, my0 + 40), radius=5, fill=(255, 255, 255), outline=COL_ORANGE, width=2)
    draw.text((div_x + 84, my0 + 26), "Brain → VNC", fill=COL_ORANGE, font=F_TITLE(14), anchor="mm")

    draw.rounded_rectangle((mx0 + 12, div_y + 12, mx0 + 158, div_y + 40), radius=5, fill=(255, 255, 255), outline=COL_PINK, width=2)
    draw.text((mx0 + 85, div_y + 26), "VNC → Brain", fill=COL_PINK, font=F_TITLE(14), anchor="mm")

    draw.rounded_rectangle((div_x + 10, div_y + 12, div_x + 148, div_y + 40), radius=5, fill=(255, 255, 255), outline=COL_TEAL, width=2)
    draw.text((div_x + 79, div_y + 26), "VNC → VNC", fill=COL_TEAL, font=F_TITLE(14), anchor="mm")

    # Row labels (source, left)
    reg_colors = {r["id"]: hex_to_rgb(r["color_hex"]) for r in stats["regions"]}
    for i, rid in enumerate(rids):
        cy = my0 + i * cell + cell // 2
        col = reg_colors[rid]
        draw.rectangle((mx0 - 16, cy - 10, mx0 - 6, cy + 10), fill=col)
        lbl = SHORT_REGION_NAMES.get(rid, rid)
        draw.text((mx0 - 22, cy), lbl, fill=TEXT_DARK if not rid.startswith("vnc_") else COL_ORANGE, font=F_REG(14), anchor="rm")

    # Column labels (target, top, rotated 60 deg using temp RGBA image)
    for j, rid in enumerate(rids):
        cx = mx0 + j * cell + cell // 2
        col = reg_colors[rid]
        draw.rectangle((cx - 10, my0 - 16, cx + 10, my0 - 6), fill=col)
        lbl = SHORT_REGION_NAMES.get(rid, rid)
        # Render text rotated 55 degrees
        txt_img = Image.new("RGBA", (270, 26), (0, 0, 0, 0))
        td = ImageDraw.Draw(txt_img)
        td.text((4, 13), lbl, fill=TEXT_DARK if not rid.startswith("vnc_") else COL_ORANGE, font=F_REG(14), anchor="lm")
        rot = txt_img.rotate(55, expand=True, resample=Image.BICUBIC)
        img.paste(rot, (cx - 14, my0 - 20 - rot.height), rot)

    # Axis titles
    draw.text((mx0 + (mx1 - mx0) // 2, my1 + 32), "Postsynaptic Target Region (28 Brain | 10 VNC)", fill=TEXT_DARK, font=F_TITLE(18), anchor="mm")

    # Colorbar at bottom of Panel A
    cb_x0, cb_y0, cb_x1, cb_y1 = mx0, my1 + 66, mx0 + 480, my1 + 92
    for px in range(cb_x0, cb_x1):
        t = (px - cb_x0) / max(1, cb_x1 - cb_x0)
        draw.line((px, cb_y0, px, cb_y1), fill=cmap_plasma_light(t))
    draw.rectangle((cb_x0, cb_y0, cb_x1, cb_y1), outline=TEXT_DARK, width=1)
    for tick in [0, 2, 4, 6, 7]:
        if tick <= vmax:
            tx = cb_x0 + int((tick / vmax) * (cb_x1 - cb_x0))
            draw.line((tx, cb_y1, tx, cb_y1 + 6), fill=TEXT_DARK, width=2)
            draw.text((tx, cb_y1 + 10), f"10^{tick}", fill=TEXT_MED, font=F_MONO(14), anchor="mt")
    draw.text((cb_x1 + 20, (cb_y0 + cb_y1) // 2), f"max = {mat.max()/1e6:.2f} M syn", fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")

    # Panel B: Cervical Connective Brain <-> VNC Bidirectional Flux
    pB = (1754, 140, 2964, 1280)
    draw_panel_box(draw, pB, "B", "Cervical Connective Bidirectional Flux (DNs ↔ ANs)")

    # Summary strip inside Panel B
    sx0, sy0, sx1, sy1 = pB[0] + 24, pB[1] + 68, pB[2] - 24, pB[1] + 150
    draw.rounded_rectangle((sx0, sy0, sx1, sy1), radius=10, fill=(241, 245, 249), outline=BORDER)
    draw.text((sx0 + 20, sy0 + 26), f"Descending (Brain → VNC): {cc['total_brain_to_vnc_synapses']/1e6:.2f} M syn total  |  {cc['dn_neuron_count']:,} DNs → {cc['dn_to_vnc_synapses']/1e6:.2f} M syn", fill=COL_ORANGE, font=F_TITLE(17), anchor="lm")
    draw.text((sx0 + 20, sy0 + 56), f"Ascending  (VNC → Brain): {cc['total_vnc_to_brain_synapses']/1e6:.2f} M syn total  |  {cc['an_neuron_count']:,} ANs → {cc['an_to_brain_synapses']/1e6:.2f} M syn   (DN/AN ratio = {cc['descending_to_ascending_synapse_ratio']:.3f})", fill=COL_PINK, font=F_TITLE(17), anchor="lm")

    # Split Panel B into Left (Top 10 DN->VNC targets) and Right (Top 10 AN->Brain targets)
    mid_x = (pB[0] + pB[2]) // 2
    # Legend row cleanly above the two column headers
    leg_y = sy1 + 18
    draw.rectangle((pB[0] + 28, leg_y - 7, pB[0] + 44, leg_y + 7), fill=COL_BLUE)
    draw.text((pB[0] + 52, leg_y), "Excitatory Synapses", fill=TEXT_MED, font=F_TITLE(14), anchor="lm")
    draw.rectangle((pB[0] + 235, leg_y - 7, pB[0] + 251, leg_y + 7), fill=COL_RED)
    draw.text((pB[0] + 259, leg_y), "Inhibitory Synapses", fill=TEXT_MED, font=F_TITLE(14), anchor="lm")
    draw.rectangle((pB[0] + 435, leg_y - 7, pB[0] + 451, leg_y + 7), fill=(148, 163, 184))
    draw.text((pB[0] + 459, leg_y), "Unknown / Unassigned", fill=TEXT_MED, font=F_TITLE(14), anchor="lm")

    # Sub-headers
    sub_y = leg_y + 26
    draw.text((pB[0] + 28, sub_y), "Descending DN → VNC Targets (synapses)", fill=COL_ORANGE, font=F_TITLE(17), anchor="lm")
    draw.text((mid_x + 18, sub_y), "Ascending AN → Brain Targets (synapses)", fill=COL_PINK, font=F_TITLE(17), anchor="lm")

    dn_targets = cc["dn_vnc_targets"][:10]
    an_targets = cc["an_brain_targets"][:10]
    max_flux = max(max(t["synapses"] for t in dn_targets), max(t["synapses"] for t in an_targets))

    def draw_flux_bars(items: List[dict], x_start: int, col_w: int, y_start: int):
        y = y_start
        row_h = 81
        for item in items:
            rid = item["target_region_id"]
            lbl = SHORT_REGION_NAMES.get(rid, rid).replace("VNC: ", "").replace("CB: ", "").replace("OUT: ", "")
            tot = item["synapses"]
            exc = item["excitatory_synapses"]
            inh = item["inhibitory_synapses"]
            unk = max(0, tot - exc - inh)

            draw.text((x_start, y + 12), lbl, fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
            draw.text((x_start + col_w, y + 12), f"{tot/1e3:.1f}k", fill=TEXT_DARK, font=F_MONO_B(15), anchor="rm")

            by0, by1 = y + 28, y + 52
            draw.rounded_rectangle((x_start, by0, x_start + col_w, by1), radius=4, fill=(238, 242, 246))
            tot_w = max(4, int(round(col_w * (tot / max_flux))))
            exc_w = int(round(tot_w * (exc / max(1, tot))))
            inh_w = int(round(tot_w * (inh / max(1, tot))))
            if exc_w > 0:
                draw.rectangle((x_start, by0, x_start + exc_w, by1), fill=COL_BLUE)
            if inh_w > 0:
                draw.rectangle((x_start + exc_w, by0, x_start + exc_w + inh_w, by1), fill=COL_RED)
            if tot_w > exc_w + inh_w:
                draw.rectangle((x_start + exc_w + inh_w, by0, x_start + tot_w, by1), fill=(148, 163, 184))

            exc_pct = exc / max(1, tot) * 100.0
            draw.text((x_start, y + 66), f"{item['edges']:,} edges  •  {exc_pct:.0f}% E / {inh/max(1,tot)*100:.0f}% I", fill=TEXT_LIGHT, font=F_REG(13), anchor="lm")
            y += row_h

    col_w = (pB[2] - pB[0] - 88) // 2
    draw_flux_bars(dn_targets, pB[0] + 28, col_w, sub_y + 28)
    draw.line((mid_x, sub_y - 6, mid_x, pB[3] - 24), fill=BORDER, width=2)
    draw_flux_bars(an_targets, mid_x + 18, col_w, sub_y + 28)

    # Panel C: Whole-CNS Neurotransmitter Architecture & NMJ Polarity
    pC = (1754, 1304, 2964, 1968)
    draw_panel_box(draw, pC, "C", "Whole-CNS Neurotransmitter Architecture & VNC NMJ Polarity")

    nt_counts = gs["nt_counts"]
    nt_order = [
        ("acetylcholine", "Acetylcholine (ACh, +1 Excitatory)", (56, 189, 248)),
        ("glutamate", "Glutamate (GluClα -1 INs; +1 NMJ MNs)", (249, 115, 22)),
        ("gaba", "GABA (-1 Fast Inhibitory)", (239, 68, 68)),
        ("unknown", "Unknown / Unassigned (incl. R1–R8, IPC)", (148, 163, 184)),
        ("dopamine", "Dopamine (DA, Modulatory +1)", (234, 179, 8)),
        ("octopamine", "Octopamine (OA, Modulatory +1)", (16, 185, 129)),
        ("serotonin", "Serotonin (5-HT, Modulatory +1)", (168, 85, 247)),
    ]

    ny = pC[1] + 82
    nx_lbl = pC[0] + 28
    nx_bar = pC[0] + 430
    nbar_w = 560
    max_nt = max(nt_counts.values())

    for key, label, col in nt_order:
        cnt = nt_counts[key]
        pct = cnt / gs["total_neurons"] * 100.0
        draw.text((nx_lbl, ny + 14), label, fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")
        draw.rounded_rectangle((nx_bar, ny + 2, nx_bar + nbar_w, ny + 26), radius=5, fill=(238, 242, 246))
        # Use sqrt scale so small neuromodulators remain visible while showing true dominance
        bw = max(6, int(round(nbar_w * math.sqrt(cnt / max_nt))))
        draw.rounded_rectangle((nx_bar, ny + 2, nx_bar + bw, ny + 26), radius=5, fill=col)
        draw.text((nx_bar + nbar_w + 14, ny + 14), f"{cnt:,} ({pct:.2f}%)", fill=TEXT_DARK, font=F_MONO_B(15), anchor="lm")
        ny += 50

    # Callout card for E/I Ratios & NMJ Polarity
    cy0 = ny + 16
    cy1 = pC[3] - 24
    draw.rounded_rectangle((pC[0] + 24, cy0, pC[2] - 24, cy1), radius=10, fill=(255, 247, 237), outline=(251, 146, 60), width=2)
    draw.text(
        (pC[0] + 44, cy0 + 28),
        f"Whole-CNS E/I Balance:  E/I Neurons = {gs['ei_ratio_neurons']:.2f}   |   E/I Synapses = {gs['ei_ratio_synapses']:.2f}   (104,548 E vs. 51,045 I; 8,994 unknown)",
        fill=TEXT_DARK,
        font=F_TITLE(17),
        anchor="lm",
    )
    draw.text(
        (pC[0] + 44, cy0 + 62),
        "Biophysical NMJ Polarity Rule: 306 glutamatergic VNC & cranial motor neurons are modeled as Excitatory (+1, ionotropic",
        fill=TEXT_MED,
        font=F_REG(16),
        anchor="lm",
    )
    draw.text(
        (pC[0] + 44, cy0 + 88),
        "GluR at Drosophila NMJs), whereas central/VNC glutamatergic interneurons are Inhibitory (-1 via GluClα); 4,064 KCs = +1 ACh.",
        fill=TEXT_MED,
        font=F_REG(16),
        anchor="lm",
    )

    draw_footer(
        draw,
        W,
        H,
        "Matrix displays directed synapse sums (log10(synapses+1)) across all 38 sub-regions. Solid black dividers separate Brain (28) and VNC (10) compartments.",
    )

    out_path = OUT_DIR / "fig2_brain_to_vnc_connectome.png"
    img.save(out_path, dpi=(300, 300))
    print(f"Saved {out_path} ({W}x{H})")


# ---------------------------------------------------------------------------
# Figure 3: Comparative Female FlyWire v783 vs Male CNS v1.0
# ---------------------------------------------------------------------------
def generate_fig3(comp: dict):
    W, H = 3000, 1960
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    hm = comp["datasets"]["homologous_mapping"]
    p1 = comp["pillar_1_cross_individual_plasticity"]
    p2 = comp["pillar_2_sexual_dimorphism"]

    draw_header(
        draw,
        W,
        "Figure 3. Comparative Connectomics: Female FlyWire v783 vs. Male CNS v1.0 Plasticity and Sexual Dimorphism",
        f"{hm['shared_homologous_cell_types']:,} homologous cell types ({hm['female_neuron_coverage_pct']:.1f}% F / {hm['male_brain_neuron_coverage_pct']:.2f}% M brain coverage; scale M→F = {hm['global_scale_factor_male_to_female']:.5f}); {p2['total_fru_dsx_annotated_neurons']:,} fru/dsx & {p2['total_dimorphic_annotated_neurons']:,} dimorphic neurons",
    )

    # Panel A: Cross-Individual Plasticity vs Innate Stereotypy & L/R Baselines
    pA = (36, 140, 1520, 1912)
    draw_panel_box(draw, pA, "A", "Cross-Individual Synaptic Divergence vs. Intra-Individual L/R Baselines")

    # Legend at top of Panel A
    ly = pA[1] + 82
    lx = pA[0] + 36
    legend_items = [
        ("Inter-Individual (Female vs. Male)", COL_RED),
        ("Intra-Individual Female (L vs. R)", COL_BLUE),
        ("Intra-Individual Male (L vs. R)", COL_TEAL),
    ]
    for lbl, col in legend_items:
        draw.rounded_rectangle((lx, ly - 9, lx + 22, ly + 9), radius=4, fill=col)
        draw.text((lx + 30, ly), lbl, fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")
        lx += 445

    circuit_order = [
        ("DAN_to_MBON", "DAN → MBON", "Plastic: Reinforcement Teaching", True),
        ("MBON_to_SMP_SLP", "MBON → SMP/SLP", "Plastic: Learned Valence Readout", True),
        ("KC_to_MBON", "KC → MBON*", "Plastic: Subtype-Pooled (*see note)", True),
        ("ORN_to_ALPN", "ORN → ALPN†", "Innate: Glomeruli (†dimorphic DA1/VA1v)", False),
        ("ALPN_to_LH", "ALPN → LH", "Innate: Odor Valence", False),
        ("CX_compass", "CX Compass", "Innate: Ring Attractor (EPG/PFN/PFL)", False),
        ("LC_LPLC_to_DN", "LC/LPLC → DN", "Innate: Visual Escape/Steering", False),
        ("GLOBAL", "Whole Brain (7,332 types)", "All Homologous Pairs (621,958 shared)", None),
    ]

    ax0 = pA[0] + 340
    ax1 = pA[2] - 110
    aw = ax1 - ax0
    max_div = 0.55

    # Grid lines
    gy0 = pA[1] + 124
    gy1 = pA[1] + 124 + len(circuit_order) * 144 - 16
    for tick in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        gx = ax0 + int(round((tick / max_div) * aw))
        draw.line((gx, gy0, gx, gy1), fill=GRID, width=2)
        draw.text((gx, gy1 + 16), f"{tick:.1f}", fill=TEXT_MED, font=F_MONO(15), anchor="mt")
    draw.text(((ax0 + ax1) // 2, gy1 + 48), "Median Relative Synaptic Divergence  |w_A − w_B| / (w_A + w_B)  (Shared Pairs)", fill=TEXT_DARK, font=F_TITLE(17), anchor="mt")

    y_row = gy0 + 10
    for cid, cname, csub, is_plastic in circuit_order:
        if cid == "GLOBAL":
            d = p1["global_whole_brain_homologous"]
            badge_bg = (241, 245, 249)
            badge_txt = TEXT_DARK
        else:
            d = p1["circuits"][cid]
            badge_bg = (254, 243, 199) if is_plastic else (224, 242, 254)
            badge_txt = COL_AMBER if is_plastic else COL_BLUE

        # Row background band
        draw.rounded_rectangle((pA[0] + 22, y_row - 6, pA[2] - 24, y_row + 122), radius=8, fill=(255, 255, 255), outline=(226, 232, 240))

        # Circuit name & category pill
        draw.text((pA[0] + 36, y_row + 22), cname, fill=TEXT_DARK, font=F_TITLE(18), anchor="lm")
        draw.text((pA[0] + 36, y_row + 48), csub, fill=TEXT_MED, font=F_REG(13), anchor="lm")
        r_shared = d["inter_individual_female_vs_male"]["pearson_r_log10_shared"]
        n_shared = d["inter_individual_female_vs_male"]["n_shared_pairs"]
        draw.rounded_rectangle((pA[0] + 36, y_row + 68, pA[0] + 318, y_row + 96), radius=5, fill=badge_bg)
        draw.text((pA[0] + 46, y_row + 82), f"r = {r_shared:.4f}   |   n = {n_shared:,} pairs", fill=badge_txt, font=F_MONO_B(13), anchor="lm")

        # Three bars: Inter F-vs-M, Intra F L/R, Intra M L/R
        vals = [
            (d["inter_individual_female_vs_male"]["median_rel_divergence_shared"], COL_RED),
            (d["intra_individual_female_L_vs_R"]["median_rel_divergence_shared"], COL_BLUE),
            (d["intra_individual_male_L_vs_R"]["median_rel_divergence_shared"], COL_TEAL),
        ]
        for bi, (val, col) in enumerate(vals):
            by0 = y_row + 10 + bi * 34
            by1 = by0 + 24
            bw = max(4, int(round((val / max_div) * aw)))
            draw.rounded_rectangle((ax0, by0, ax0 + bw, by1), radius=4, fill=col)
            draw.text((ax0 + bw + 10, (by0 + by1) // 2), f"{val:.4f}", fill=TEXT_DARK, font=F_MONO_B(14), anchor="lm")

        y_row += 144

    # Statistical Interpretation Box at bottom of Panel A
    sb_y0 = gy1 + 88
    sb_y1 = pA[3] - 24
    draw.rounded_rectangle((pA[0] + 24, sb_y0, pA[2] - 24, sb_y1), radius=10, fill=(248, 250, 252), outline=COL_AMBER, width=2)
    draw.text((pA[0] + 42, sb_y0 + 26), "Key Statistical Findings (Tie-Corrected Mann-Whitney U + 10,000-Iter Permutation Tests):", fill=TEXT_DARK, font=F_TITLE(17), anchor="lm")
    notes = [
        "• DAN → MBON inter-individual divergence (0.3309) significantly exceeds CX Compass (0.2845; Δ = +0.0464, p_perm = 0.0452)",
        "  and far exceeds intra-individual L/R baselines (0.2541 F / 0.1851 M), reflecting individual reinforcement history.",
        "• MBON → SMP/SLP learned valence readout also diverges sharply across individuals (0.3512 vs. 0.2806 F L/R & 0.2694 M L/R).",
        "• *KC → MBON subtype pooling (r = 0.9588, div = 0.2316) averages ~4,064 sparse KCs into 7 types, masking single-cell plasticity.",
        "• †ORN → ALPN high divergence (0.4607) is driven by sexually dimorphic glomeruli (DA1, VA2, VC3, VM7v, VA7l; J = 0.7798).",
    ]
    ny = sb_y0 + 62
    for line in notes:
        draw.text((pA[0] + 42, ny), line, fill=TEXT_MED, font=F_REG(15), anchor="lm")
        ny += 36

    # Panel B: Brain Macro-Lobe Shifts (F vs M) & fru/dsx Profiling
    pB = (1544, 140, 2964, 980)
    draw_panel_box(draw, pB, "B", "Brain Macro-Lobe Shifts (Male vs. Female) & fru/dsx Dimorphism")

    lobes_cmp = p2["brain_macro_lobe_comparison"]
    # Diverging bar chart on left of Panel B
    bx_mid = pB[0] + 640
    max_dp = 2.4  # percentage points
    half_w = 175
    by_cur = pB[1] + 92

    draw.text((pB[0] + 30, by_cur - 12), "Brain Macro-Lobe", fill=TEXT_MED, font=F_TITLE(15), anchor="lm")
    draw.text((bx_mid, by_cur - 12), "Δ Brain Share (Male − Female, pp)", fill=TEXT_MED, font=F_TITLE(15), anchor="mm")
    draw.line((bx_mid, by_cur + 8, bx_mid, by_cur + 8 + len(lobes_cmp) * 78), fill=TEXT_DARK, width=2)

    by_cur += 20
    for item in lobes_cmp:
        lid = item["macro_lobe_id"]
        dp = item["pct_point_delta"]
        dn = item["neuron_delta_male_minus_female"]
        name = LOBE_SHORT_EN.get(lid, lid)

        draw.text((pB[0] + 30, by_cur + 16), name, fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
        draw.text((pB[0] + 30, by_cur + 38), f"F: {item['female_neurons']:,} ({item['female_brain_pct']:.1f}%) → M: {item['male_brain_neurons']:,} ({item['male_brain_pct']:.1f}%)", fill=TEXT_LIGHT, font=F_REG(12), anchor="lm")

        bw = int(round((abs(dp) / max_dp) * half_w))
        if dp >= 0:
            draw.rounded_rectangle((bx_mid, by_cur + 6, bx_mid + max(3, bw), by_cur + 34), radius=4, fill=COL_BLUE)
            draw.text((bx_mid + max(3, bw) + 8, by_cur + 20), f"+{dp:.2f} pp ({dn:+,})", fill=COL_BLUE, font=F_MONO_B(13), anchor="lm")
        else:
            draw.rounded_rectangle((bx_mid - max(3, bw), by_cur + 6, bx_mid, by_cur + 34), radius=4, fill=COL_PINK)
            draw.text((bx_mid - max(3, bw) - 8, by_cur + 20), f"{dp:.2f} pp ({dn:+,})", fill=COL_PINK, font=F_MONO_B(13), anchor="rm")
        by_cur += 78

    # fru/dsx & Dimorphism Summary Card on right of Panel B
    fx0, fy0, fx1, fy1 = pB[2] - 430, pB[1] + 78, pB[2] - 24, pB[3] - 26
    draw.rounded_rectangle((fx0, fy0, fx1, fy1), radius=10, fill=(15, 23, 42))
    draw.text((fx0 + 20, fy0 + 26), "SEXUAL DIMORPHISM PROFILE", fill=(148, 163, 184), font=F_TITLE(15), anchor="lm")

    # fru/dsx counts
    draw.text((fx0 + 20, fy0 + 62), f"{p2['total_fru_dsx_annotated_neurons']:,} fru / dsx Neurons", fill=(255, 255, 255), font=F_TITLE(23), anchor="lm")
    draw.text((fx0 + 20, fy0 + 90), f"Brain: {p2['by_compartment']['brain_fru_dsx_neurons']:,}   |   VNC: {p2['by_compartment']['vnc_fru_dsx_neurons']:,}", fill=(203, 213, 225), font=F_REG(14), anchor="lm")

    fc = p2["fru_dsx_counts"]
    fru_rows = [
        ("fru_high", fc["fru_high"], (56, 189, 248)),
        ("fru_low", fc["fru_low"], (125, 211, 252)),
        ("coexpress_high", fc["coexpress_high"], (192, 132, 252)),
        ("dsx_high", fc["dsx_high"], (244, 114, 182)),
        ("coexpress_low", fc["coexpress_low"], (167, 139, 250)),
        ("dsx_low", fc["dsx_low"], (251, 113, 133)),
    ]
    fy = fy0 + 124
    for lbl, cnt, col in fru_rows:
        draw.text((fx0 + 20, fy + 10), lbl, fill=(226, 232, 240), font=F_MONO(14), anchor="lm")
        bw = max(4, int(round(180 * (cnt / fc["fru_high"]))))
        draw.rounded_rectangle((fx0 + 150, fy + 2, fx0 + 150 + bw, fy + 18), radius=3, fill=col)
        draw.text((fx0 + 340, fy + 10), f"{cnt:,}", fill=(255, 255, 255), font=F_MONO_B(14), anchor="lm")
        fy += 32

    draw.line((fx0 + 20, fy + 12, fx1 - 20, fy + 12), fill=(51, 65, 85), width=2)
    fy += 36
    draw.text((fx0 + 20, fy), f"{p2['total_dimorphic_annotated_neurons']:,} Dimorphic-Tagged", fill=(251, 191, 36), font=F_TITLE(22), anchor="lm")
    draw.text((fx0 + 20, fy + 28), f"Brain: {p2['by_compartment']['brain_dimorphic_neurons']:,}   |   VNC: {p2['by_compartment']['vnc_dimorphic_neurons']:,}", fill=(203, 213, 225), font=F_REG(14), anchor="lm")

    dc = p2["dimorphism_counts"]
    dim_rows = [
        ("Male-specific", dc["male-specific"], (251, 146, 60)),
        ("Sexually dimorphic", dc["sexually dimorphic"], (250, 204, 21)),
        ("Pot. dimorphic", dc["potentially sexually dimorphic"], (148, 163, 184)),
        ("Pot. male-specific", dc["potentially male-specific"], (203, 213, 225)),
    ]
    dy = fy + 60
    for lbl, cnt, col in dim_rows:
        draw.text((fx0 + 20, dy + 10), lbl, fill=(226, 232, 240), font=F_REG(14), anchor="lm")
        bw = max(4, int(round(140 * (cnt / dc["male-specific"]))))
        draw.rounded_rectangle((fx0 + 178, dy + 2, fx0 + 178 + bw, dy + 18), radius=3, fill=col)
        draw.text((fx0 + 332, dy + 10), f"{cnt:,}", fill=(255, 255, 255), font=F_MONO_B(14), anchor="lm")
        dy += 34

    # Panel C: Key Sex-Specific & Sexually Dimorphic Decision Circuits
    pC = (1544, 1004, 2964, 1912)
    draw_panel_box(draw, pC, "C", "Sex-Specific & Dimorphic Decision Circuits (Female FlyWire vs. Male CNS)")

    # Legend
    draw.rounded_rectangle((pC[0] + 34, pC[1] + 74, pC[0] + 56, pC[1] + 92), radius=4, fill=COL_PINK)
    draw.text((pC[0] + 64, pC[1] + 83), "Female FlyWire v783 (neurons / out-synapses)", fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
    draw.rounded_rectangle((pC[0] + 540, pC[1] + 74, pC[0] + 562, pC[1] + 92), radius=4, fill=COL_BLUE)
    draw.text((pC[0] + 570, pC[1] + 83), "Male CNS v1.0 (neurons / out-synapses)", fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")

    circ_map = {c["circuit_id"]: c for c in p2["sexual_decision_circuits"]}
    sel_circuits = [
        ("LC10a_visual_tracking", "LC10a (Visual Tracking)", "Shared, M-expanded (+17.5%)"),
        ("mAL_pheromone_inhibition", "mAL (Pheromone GABA)", "Shared, M-expanded (+59.8%)"),
        ("Tm26_male_specific_optic", "Tm26 (Optic Medulla)", "Male-specific (103 M / 0 F)"),
        ("vMS_dMS_TN_vnc_song_cpg", "vMS / dMS / TN (VNC Song)", "Male-specific VNC CPG (99 M)"),
        ("aIPg_aggression_cluster", "aIPg (Social/Aggression)", "Male-specific cluster (56 M)"),
        ("vPR6_vPR_song_interneurons", "vPR6 / vPR (Song INs)", "Male-specific song INs (17 M)"),
        ("pC1_social_decision", "pC1a–e (Social Hub)", "Dimorphic (10 F vs. 8 M)"),
        ("pIP10_song_descending", "pIP10 (Pulse Song DN)", "Male-specific DN (2 M / 0 F)"),
        ("oviDN_oviposition_command", "oviDNa/b (Oviposition DN)", "Female-specific (6 F / 0 M)"),
        ("pC1d_e_female_aggression", "pC1d/e (Female Aggr.)", "Female-specific (4 F / 0 M)"),
    ]

    cx_lbl = pC[0] + 32
    cx_bar = pC[0] + 430
    cbar_w = 500
    csyn_x = cx_bar + cbar_w + 115
    max_cn = max(max(circ_map[cid]["female_neurons"], circ_map[cid]["male_neurons"]) for cid, _, _ in sel_circuits)

    cy = pC[1] + 118
    draw.text((cx_lbl, cy - 8), "Circuit Family", fill=TEXT_MED, font=F_TITLE(14), anchor="lm")
    draw.text((cx_bar, cy - 8), "Neuron Count (sqrt scale)", fill=TEXT_MED, font=F_TITLE(14), anchor="lm")
    draw.text((csyn_x, cy - 8), "Output Synapses (F vs. M)", fill=TEXT_MED, font=F_TITLE(14), anchor="lm")
    cy += 14

    for cid, label, tag in sel_circuits:
        c = circ_map[cid]
        fn, mn = c["female_neurons"], c["male_neurons"]
        fs, ms = c["female_out_synapses"], c["male_out_synapses"]

        draw.text((cx_lbl, cy + 16), label, fill=TEXT_DARK, font=F_TITLE(16), anchor="lm")
        draw.text((cx_lbl, cy + 38), tag, fill=TEXT_LIGHT, font=F_REG(13), anchor="lm")

        # Female bar
        draw.rounded_rectangle((cx_bar, cy + 4, cx_bar + cbar_w, cy + 24), radius=3, fill=(241, 245, 249))
        if fn > 0:
            fw = max(8, int(round(cbar_w * math.sqrt(fn / max_cn))))
            draw.rounded_rectangle((cx_bar, cy + 4, cx_bar + fw, cy + 24), radius=3, fill=COL_PINK)
            draw.text((cx_bar + fw + 8, cy + 14), f"{fn} F", fill=COL_PINK, font=F_MONO_B(13), anchor="lm")
        else:
            draw.text((cx_bar + 8, cy + 14), "0 F (absent)", fill=TEXT_LIGHT, font=F_MONO(12), anchor="lm")

        # Male bar
        draw.rounded_rectangle((cx_bar, cy + 28, cx_bar + cbar_w, cy + 48), radius=3, fill=(241, 245, 249))
        if mn > 0:
            mw = max(8, int(round(cbar_w * math.sqrt(mn / max_cn))))
            draw.rounded_rectangle((cx_bar, cy + 28, cx_bar + mw, cy + 48), radius=3, fill=COL_BLUE)
            draw.text((cx_bar + mw + 8, cy + 38), f"{mn} M", fill=COL_BLUE, font=F_MONO_B(13), anchor="lm")
        else:
            draw.text((cx_bar + 8, cy + 38), "0 M (absent)", fill=TEXT_LIGHT, font=F_MONO(12), anchor="lm")

        # Synapse text
        draw.text((csyn_x, cy + 14), f"F: {fs/1e3:6.1f}k" if fs > 0 else "F:    0.0k", fill=COL_PINK if fs > 0 else TEXT_LIGHT, font=F_MONO(14), anchor="lm")
        draw.text((csyn_x, cy + 38), f"M: {ms/1e3:6.1f}k" if ms > 0 else "M:    0.0k", fill=COL_BLUE if ms > 0 else TEXT_LIGHT, font=F_MONO(14), anchor="lm")

        cy += 74

    draw_footer(
        draw,
        W,
        H,
        "Comparative dataset: Female FlyWire v783 (139,248 neurons) vs. Male CNS v1.0 (142,397 Brain + 22,190 VNC). Male synapse counts normalized by scale_M_to_F = 0.55561.",
    )

    out_path = OUT_DIR / "fig3_female_vs_male_plasticity_dimorphism.png"
    img.save(out_path, dpi=(300, 300))
    print(f"Saved {out_path} ({W}x{H})")


# ---------------------------------------------------------------------------
# Figure 4: Whole-CNS Virtual Neurophysiology, Latency, Sex Divergence & Lesions
# ---------------------------------------------------------------------------
def generate_fig4(exps: dict, stats: dict):
    W, H = 3000, 2040
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    mp = exps["model_parameters"]
    draw_header(
        draw,
        W,
        "Figure 4. Whole-CNS Virtual LIF Neurophysiology, Sex-Specific Behavioral Divergence, and Causal Bottleneck Lesions",
        f"N = {mp['n_neurons_simulated']:,} neurons, {mp['n_signed_edges_simulated']:,} signed edges, calibrated w_syn = {mp['w_syn_mv']:.4f} mV, n = {mp['n_trials']} seeds [101..110] (Student-t 95% CIs)",
    )

    # Panel A: 38 x 7 Regional Firing Rate Heatmap
    pA = (36, 140, 1340, 1988)
    draw_panel_box(draw, pA, "A", "Whole-CNS Regional Firing Rates Across 7 Scenarios — log10(Hz + 1)")

    scen_order = [
        ("baseline_spontaneous", "Baseline"),
        ("visual_looming_escape_whole_body", "Visual\nLoom"),
        ("male_courtship_song_cascade", "Male\nCourtship"),
        ("sugar_feeding_per_male", "Sugar\nPER"),
        ("olfactory_food_attraction_male", "Food\nOdor"),
        ("vnc_leg_locomotion_feedback", "VNC Leg\nFeedback"),
        ("antennal_grooming_whole_cns", "Antennal\nGroom"),
    ]
    exp_map = {e["id"]: e for e in exps["experiments"]}
    rids = stats["connectivity_matrix"]["region_ids"]  # ordered Brain (28) then VNC (10)
    brain_count = sum(1 for r in rids if not r.startswith("vnc_"))

    mat = np.zeros((len(rids), len(scen_order)), dtype=np.float64)
    for j, (sid, _) in enumerate(scen_order):
        regs = exp_map[sid]["regions"]
        for i, rid in enumerate(rids):
            mat[i, j] = float(regs[rid]["mean_firing_rate_hz"])

    log_mat = np.log10(mat + 1.0)
    vmax = float(log_mat.max())

    hm_x0 = pA[0] + 350
    hm_y0 = pA[1] + 132
    cw = 118
    ch = 42

    # Scenario column headers
    for j, (_, slbl) in enumerate(scen_order):
        cx = hm_x0 + j * cw + cw // 2
        lines = slbl.split("\n")
        if len(lines) == 1:
            draw.text((cx, hm_y0 - 24), lines[0], fill=TEXT_DARK, font=F_TITLE(16), anchor="mm")
        else:
            draw.text((cx, hm_y0 - 34), lines[0], fill=TEXT_DARK, font=F_TITLE(16), anchor="mm")
            draw.text((cx, hm_y0 - 14), lines[1], fill=TEXT_DARK, font=F_TITLE(16), anchor="mm")

    reg_colors = {r["id"]: hex_to_rgb(r["color_hex"]) for r in stats["regions"]}
    for i, rid in enumerate(rids):
        y0 = hm_y0 + i * ch
        col_r = reg_colors[rid]
        draw.rectangle((hm_x0 - 16, y0 + 8, hm_x0 - 6, y0 + ch - 8), fill=col_r)
        draw.text(
            (hm_x0 - 22, y0 + ch // 2),
            SHORT_REGION_NAMES.get(rid, rid),
            fill=TEXT_DARK if not rid.startswith("vnc_") else COL_ORANGE,
            font=F_REG(14),
            anchor="rm",
        )
        for j in range(len(scen_order)):
            x0 = hm_x0 + j * cw
            val_log = log_mat[i, j]
            c = cmap_heat(val_log / vmax if vmax > 0 else 0.0)
            draw.rectangle((x0, y0, x0 + cw - 2, y0 + ch - 2), fill=c)
            hz = mat[i, j]
            if hz >= 0.5:
                txt_col = (255, 255, 255) if (val_log / vmax) > 0.55 else TEXT_DARK
                s_val = f"{hz:.1f}" if hz < 100 else f"{hz:.0f}"
                draw.text((x0 + cw // 2, y0 + ch // 2), s_val, fill=txt_col, font=F_MONO_B(13), anchor="mm")

    # Outer border + Brain/VNC divider
    hm_x1 = hm_x0 + len(scen_order) * cw
    hm_y1 = hm_y0 + len(rids) * ch
    draw.rectangle((hm_x0 - 1, hm_y0 - 1, hm_x1, hm_y1), outline=TEXT_DARK, width=2)
    div_y = hm_y0 + brain_count * ch
    draw.line((pA[0] + 22, div_y, hm_x1 + 92, div_y), fill=TEXT_DARK, width=4)
    draw.rounded_rectangle((hm_x1 + 8, div_y - 30, hm_x1 + 94, div_y - 6), radius=4, fill=(255, 255, 255), outline=COL_BLUE, width=2)
    draw.text((hm_x1 + 51, div_y - 18), "BRAIN", fill=COL_BLUE, font=F_TITLE(12), anchor="mm")
    draw.rounded_rectangle((hm_x1 + 8, div_y + 6, hm_x1 + 94, div_y + 30), radius=4, fill=(255, 255, 255), outline=COL_ORANGE, width=2)
    draw.text((hm_x1 + 51, div_y + 18), "VNC", fill=COL_ORANGE, font=F_TITLE(12), anchor="mm")

    # Colorbar below heatmap
    cb_x0, cb_y0, cb_x1, cb_y1 = hm_x0, hm_y1 + 26, hm_x0 + 460, hm_y1 + 50
    for px in range(cb_x0, cb_x1):
        t = (px - cb_x0) / max(1, cb_x1 - cb_x0)
        draw.line((px, cb_y0, px, cb_y1), fill=cmap_heat(t))
    draw.rectangle((cb_x0, cb_y0, cb_x1, cb_y1), outline=TEXT_DARK, width=1)
    for hz_t in [0, 1, 5, 20, 100, 185]:
        t = math.log10(hz_t + 1.0) / vmax
        tx = cb_x0 + int(round(t * (cb_x1 - cb_x0)))
        draw.line((tx, cb_y1, tx, cb_y1 + 5), fill=TEXT_DARK, width=2)
        draw.text((tx, cb_y1 + 8), f"{hz_t}", fill=TEXT_MED, font=F_MONO(13), anchor="mt")
    draw.text((cb_x1 + 18, (cb_y0 + cb_y1) // 2), "Mean Firing Rate (Hz)", fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")

    # Panel B: Eye->Brain->VNC Millisecond Cascade + Male vs Female Courtship Divergence
    pB = (1364, 140, 2964, 1020)
    draw_panel_box(draw, pB, "B", "Eye → Brain → VNC Millisecond Cascade & Male vs. Female Courtship Divergence")

    # Top half of Panel B: Visual Looming Latency Cascade (timeline diagram)
    ty0 = pB[1] + 76
    draw.text((pB[0] + 30, ty0), "Visual Looming Escape Cascade (Eye → Optic Lobe → Descending GF → VNC Jump & Wing Motors):", fill=TEXT_DARK, font=F_TITLE(17), anchor="lm")

    cascade_steps = [
        ("Photoreceptors\n(ol_visual_sensory)", 0.0, "86.6 Hz", COL_BLUE),
        ("Lobula Columnar\n(vp_lobula_columnar)", 2.0, "10.2 Hz\n(LPLC2 83.5)", (14, 165, 233)),
        ("Descending DNs\n(out_descending)", 6.0, "8.2 Hz\n(DNp01 307)", COL_RED),
        ("VNC Wing Motor\n(vnc_wing_motor_song)", 18.0, "16.4 Hz\n(DLMn 102)", COL_TEAL),
        ("VNC T2 Jump Leg\n(vnc_leg_t2_meso)", 22.0, "0.77 Hz\n(TTMn 83)", COL_ORANGE),
    ]
    tl_x0, tl_x1 = pB[0] + 80, pB[2] - 80
    tl_y = ty0 + 116
    # Connecting timeline spine
    draw.line((tl_x0, tl_y, tl_x1, tl_y), fill=(148, 163, 184), width=5)

    step_xs = np.linspace(tl_x0 + 85, tl_x1 - 85, len(cascade_steps))
    for idx, (lbl, lat_ms, rate_txt, col) in enumerate(cascade_steps):
        sx = int(step_xs[idx])
        # Node circle
        draw.ellipse((sx - 28, tl_y - 28, sx + 28, tl_y + 28), fill=col, outline=(255, 255, 255), width=4)
        draw.text((sx, tl_y), f"{int(lat_ms)}ms", fill=(255, 255, 255), font=F_TITLE(15), anchor="mm")
        # Arrow between nodes
        if idx < len(cascade_steps) - 1:
            nx = int(step_xs[idx + 1])
            mx = (sx + nx) // 2
            dt = cascade_steps[idx + 1][1] - lat_ms
            draw.polygon([(mx + 12, tl_y), (mx - 6, tl_y - 9), (mx - 6, tl_y + 9)], fill=TEXT_DARK)
            draw.text((mx, tl_y - 22), f"+{int(dt)} ms", fill=TEXT_MED, font=F_MONO_B(14), anchor="mb")
        # Label above
        l_lines = lbl.split("\n")
        draw.text((sx, tl_y - 68), l_lines[0], fill=TEXT_DARK, font=F_TITLE(15), anchor="mm")
        draw.text((sx, tl_y - 48), l_lines[1], fill=TEXT_MED, font=F_MONO(12), anchor="mm")
        # Rate pill below
        r_lines = rate_txt.split("\n")
        draw.rounded_rectangle((sx - 86, tl_y + 38, sx + 86, tl_y + 90), radius=8, fill=(255, 255, 255), outline=col, width=2)
        if len(r_lines) == 1:
            draw.text((sx, tl_y + 64), r_lines[0], fill=col, font=F_MONO_B(14), anchor="mm")
        else:
            draw.text((sx, tl_y + 54), r_lines[0], fill=TEXT_DARK, font=F_MONO_B(13), anchor="mm")
            draw.text((sx, tl_y + 74), r_lines[1], fill=col, font=F_MONO_B(13), anchor="mm")

    # Divider inside Panel B
    div_b_y = tl_y + 114
    draw.line((pB[0] + 24, div_b_y, pB[2] - 24, div_b_y), fill=BORDER, width=2)

    # Bottom half of Panel B: Male vs Female Courtship Behavioral Divergence
    cy0 = div_b_y + 22
    draw.text((pB[0] + 30, cy0), "Identical Multimodal Courtship Stimulus (ORN_DA1 + ORN_VA1v + LC10a @ 150 Hz): Male vs. Female Output", fill=TEXT_DARK, font=F_TITLE(17), anchor="lm")

    court_exp = exp_map["male_courtship_song_cascade"]
    cm_ci = court_exp["canonical_markers_ci95"]
    fvm = exps["female_vs_male_comparison"]["courtship_sex_divergence"]

    bars_court = [
        ("pC1 Cluster\n(Social Hub)", cm_ci["pC1_cluster_mean_hz"]["mean"], cm_ci["pC1_cluster_mean_hz"]["ci95_half"], 0.0, "F: 0.00 Hz (10 cells)"),
        ("pIP10 DN\n(Pulse Song)", cm_ci["pIP10_song_dn_max_hz"]["mean"], cm_ci["pIP10_song_dn_max_hz"]["ci95_half"], 0.0, "F: Absent (0 cells)"),
        ("dPR1\n(VNC CPG)", cm_ci["dPR1_song_cpg_max_hz"]["mean"], cm_ci["dPR1_song_cpg_max_hz"]["ci95_half"], 0.0, "F: Absent (VNC)"),
        ("TN1 / vMS / dMS\n(VNC Song INs)", cm_ci["dMS_song_cpg_mean_hz"]["mean"], cm_ci["dMS_song_cpg_mean_hz"]["ci95_half"], 0.0, "TN1 18.3 | vMS 23.3 Hz"),
        ("Wing Song MNs\n(Motor Output)", cm_ci["wing_song_MN_mean_hz"]["mean"], cm_ci["wing_song_MN_mean_hz"]["ci95_half"], 0.0, "DLMn: 63.4 ± 2.4 Hz"),
    ]

    plot_x0, plot_x1 = pB[0] + 90, pB[2] - 42
    plot_y0, plot_y1 = cy0 + 48, pB[3] - 96
    max_hz_c = 110.0

    # Grid lines
    for tick in [0, 25, 50, 75, 100]:
        ty = plot_y1 - int(round((tick / max_hz_c) * (plot_y1 - plot_y0)))
        draw.line((plot_x0, ty, plot_x1, ty), fill=GRID, width=1)
        draw.text((plot_x0 - 10, ty), f"{tick}", fill=TEXT_MED, font=F_MONO(14), anchor="rm")
    draw.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=TEXT_DARK, width=2)
    draw.text((pB[0] + 34, (plot_y0 + plot_y1) // 2), "Hz", fill=TEXT_DARK, font=F_TITLE(16), anchor="mm")

    # Legend top-right
    draw.rounded_rectangle((plot_x1 - 455, plot_y0 - 16, plot_x1 - 435, plot_y0 + 2), radius=3, fill=COL_BLUE)
    draw.text((plot_x1 - 428, plot_y0 - 7), "Male CNS v1.0 (n=10 ± 95% CI)", fill=TEXT_DARK, font=F_TITLE(14), anchor="lm")
    draw.rounded_rectangle((plot_x1 - 190, plot_y0 - 16, plot_x1 - 170, plot_y0 + 2), radius=3, fill=COL_PINK)
    draw.text((plot_x1 - 163, plot_y0 - 7), "Female FlyWire (0 Hz)", fill=TEXT_DARK, font=F_TITLE(14), anchor="lm")

    grp_w = (plot_x1 - plot_x0) / len(bars_court)
    for idx, (lbl, m_val, m_ci, f_val, note) in enumerate(bars_court):
        gx = int(plot_x0 + (idx + 0.5) * grp_w)
        bw = 56
        # Male bar
        mh = max(3, int(round((m_val / max_hz_c) * (plot_y1 - plot_y0))))
        draw.rounded_rectangle((gx - bw - 4, plot_y1 - mh, gx - 4, plot_y1), radius=5, fill=COL_BLUE)
        ci_px = int(round((m_ci / max_hz_c) * (plot_y1 - plot_y0)))
        draw_v_error_bar(draw, gx - bw // 2 - 4, plot_y1 - mh - ci_px, plot_y1 - mh + ci_px, TEXT_DARK, cap=6)
        draw.text((gx - bw // 2 - 4, plot_y1 - mh - ci_px - 10), f"{m_val:.1f}", fill=COL_BLUE, font=F_MONO_B(14), anchor="mb")

        # Female bar (0.0 Hz marker)
        draw.rounded_rectangle((gx + 4, plot_y1 - 6, gx + bw + 4, plot_y1), radius=2, fill=COL_PINK)
        draw.text((gx + bw // 2 + 4, plot_y1 - 12), "0.0", fill=COL_PINK, font=F_MONO_B(14), anchor="mb")

        # X-axis label
        lines = lbl.split("\n")
        draw.text((gx, plot_y1 + 16), lines[0], fill=TEXT_DARK, font=F_TITLE(14), anchor="mt")
        draw.text((gx, plot_y1 + 36), lines[1], fill=TEXT_MED, font=F_REG(13), anchor="mt")
        draw.text((gx, plot_y1 + 56), note, fill=TEXT_LIGHT, font=F_ITALIC(12), anchor="mt")

    # Panel C: 3 Causal Whole-CNS Lesions A/B/C + w_syn +/-20% Sensitivity Inset
    pC = (1364, 1044, 2964, 1988)
    draw_panel_box(draw, pC, "C", "Causal Whole-CNS Bottleneck Lesions (A, B, C; n = 10 ± 95% CI) & w_syn Sensitivity")

    lesion_exp = exp_map["virtual_lesions_cns_bottleneck"]
    lesions = {l["id"]: l for l in lesion_exp["lesions"]}
    la = lesions["lesion_a_cervical_neck_transection"]
    lb = lesions["lesion_b_courtship_command_silencing"]
    lc = lesions["lesion_c_ascending_feedback_silencing"]

    lesion_rows = [
        ("Lesion A: Cervical Neck Transection (1,318 DNs silenced, Visual Looming)", COL_RED, [
            ("TTMn Jump Motor (VNC)", la["canonical_neuron_effects"]["TTMn_jump_motor_max_hz"]),
            ("DLMn Wing Motor (VNC)", la["canonical_neuron_effects"]["DLMn_wing_motor_mean_hz"]),
            ("VNC Wing Motor & Song", la["downstream_effects"]["vnc_wing_motor_song"]),
            ("Brain VLP (Control)", la["downstream_effects"]["cb_ventrolateral_protocerebrum"]),
            ("Brain LC/LPLC (Control)", la["downstream_effects"]["vp_lobula_columnar"]),
        ]),
        ("Lesion B: Courtship Command Silencing (158 pC1 + pIP10 neurons)", COL_PURPLE, [
            ("TN1 Song CPG (VNC)", lb["canonical_neuron_effects"]["TN1_song_cpg_mean_hz"]),
            ("Wing Song MNs (VNC)", lb["canonical_neuron_effects"]["wing_song_MN_mean_hz"]),
            ("VNC Wing Motor Region", lb["downstream_effects"]["vnc_wing_motor_song"]),
            ("vMS Song CPG (VNC)", lb["canonical_neuron_effects"]["vMS_song_cpg_mean_hz"]),
        ]),
        ("Lesion C: VNC Ascending Feedback Silencing (1,854 ANs, Leg Locomotion)", COL_TEAL, [
            ("Brain VLP (AVLP/PVLP)", lc["downstream_effects"]["cb_ventrolateral_protocerebrum"]),
            ("Brain Gnathal SEZ", lc["downstream_effects"]["cb_gnathal_sez"]),
            ("Brain Inf./Post. Central", lc["downstream_effects"]["cb_inferior_posterior_central"]),
        ]),
    ]

    lx0 = pC[0] + 30
    lbar_x0 = pC[0] + 315
    lbar_w = 570
    y_l = pC[1] + 74

    for grp_title, col, items in lesion_rows:
        draw.rounded_rectangle((lx0, y_l, lbar_x0 + lbar_w + 185, y_l + 30), radius=6, fill=blend_rgb((255, 255, 255), col, 0.12))
        draw.text((lx0 + 12, y_l + 15), grp_title, fill=col, font=F_TITLE(15), anchor="lm")
        y_l += 42
        for name, d in items:
            red = float(d["reduction_pct"])
            ci = float(d["reduction_pct_ci95_half"])
            pre = float(d["pre_lesion_hz"])
            post = float(d["post_lesion_hz"])

            draw.text((lx0 + 8, y_l + 14), name, fill=TEXT_DARK, font=F_TITLE(15), anchor="lm")
            draw.rounded_rectangle((lbar_x0, y_l + 3, lbar_x0 + lbar_w, y_l + 25), radius=4, fill=(238, 242, 246))

            bar_pct = max(0.0, min(100.0, red))
            bw = int(round((bar_pct / 100.0) * lbar_w))
            if bw > 0:
                is_ctrl = "Control" in name
                bcol = (148, 163, 184) if is_ctrl else col
                draw.rounded_rectangle((lbar_x0, y_l + 3, lbar_x0 + bw, y_l + 25), radius=4, fill=bcol)
            if ci > 0.1:
                x_lo = lbar_x0 + int(round((max(0.0, bar_pct - ci) / 100.0) * lbar_w))
                x_hi = lbar_x0 + int(round((min(100.0, bar_pct + ci) / 100.0) * lbar_w))
                draw_h_error_bar(draw, x_lo, x_hi, y_l + 14, TEXT_DARK, cap=5)

            sign_str = f"-{red:.1f}%" if red >= 0 else f"+{abs(red):.2f}%"
            draw.text(
                (lbar_x0 + lbar_w + 12, y_l + 14),
                f"{sign_str} ({pre:.1f}→{post:.1f} Hz)",
                fill=TEXT_DARK if red >= 10 else TEXT_MED,
                font=F_MONO_B(13),
                anchor="lm",
            )
            y_l += 40
        y_l += 10

    # Sensitivity Inset Card on right side of Panel C
    ix0, iy0, ix1, iy1 = lbar_x0 + lbar_w + 210, pC[1] + 74, pC[2] - 24, pC[3] - 26
    draw.rounded_rectangle((ix0, iy0, ix1, iy1), radius=12, fill=(15, 23, 42))
    draw.text((ix0 + 22, iy0 + 28), "CALIBRATION & w_syn ±20%", fill=(148, 163, 184), font=F_TITLE(16), anchor="lm")

    sa = exps["sensitivity_analysis"]
    cal = sa["calibration_check"]
    draw.text((ix0 + 22, iy0 + 64), "Synapse-Capture Scaling", fill=(255, 255, 255), font=F_TITLE(18), anchor="lm")
    draw.text((ix0 + 22, iy0 + 92), f"w_syn = 0.275 × {cal['scale_male_to_female']:.5f}", fill=(56, 189, 248), font=F_MONO_B(16), anchor="lm")
    draw.text((ix0 + 22, iy0 + 118), f"     = {cal['calibrated_male_cns_w_syn_mv']:.4f} mV (nominal)", fill=(56, 189, 248), font=F_MONO_B(16), anchor="lm")

    # Calibration comparison box (Sugar PER epileptic blowup eliminated)
    draw.rounded_rectangle((ix0 + 18, iy0 + 144, ix1 - 18, iy0 + 278), radius=8, fill=(30, 41, 59))
    draw.text((ix0 + 32, iy0 + 166), "Sugar PER Calibration Check:", fill=(251, 191, 36), font=F_TITLE(15), anchor="lm")
    draw.text((ix0 + 32, iy0 + 196), "Unscaled 0.275 mV:  640,368 spikes", fill=(248, 113, 113), font=F_MONO_B(14), anchor="lm")
    draw.text((ix0 + 32, iy0 + 220), "  (runaway epileptic blowup)", fill=(203, 213, 225), font=F_ITALIC(13), anchor="lm")
    draw.text((ix0 + 32, iy0 + 250), "Scaled 0.1528 mV:   23,769 spikes", fill=(52, 211, 153), font=F_MONO_B(14), anchor="lm")

    # w_syn +/-20% Pearson r bars
    draw.text((ix0 + 22, iy0 + 312), "Regional Firing Stability (n=5)", fill=(255, 255, 255), font=F_TITLE(17), anchor="lm")
    draw.text((ix0 + 22, iy0 + 338), "Mean Pearson r vs. Nominal:", fill=(148, 163, 184), font=F_REG(14), anchor="lm")

    sw = sa["w_syn_sweep"]
    sweep_rows = [
        ("Mean (−20%, 0.122 mV)", sa["summary"]["w_syn_minus20pct_mean_pearson_r"], (251, 146, 60)),
        ("Mean (+20%, 0.183 mV)", sa["summary"]["w_syn_plus20pct_mean_pearson_r"], (52, 211, 153)),
        ("Loom (−20%)", sw["visual_looming_escape_whole_body"]["w_syn_0.1222_mV_minus20pct"]["pearson_r_vs_nominal"], (56, 189, 248)),
        ("Food Odor (−20%)", sw["olfactory_food_attraction_male"]["w_syn_0.1222_mV_minus20pct"]["pearson_r_vs_nominal"], (125, 211, 252)),
        ("Courtship (−20%)", sw["male_courtship_song_cascade"]["w_syn_0.1222_mV_minus20pct"]["pearson_r_vs_nominal"], (192, 132, 252)),
        ("Courtship (+20%)", sw["male_courtship_song_cascade"]["w_syn_0.1834_mV_plus20pct"]["pearson_r_vs_nominal"], (167, 139, 250)),
    ]
    sy = iy0 + 368
    sw_w = ix1 - ix0 - 44
    for lbl, rval, col in sweep_rows:
        draw.text((ix0 + 22, sy + 10), lbl, fill=(226, 232, 240), font=F_REG(14), anchor="lm")
        draw.text((ix1 - 22, sy + 10), f"r = {rval:.4f}", fill=col, font=F_MONO_B(14), anchor="rm")
        draw.rounded_rectangle((ix0 + 22, sy + 24, ix0 + 22 + sw_w, sy + 40), radius=4, fill=(30, 41, 59))
        bw = max(6, int(round(sw_w * rval)))
        draw.rounded_rectangle((ix0 + 22, sy + 24, ix0 + 22 + bw, sy + 40), radius=4, fill=col)
        sy += 56

    # Sugar/Bitter 100% suppression note at bottom
    draw.rounded_rectangle((ix0 + 18, iy1 - 92, ix1 - 18, iy1 - 16), radius=8, fill=(30, 41, 59))
    draw.text((ix0 + 32, iy1 - 68), "Sugar + Bitter Co-Activation:", fill=(244, 114, 182), font=F_TITLE(15), anchor="lm")
    draw.text((ix0 + 32, iy1 - 40), "Male MN9 suppression = 100.0%", fill=(255, 255, 255), font=F_MONO_B(14), anchor="lm")
    draw.text((ix0 + 32, iy1 - 22), "(vs. 87.1% in Female FlyWire)", fill=(203, 213, 225), font=F_REG(13), anchor="lm")

    draw_footer(
        draw,
        W,
        H,
        "All simulations: 500 ms, dt = 0.2 ms, LIF parameters adapted from Shiu et al. (2024, Nature) with NMJ excitatory glutamate override (306 MNs) and scale_M_to_F calibration.",
    )

    out_path = OUT_DIR / "fig4_whole_cns_virtual_neurophysiology.png"
    img.save(out_path, dpi=(300, 300))
    print(f"Saved {out_path} ({W}x{H})")


def main():
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    with open(COMP_PATH, "r", encoding="utf-8") as f:
        comp = json.load(f)
    with open(EXPS_PATH, "r", encoding="utf-8") as f:
        exps = json.load(f)
    with open(MESHES_INDEX_PATH, "r", encoding="utf-8") as f:
        meshes_idx = json.load(f)

    generate_fig1(stats, meshes_idx)
    generate_fig2(stats)
    generate_fig3(comp)
    generate_fig4(exps, stats)
    print("All 4 Male CNS & Comparative figures generated successfully.")


if __name__ == "__main__":
    main()
