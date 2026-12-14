"""
Whole-Body Central Nervous System Parcellation & Connectome Analytics for
Janelia FlyEM Male CNS v1.0 (Brain + Cervical Connective + Ventral Nerve Cord).

Parcellates 100% of traced connected CNS neurons into a 2-level hierarchy
(12 Macro-Lobes / 38 Sub-Regions) compatible with `BrainAtlas/atlas_schema.py`,
computes canonical Three.js Dorsal/Head-Up 3D coordinates in micrometers,
neurotransmitter E/I profiles (including excitatory glutamatergic NMJ motor
neurons), full 38x38 connectivity matrices, PageRank, HITS Hub Scores, top 150
inter-regional tracts, and a dedicated Brain <-> VNC Cervical Connective budget.

Usage:
  python -m BrainAtlas.male_cns_parcellation --raw-dir <dir> --output-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc

from .atlas_schema import (
    BrainAtlasManifest,
    BrainRegionSpec,
    CoordinateSystemSpec,
    MacroLobeSpec,
    TractSpec,
)
from .parcellation import (
    LH_PREFIXES,
    MACRO_LOBE_METADATA as BRAIN_MACRO_LOBE_METADATA,
    REGION_METADATA as BRAIN_REGION_METADATA,
    SEZ_PREFIXES,
    SUP_PROTO_PREFIXES,
    VL_PROTO_PREFIXES,
    VP_LOBULA_PREFIXES,
    INF_POST_PREFIXES,
    _compute_convex_volume_um3,
    _hits_hub_score_dense,
    _neuron_level_pagerank,
    _top_counts,
    _weighted_pagerank_dense,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = Path(os.environ.get("MALE_CNS_RAW_DIR", str(REPO_ROOT / "data" / "male_cns")))
DEFAULT_OUTPUT_DIR = Path(os.environ.get("ATLAS_OUTPUT_DIR", str(REPO_ROOT / "data" / "brain_atlas")))

# Janelia FlyEM Male CNS v1.0 isotropic 8 nm voxels -> 0.008 um/voxel
VOXEL_UM = (0.008, 0.008, 0.008)

# Pitch angle (degrees) in the Anatomical Y-Z plane to present Brain Head-Up (+Y/+Z)
# and VNC descending cleanly along -Y / posterior -Z (pure rigid rotation, det = +1).
HEAD_UP_PITCH_DEG = 45.0

# ---------------------------------------------------------------------------
# 2-Level Anatomical Hierarchy: 12 Macro-Lobes (8 Brain + 4 VNC) / 38 Regions
# ---------------------------------------------------------------------------
VNC_MACRO_LOBE_METADATA: List[Dict[str, str]] = [
    {
        "id": "vnc_leg_motor_circuits",
        "name_en": "VNC Leg Motor & Locomotion Circuits",
        "name_pt": "VNC — Circuitos Motores de Pernas e Locomoção",
        "color_hex": "#FB923C",
        "description_pt": (
            "Neuropilos torácicos ventrais (T1 pró-torácico, T2 meso-torácico, T3 meta-torácico) "
            "e interneurônios intersegmentares que geram padrões rítmicos de caminhada (CPGs), "
            "alcance, limpeza (grooming), salto de fuga e estabilização postural das seis pernas."
        ),
        "human_analogy_pt": "Intumescência Cervical e Lombar da Medula Espinhal (CPGs de Marcha e Membros)",
        "human_analogy_en": "Spinal Cord Cervical & Lumbar Enlargements (Limb Motor & Locomotor CPGs)",
    },
    {
        "id": "vnc_wing_flight_circuits",
        "name_en": "VNC Wing, Flight, Haltere & Song Circuits",
        "name_pt": "VNC — Circuitos de Voo, Asas, Halteres e Canto de Corte",
        "color_hex": "#14B8A6",
        "description_pt": (
            "Tectulum dorsal do cordão nervoso ventral: circuitos pré-motores e motores de batimento "
            "e direção de asas, equilíbrio ultrarrápido pelos halteres e pescoço, e o gerador de "
            "padrão do canto de corte masculino (pulsos e senoides via neurônios vMS/dMS/vPR/TN)."
        ),
        "human_analogy_pt": "Circuitos Medulares Torácicos Superiores, Núcleos Vestibuloespinhais e Controle Vocal",
        "human_analogy_en": "Upper Thoracic Spinal Motor Networks, Vestibulospinal Balance & Vocal Pattern Generators",
    },
    {
        "id": "vnc_sensory_ascending",
        "name_en": "VNC Proprioceptive Sensory & Ascending Tracts",
        "name_pt": "VNC — Aferentes Proprioceptivos e Tratos Ascendentes",
        "color_hex": "#F43F5E",
        "description_pt": (
            "Aferentes mecanossensoriais, proprioceptivos (órgãos cordotonais, sensilas campaniformes, "
            "cerdas táteis) e gustativos das pernas, asas e tórax, além dos interneurônios ascendentes "
            "que sobem pelo conectivo cervical informando ao cérebro o estado motor do corpo."
        ),
        "human_analogy_pt": "Corno Dorsal da Medula Espinhal e Tratos Ascendentes (Coluna Dorsal / Espinocerebelar)",
        "human_analogy_en": "Spinal Dorsal Horn & Ascending Proprioceptive Tracts (Dorsal Column / Spinocerebellar)",
    },
    {
        "id": "vnc_abdominal_reproductive",
        "name_en": "VNC Abdominal & Male Reproductive Ganglion",
        "name_pt": "VNC — Gânglio Abdominal e Circuitos Reprodutivos Masculinos",
        "color_hex": "#C026D3",
        "description_pt": (
            "Neuromeros abdominais fundidos (A1–A10) que integram controle visceral, postura abdominal, "
            "respiração e circuitos sexualmente dimórficos masculinos de cópula, flexão abdominal e "
            "transferência espermática."
        ),
        "human_analogy_pt": "Medula Espinhal Sacral e Plexo Autonômico Pélvico (Controle Visceral e Reprodutivo)",
        "human_analogy_en": "Sacral Spinal Cord & Pelvic Autonomic Circuits (Visceral & Reproductive Control)",
    },
]

VNC_REGION_METADATA: List[Dict[str, str]] = [
    # --- 9. VNC Leg Motor & Locomotion Circuits ---
    {
        "id": "vnc_leg_t1_pro",
        "macro_lobe_id": "vnc_leg_motor_circuits",
        "name_en": "T1 Prothoracic Leg Circuit (Front Legs / Grooming)",
        "name_pt": "Circuito de Pernas T1 (Pernas Dianteiras / Limpeza e Alcance)",
        "color_hex": "#FB923C",
        "description_pt": (
            "Circuitos locais e neurônios motores glutamatérgicos excitatórios (NMJ) do neuromero T1 "
            "que controlam as pernas dianteiras para alcance, limpeza da cabeça/olhos e postura. "
            "Nota: neurônios motores glutamatérgicos do VNC são excitatórios na junção neuromuscular."
        ),
        "human_analogy_pt": "Medula Cervical Inferior (C5–T1 — Braços, Mãos e Alcance Fino)",
        "human_analogy_en": "Lower Cervical Spinal Cord (C5–T1 — Forelimb Reaching & Grooming)",
    },
    {
        "id": "vnc_leg_t2_meso",
        "macro_lobe_id": "vnc_leg_motor_circuits",
        "name_en": "T2 Mesothoracic Leg Circuit (Middle Legs / Jump Escape)",
        "name_pt": "Circuito de Pernas T2 (Pernas Médias / Salto de Fuga)",
        "color_hex": "#F97316",
        "description_pt": (
            "Circuitos locais e motores do neuromero T2, incluindo o neurônio motor tergotrocanteriano (TTMn) "
            "acionado pela Fibra Gigante (DNp01) para o salto explosivo de fuga e apoio central na marcha. "
            "Neurônios motores glutamatérgicos atuam de forma excitatória na NMJ."
        ),
        "human_analogy_pt": "Medula Torácica Média e Reflexos Extensores Rápidos de Propulsão",
        "human_analogy_en": "Mid-Thoracic Spinal Cord & Rapid Escape Jump Motor Circuits",
    },
    {
        "id": "vnc_leg_t3_meta",
        "macro_lobe_id": "vnc_leg_motor_circuits",
        "name_en": "T3 Metathoracic Leg Circuit (Hind Legs / Propulsion)",
        "name_pt": "Circuito de Pernas T3 (Pernas Traseiras / Propulsão)",
        "color_hex": "#EA580C",
        "description_pt": (
            "Circuitos locais e neurônios motores do neuromero T3 que geram empuxo propulsivo das "
            "pernas traseiras, limpeza das asas/abdômen e estabilização durante a caminhada e decolagem. "
            "Neurônios motores glutamatérgicos são excitatórios na NMJ."
        ),
        "human_analogy_pt": "Medula Lombar (L2–S1 — Membros Inferiores e Propulsão)",
        "human_analogy_en": "Lumbar Spinal Cord (L2–S1 — Hindlimb Propulsion & Stability)",
    },
    {
        "id": "vnc_leg_interneurons",
        "macro_lobe_id": "vnc_leg_motor_circuits",
        "name_en": "Intersegmental & Bilateral Leg Walking CPG Interneurons",
        "name_pt": "Interneurônios Intersegmentares e Bilaterais de Marcha (CPGs)",
        "color_hex": "#FDBA74",
        "description_pt": (
            "Interneurônios bilaterais e intersegmentares (subclasses BI, II, CI) que coordenam o "
            "ritmo em tripé alternado entre as seis pernas, curvas durante a caminhada e transições "
            "entre marcha, parada e fuga."
        ),
        "human_analogy_pt": "Interneurônios Proprioespinhais e Geradores Centrais de Padrão (CPGs) da Marcha",
        "human_analogy_en": "Propriospinal Interneurons & Bilateral Locomotor Central Pattern Generators",
    },
    # --- 10. VNC Wing, Flight, Haltere & Song Circuits ---
    {
        "id": "vnc_wing_tectulum",
        "macro_lobe_id": "vnc_wing_flight_circuits",
        "name_en": "Wing Tectulum & Flight Steering Premotor Network",
        "name_pt": "Tectulum Alar e Rede Pré-Motora de Direção de Voo",
        "color_hex": "#14B8A6",
        "description_pt": (
            "Rede pré-motora dorsal do mesotórax que traduz comandos visuais descendentes em ajustes "
            "finos de amplitude e ângulo de ataque das asas durante o voo estável e manobras evasivas."
        ),
        "human_analogy_pt": "Circuitos Pré-Motores Torácicos e Tronco Encefálico de Controle Aerodinâmico/Postural",
        "human_analogy_en": "Dorsal Thoracic Premotor Steering & Flight Control Networks",
    },
    {
        "id": "vnc_haltere_neck",
        "macro_lobe_id": "vnc_wing_flight_circuits",
        "name_en": "Haltere & Neck Equilibrium Circuits",
        "name_pt": "Circuitos de Equilíbrio dos Halteres e Pescoço",
        "color_hex": "#2DD4BF",
        "description_pt": (
            "Circuitos sensório-motores ultrarrápidos do pescoço e dos halteres (órgãos giroscópicos "
            "derivados das asas posteriores) que mantêm o olhar estabilizado e corrigem rotações "
            "de rolagem, arfagem e guinada em milissegundos."
        ),
        "human_analogy_pt": "Reflexo Vestíbulo-Cólico e Núcleos Vestibulares de Estabilização da Cabeça",
        "human_analogy_en": "Vestibulocollic Reflex & Gyroscopic Head/Body Stabilization Circuits",
    },
    {
        "id": "vnc_wing_motor_song",
        "macro_lobe_id": "vnc_wing_flight_circuits",
        "name_en": "Wing Motor & Male Courtship Song CPG Circuits",
        "name_pt": "Neurônios Motores de Asa e Circuito do Canto de Corte Masculino",
        "color_hex": "#0D9488",
        "description_pt": (
            "Neurônios motores de potência (DLM/DVM) e direção alar (glutamatérgicos excitatórios na NMJ) "
            "combinados ao circuito sexualmente dimórfico do canto de corte masculino (vMS, dMS, vPR, TN, "
            "dPR), que converte comandos cerebrais P1/pIP10 em vibrações rítmicas de pulso e senoide."
        ),
        "human_analogy_pt": "Motoneurônios Laríngeos/Torácicos e Gerador de Padrão Vocal no Tronco Encefálico",
        "human_analogy_en": "Thoracic Flight Motor Pool & Brainstem/Spinal Vocal Pattern Generator",
    },
    # --- 11. VNC Sensory & Ascending ---
    {
        "id": "vnc_proprio_sensory",
        "macro_lobe_id": "vnc_sensory_ascending",
        "name_en": "VNC Proprioceptive, Tactile & Wing/Leg Sensory Afferents",
        "name_pt": "Aferentes Proprioceptivos, Táteis e Gustativos do VNC",
        "color_hex": "#F43F5E",
        "description_pt": (
            "Milhares de aferentes periféricos vindos das pernas, asas, halteres, tórax e abdômen "
            "(cerdas mecanossensoriais, órgãos cordotonais de ângulo articular, sensilas campaniformes "
            "de carga e receptores de paladar nas patas)."
        ),
        "human_analogy_pt": "Gânglios da Raiz Dorsal (DRG) — Fusos Musculares, Órgãos de Golgi e Tato Corporal",
        "human_analogy_en": "Dorsal Root Ganglia (DRG) — Proprioceptors, Cutaneous Mechanoreceptors & Load Sensors",
    },
    {
        "id": "vnc_ascending_tracts",
        "macro_lobe_id": "vnc_sensory_ascending",
        "name_en": "VNC-to-Brain Ascending Interneuron Tracts (ANs)",
        "name_pt": "Tratos de Interneurônios Ascendentes VNC → Cérebro (ANs)",
        "color_hex": "#E11D48",
        "description_pt": (
            "Mais de 1.800 interneurônios ascendentes cujos axônios atravessam o conectivo cervical "
            "levando cópia eferente motora, velocidade de marcha, estado de voo e sinais sensoriais "
            "corporais de volta ao cérebro central."
        ),
        "human_analogy_pt": "Trato Espinocerebelar e Coluna Dorsal–Lemnisco Medial (Feedback Corpo → Cérebro)",
        "human_analogy_en": "Spinocerebellar & Dorsal Column–Medial Lemniscal Ascending Tracts",
    },
    # --- 12. VNC Abdominal & Reproductive ---
    {
        "id": "vnc_abdominal_ganglion",
        "macro_lobe_id": "vnc_abdominal_reproductive",
        "name_en": "Abdominal Ganglion (Visceral, Motor & Male Reproductive Circuits)",
        "name_pt": "Gânglio Abdominal (Controle Visceral, Motor e Reprodutivo Masculino)",
        "color_hex": "#C026D3",
        "description_pt": (
            "Núcleo posterior dos neuromeros A1–A10 reunindo interneurônios abdominais, neurônios "
            "motores (glutamatérgicos excitatórios na NMJ), eferentes/endócrinos e circuitos masculinos "
            "específicos de flexão abdominal e cópula."
        ),
        "human_analogy_pt": "Medula Espinhal Sacral (S2–S4) e Núcleo de Onuf (Função Visceral e Reprodutiva)",
        "human_analogy_en": "Sacral Spinal Cord (S2–S4) & Autonomic Pelvic Reproductive Circuits",
    },
]

# Build unified 12 Macro-Lobes and 38 Sub-Regions (excluding cb_ascending_interneurons
# which is promoted to vnc_ascending_tracts in the whole-body CNS hierarchy)
MACRO_LOBE_METADATA: List[Dict[str, str]] = list(BRAIN_MACRO_LOBE_METADATA) + VNC_MACRO_LOBE_METADATA
REGION_METADATA: List[Dict[str, str]] = [
    r for r in BRAIN_REGION_METADATA if r["id"] != "cb_ascending_interneurons"
] + VNC_REGION_METADATA

REGION_INDEX_MAP: Dict[str, int] = {r["id"]: i for i, r in enumerate(REGION_METADATA)}
REGION_TO_MACRO: Dict[str, str] = {r["id"]: r["macro_lobe_id"] for r in REGION_METADATA}

VNC_MACRO_IDS = frozenset({m["id"] for m in VNC_MACRO_LOBE_METADATA})
VNC_REGION_IDS = frozenset({r["id"] for r in VNC_REGION_METADATA})

# Dorsal wing/flight/song hemilineages in Drosophila VNC (Truman/Harris nomenclature)
DORSAL_WING_HEMILINEAGES = frozenset({
    "02A", "03B", "06A", "06B", "07B", "08B", "11A", "11B", "12A", "17A", "18B", "19B",
    "00A", "00B",
})

# Canonical 7 neurotransmitter keys for 3D viewer parity
CANONICAL_NT_KEYS = [
    "acetylcholine",
    "glutamate",
    "gaba",
    "dopamine",
    "serotonin",
    "octopamine",
    "unknown",
]


def _normalize_side(soma_side: pd.Series, root_side: pd.Series, x_viewer: np.ndarray) -> np.ndarray:
    """Normalize Male CNS side labels (L/R/M/C) into canonical left/right/center."""
    n = len(soma_side)
    s1 = soma_side.fillna("").astype(str).str.upper().str.strip().to_numpy()
    s2 = root_side.fillna("").astype(str).str.upper().str.strip().to_numpy()
    out = np.full(n, "", dtype=object)

    for arr in (s1, s2):
        rem = out == ""
        out[rem & np.isin(arr, ["L", "LEFT"])] = "left"
        out[rem & np.isin(arr, ["R", "RIGHT"])] = "right"
        out[rem & np.isin(arr, ["M", "MIDLINE", "C", "CENTER"])] = "center"

    rem = out == ""
    if rem.any():
        # Fallback from anatomical X (+X = right, -X = left, near midline = center)
        xv = x_viewer[rem]
        fallback = np.where(np.abs(xv) < 12.0, "center", np.where(xv >= 0.0, "right", "left"))
        out[rem] = fallback
    return out


def _compute_coordinates_and_impute(
    ann: pd.DataFrame,
    pre_node: np.ndarray,
    post_node: np.ndarray,
    w_valid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Extract raw 3D coordinates in um (8 nm isotropic = 0.008 um/voxel) from
    somaLocation -> tosomaLocation -> 2-pass synapse-weighted connectome neighbor
    arbor centroid -> median fallback so 100% of neurons have valid 3D coordinates.

    Then apply exact rigid transformation to Three.js Dorsal/Head-Up space:
      1. Center raw um around bounding-box midpoint
      2. Invert axes into anatomical right-handed frame:
           x' = -(x_raw - cx)   (+X = Right, -X = Left)
           y' = -(y_raw - cy)   (+Y = Dorsal, -Y = Ventral)
           z' = -(z_raw - cz)   (+Z = Anterior, -Z = Posterior)
      3. Pitch +45 deg in (y', z') so Brain is Head-Up (+Y/+Z) and VNC descends
         cleanly downward (-Y) and posterior (-Z), preserving all distances/volumes.
    """
    n = len(ann)
    vx, vy, vz = VOXEL_UM
    raw_um = np.full((n, 3), np.nan, dtype=np.float64)
    coord_source = np.full(n, "missing", dtype=object)

    has_soma = ann["somaLocation"].notna().to_numpy()
    if has_soma.any():
        pts = np.vstack(ann.loc[has_soma, "somaLocation"].values).astype(np.float64)
        raw_um[has_soma, 0] = pts[:, 0] * vx
        raw_um[has_soma, 1] = pts[:, 1] * vy
        raw_um[has_soma, 2] = pts[:, 2] * vz
        coord_source[has_soma] = "somaLocation"

    has_tosoma_only = (~has_soma) & ann["tosomaLocation"].notna().to_numpy()
    if has_tosoma_only.any():
        pts = np.vstack(ann.loc[has_tosoma_only, "tosomaLocation"].values).astype(np.float64)
        raw_um[has_tosoma_only, 0] = pts[:, 0] * vx
        raw_um[has_tosoma_only, 1] = pts[:, 1] * vy
        raw_um[has_tosoma_only, 2] = pts[:, 2] * vz
        coord_source[has_tosoma_only] = "tosomaLocation"

    n_soma = int(has_soma.sum())
    n_tosoma = int(has_tosoma_only.sum())

    # Pass 1 & Pass 2: synapse-weighted neighbor centroid for missing coordinates
    # (primarily peripheral sensory afferents whose somata lie outside the CNS)
    w_f = w_valid.astype(np.float64)
    n_imputed_pass1 = 0
    n_imputed_pass2 = 0
    for pass_idx in range(2):
        known = np.isfinite(raw_um[:, 0])
        missing = ~known
        if not missing.any():
            break

        # Accumulate weighted coordinates from both incoming (pre->post) and outgoing (post->pre) partners
        sum_w = np.zeros(n, dtype=np.float64)
        sum_x = np.zeros(n, dtype=np.float64)
        sum_y = np.zeros(n, dtype=np.float64)
        sum_z = np.zeros(n, dtype=np.float64)

        # Edges where pre is known and post is missing
        m1 = known[pre_node] & missing[post_node]
        if m1.any():
            p_dst = post_node[m1]
            p_src = pre_node[m1]
            ww = w_f[m1]
            sum_w += np.bincount(p_dst, weights=ww, minlength=n)
            sum_x += np.bincount(p_dst, weights=ww * raw_um[p_src, 0], minlength=n)
            sum_y += np.bincount(p_dst, weights=ww * raw_um[p_src, 1], minlength=n)
            sum_z += np.bincount(p_dst, weights=ww * raw_um[p_src, 2], minlength=n)

        # Edges where post is known and pre is missing
        m2 = known[post_node] & missing[pre_node]
        if m2.any():
            p_dst = pre_node[m2]
            p_src = post_node[m2]
            ww = w_f[m2]
            sum_w += np.bincount(p_dst, weights=ww, minlength=n)
            sum_x += np.bincount(p_dst, weights=ww * raw_um[p_src, 0], minlength=n)
            sum_y += np.bincount(p_dst, weights=ww * raw_um[p_src, 1], minlength=n)
            sum_z += np.bincount(p_dst, weights=ww * raw_um[p_src, 2], minlength=n)

        fillable = missing & (sum_w > 0.0)
        if fillable.any():
            raw_um[fillable, 0] = sum_x[fillable] / sum_w[fillable]
            raw_um[fillable, 1] = sum_y[fillable] / sum_w[fillable]
            raw_um[fillable, 2] = sum_z[fillable] / sum_w[fillable]
            coord_source[fillable] = f"synapse_neighbor_pass{pass_idx + 1}"
            if pass_idx == 0:
                n_imputed_pass1 = int(fillable.sum())
            else:
                n_imputed_pass2 = int(fillable.sum())

    # Final fallback for any still-missing isolated neurons (superclass median -> global median)
    still_missing = ~np.isfinite(raw_um[:, 0])
    n_fallback = int(still_missing.sum())
    if n_fallback > 0:
        global_med = np.nanmedian(raw_um, axis=0)
        sc_arr = ann["superclass"].fillna("unknown").astype(str).to_numpy()
        for idx in np.where(still_missing)[0]:
            sc_val = sc_arr[idx]
            cand = raw_um[(sc_arr == sc_val) & np.isfinite(raw_um[:, 0])]
            raw_um[idx] = np.median(cand, axis=0) if len(cand) > 0 else global_med
            coord_source[idx] = "superclass_median_fallback"

    assert np.isfinite(raw_um).all(), "Non-finite 3D coordinates remain after imputation!"

    raw_min = raw_um.min(axis=0)
    raw_max = raw_um.max(axis=0)
    origin_raw = 0.5 * (raw_min + raw_max)

    # Anatomical centered frame (+X Right, +Y Dorsal, +Z Anterior)
    # In Male CNS raw voxels: Left = high X, Right = low X; Dorsal = low Y, Ventral = high Y;
    # Anterior (Brain) = low Z, Posterior (VNC) = high Z.
    xp = -(raw_um[:, 0] - origin_raw[0])
    yp = -(raw_um[:, 1] - origin_raw[1])
    zp = -(raw_um[:, 2] - origin_raw[2])

    # Rigid pitch rotation (+45 deg in Y-Z plane) so Brain sits Head-Up (+Y/+Z)
    # and VNC descends cleanly along -Y / posterior -Z
    theta = math.radians(HEAD_UP_PITCH_DEG)
    ct, st = math.cos(theta), math.sin(theta)
    vx_arr = xp
    vy_arr = yp * ct + zp * st
    vz_arr = -yp * st + zp * ct

    viewer_um = np.column_stack([vx_arr, vy_arr, vz_arr]).astype(np.float64)
    # Re-center viewer coordinates cleanly around bounding-box midpoint
    vmin = viewer_um.min(axis=0)
    vmax = viewer_um.max(axis=0)
    viewer_um -= 0.5 * (vmin + vmax)

    coord_meta = {
        "n_somaLocation": n_soma,
        "n_tosomaLocation": n_tosoma,
        "n_imputed_synapse_pass1": n_imputed_pass1,
        "n_imputed_synapse_pass2": n_imputed_pass2,
        "n_fallback_median": n_fallback,
        "raw_min_um": [round(float(v), 3) for v in raw_min],
        "raw_max_um": [round(float(v), 3) for v in raw_max],
        "origin_raw_um": [round(float(v), 3) for v in origin_raw],
        "raw_dimensions_um": [round(float(v), 3) for v in (raw_max - raw_min)],
        "coord_source_array": coord_source,
    }
    return raw_um, viewer_um, coord_meta


def assign_male_cns_regions(
    df: pd.DataFrame,
    raw_um: np.ndarray,
    viewer_um: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministically parcellate 100% of traced Male CNS neurons (0 unassigned)
    into the 12 Macro-Lobes / 38 Sub-Regions hierarchy.
    """
    n = len(df)
    sc = df["superclass"].fillna("").astype(str).to_numpy()
    cc = df["class"].fillna("").astype(str).to_numpy()
    subc = df["subclass"].fillna("").astype(str).to_numpy()
    ct = df["type"].fillna("").astype(str)
    fw_ct = df["flywireType"].fillna("").astype(str)
    neuromere = df["somaNeuromere"].fillna("").astype(str).to_numpy()
    entry_nerve = df["entryNerve"].fillna("").astype(str).to_numpy()
    exit_nerve = df["exitNerve"].fillna("").astype(str).to_numpy()
    truman_hl = df["trumanHl"].fillna("").astype(str).str.split("_").str[0].to_numpy()

    # Extract alphabetic prefix from type (fallback to flywireType)
    eff_type = ct.where(ct != "", fw_ct)
    prefix = eff_type.str.extract(r"^([A-Za-z]+)", expand=False).fillna("").to_numpy()
    type_arr = eff_type.to_numpy()

    x_raw = raw_um[:, 0]
    y_raw = raw_um[:, 1]
    z_raw = raw_um[:, 2]

    # Midline X of brain for spatial fallback
    cx_mask = cc == "CX"
    x_mid_raw = float(np.median(x_raw[cx_mask])) if cx_mask.any() else float(np.median(x_raw))

    region_ids = np.full(n, "", dtype=object)

    # =========================================================================
    # A. VNC MACRO-LOBES (9–12)
    # =========================================================================
    # 11b. VNC -> Brain Ascending Interneuron Tracts
    m_asc = np.isin(sc, ["ascending_neuron", "efferent_ascending"])
    region_ids[m_asc] = "vnc_ascending_tracts"

    # 11a. VNC Proprioceptive / Tactile / Wing / Leg Sensory Afferents
    m_vnc_sens = np.isin(sc, ["vnc_sensory", "vnc_sensory_tbc"])
    region_ids[m_vnc_sens] = "vnc_proprio_sensory"

    # 12. Abdominal Ganglion (A1-A10 neuromeres, abdominal motor/efferent/endocrine/intrinsic)
    abd_neuromeres = {"A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10"}
    abd_nerves = {"AbN1", "AbN2", "AbN3", "AbN4", "AbNT"}
    is_vnc_core = np.isin(sc, ["vnc_intrinsic", "vnc_motor", "vnc_efferent", "vnc_endocrine", "vnc_tbc"])
    m_abd = is_vnc_core & (
        np.isin(neuromere, list(abd_neuromeres))
        | np.isin(subc, ["ad", "abdomen"])
        | np.isin(exit_nerve, list(abd_nerves))
        | np.isin(entry_nerve, list(abd_nerves))
    )
    region_ids[m_abd & (region_ids == "")] = "vnc_abdominal_ganglion"

    # 10c. Wing Motor & Male Courtship Song CPG (wm motor + song neurons vMS/dMS/vPR/dPR/TN)
    song_prefixes = {"vMS", "dMS", "vPR", "dPR", "TN"}
    m_wing_motor_song = is_vnc_core & (region_ids == "") & (
        ((sc == "vnc_motor") & (subc == "wm"))
        | np.isin(prefix, list(song_prefixes))
        | np.isin(exit_nerve, ["ADMN", "PDMN", "PDMNa", "PDMNp", "ADMN,MesoAN", "ADMN,DMetaN"])
    )
    region_ids[m_wing_motor_song] = "vnc_wing_motor_song"

    # 10b. Haltere & Neck Equilibrium Circuits (hm/nm motor + haltere/neck nerves/subclasses)
    m_haltere_neck = is_vnc_core & (region_ids == "") & (
        ((sc == "vnc_motor") & np.isin(subc, ["hm", "nm"]))
        | np.isin(subc, ["haltere", "neck"])
        | np.isin(exit_nerve, ["DMetaN", "CvN", "PrN"])
        | np.isin(entry_nerve, ["DMetaN", "CvN", "PrN"])
    )
    region_ids[m_haltere_neck] = "vnc_haltere_neck"

    # 9a/9b/9c. Explicit Leg Motor Neurons (fl -> T1, ml -> T2, hl -> T3)
    region_ids[(sc == "vnc_motor") & (region_ids == "") & (subc == "fl")] = "vnc_leg_t1_pro"
    region_ids[(sc == "vnc_motor") & (region_ids == "") & (subc == "ml")] = "vnc_leg_t2_meso"
    region_ids[(sc == "vnc_motor") & (region_ids == "") & (subc == "hl")] = "vnc_leg_t3_meta"

    # 10a. Wing Tectulum & Flight Steering Premotor Network
    # Dorsal thoracic interneurons in wing/flight hemilineages or dorsal T2 tectulum (low raw y_um)
    m_vnc_rem = is_vnc_core & (region_ids == "")
    # Compute dorsal threshold in thoracic VNC (lower y_raw = more dorsal)
    thoracic_y = y_raw[is_vnc_core & np.isin(neuromere, ["T1", "T2", "T3"])]
    dorsal_y_thresh = float(np.percentile(thoracic_y, 28.0)) if len(thoracic_y) > 0 else 430.0

    m_wing_tect = m_vnc_rem & (
        np.isin(truman_hl, list(DORSAL_WING_HEMILINEAGES))
        | ((neuromere == "T2") & (y_raw < dorsal_y_thresh) & (~np.isin(subc, ["fl", "ml", "hl"])))
    )
    # Split dorsal T3 haltere-zone premotor to haltere_neck if in T3 and dorsal
    m_haltere_pre = m_wing_tect & (neuromere == "T3") & (y_raw < dorsal_y_thresh)
    region_ids[m_haltere_pre] = "vnc_haltere_neck"
    region_ids[m_wing_tect & (region_ids == "")] = "vnc_wing_tectulum"

    # 9d. Intersegmental & Bilateral Leg Walking CPG Interneurons (BI, II, CI subclasses)
    m_vnc_rem = is_vnc_core & (region_ids == "")
    m_leg_cpg = m_vnc_rem & np.isin(subc, ["BI", "II", "CI", "BA", "IA"])
    region_ids[m_leg_cpg] = "vnc_leg_interneurons"

    # 9a/9b/9c. Segmental T1 / T2 / T3 Leg Circuits (restricted interneurons + remaining thoracic motors)
    m_vnc_rem = is_vnc_core & (region_ids == "")
    region_ids[m_vnc_rem & (neuromere == "T1")] = "vnc_leg_t1_pro"
    region_ids[m_vnc_rem & (neuromere == "T2")] = "vnc_leg_t2_meso"
    region_ids[m_vnc_rem & (neuromere == "T3")] = "vnc_leg_t3_meta"

    # Any remaining VNC core without somaNeuromere: assign by Z position along VNC
    m_vnc_rem = is_vnc_core & (region_ids == "")
    if m_vnc_rem.any():
        region_ids[m_vnc_rem & (z_raw < 680.0)] = "vnc_leg_t1_pro"
        region_ids[m_vnc_rem & (z_raw >= 680.0) & (z_raw < 860.0)] = "vnc_leg_t2_meso"
        region_ids[m_vnc_rem & (z_raw >= 860.0) & (z_raw < 995.0)] = "vnc_leg_t3_meta"
        region_ids[m_vnc_rem & (z_raw >= 995.0)] = "vnc_abdominal_ganglion"

    # =========================================================================
    # B. BRAIN MACRO-LOBES (1–8) — Matching Female FlyWire v783 Taxonomy
    # =========================================================================
    # 1. Optic Lobe
    m_ol_sens = (sc == "ol_sensory") | ((sc == "cb_sensory") & (cc == "visual"))
    region_ids[(region_ids == "") & m_ol_sens] = "ol_visual_sensory"

    m_ol = (region_ids == "") & (sc == "ol_intrinsic")
    is_t4 = np.char.startswith(type_arr.astype(str), "T4")
    is_t5 = np.char.startswith(type_arr.astype(str), "T5")
    is_t123 = np.isin(type_arr, ["T1", "T2", "T2a", "T3"])
    region_ids[m_ol & np.isin(prefix, ["L", "C", "Lawf", "Lai", "Lamina"])] = "ol_lamina"
    region_ids[m_ol & (region_ids == "") & np.isin(prefix, ["Mi", "Dm", "Pm", "Cm", "Mti", "Me"])] = "ol_medulla_intrinsic"
    region_ids[m_ol & (region_ids == "") & (np.isin(prefix, ["Tm", "TmY", "MeLo", "MeVPMe"]) | is_t123)] = "ol_medulla_lobula"
    region_ids[m_ol & (region_ids == "") & is_t4] = "ol_medulla_lobula_plate"
    region_ids[m_ol & (region_ids == "") & (is_t5 | np.isin(prefix, ["Li", "LPi", "Y", "Tlp", "LOLP", "LC", "Lo"]) | (cc == "ol_bilateral"))] = "ol_lobula_complex"
    # Remaining ol_intrinsic -> ol_lobula_complex
    region_ids[m_ol & (region_ids == "")] = "ol_lobula_complex"

    # 2. Visual Projection & Centrifugal
    m_vp = (region_ids == "") & np.isin(sc, ["visual_projection", "visual_projection_tbc"])
    is_vp_lobula = np.isin(prefix, list(VP_LOBULA_PREFIXES))
    region_ids[m_vp & is_vp_lobula] = "vp_lobula_columnar"
    region_ids[m_vp & ~is_vp_lobula] = "vp_medulla_anterior_optic"
    region_ids[(region_ids == "") & (sc == "visual_centrifugal")] = "vc_visual_centrifugal"

    # 3. Mushroom Body
    region_ids[(region_ids == "") & (cc == "Kenyon_Cell")] = "mb_kenyon_cells"
    region_ids[(region_ids == "") & (cc == "MBON")] = "mb_output_neurons"
    region_ids[(region_ids == "") & np.isin(cc, ["DAN", "MBIN"])] = "mb_dopaminergic_modulatory"

    # 4. Central Complex
    m_cx = (region_ids == "") & (cc == "CX")
    is_tubu = np.char.startswith(type_arr.astype(str), "TuBu")
    region_ids[(region_ids == "") & is_tubu] = "cx_anterior_visual_tubu"
    col_prefixes = {"EPG", "PEG", "PEN", "PFL", "PFN", "PFR", "hDelta", "vDelta", "FC", "FR", "FS", "EL"}
    m_cx = (region_ids == "") & (cc == "CX")
    region_ids[m_cx & (np.isin(prefix, list(col_prefixes)) | (subc == "columnar"))] = "cx_columnar_compass"
    region_ids[m_cx & (region_ids == "")] = "cx_ring_tangential"

    # 5. Olfactory & Chemosensory
    m_cb_sens = (region_ids == "") & np.isin(sc, ["cb_sensory", "cb_sensory_tbc", "sensory_descending"])
    region_ids[m_cb_sens & np.isin(cc, ["olfactory", "hygrosensory", "thermosensory"])] = "olf_sensory_receptors"
    region_ids[m_cb_sens & np.isin(cc, ["gustatory", "chemosensory"])] = "chemo_gustatory_sensory"
    region_ids[(region_ids == "") & np.isin(cc, ["ALPN", "ALLN", "ALIN", "ALON", "TPN"])] = "olf_antennal_lobe"
    region_ids[(region_ids == "") & (np.isin(cc, ["LHLN", "LHCENT"]) | np.isin(prefix, list(LH_PREFIXES)))] = "olf_lateral_horn"

    # 6. Mechanosensory, Auditory & Body Ascending Sensory
    region_ids[(region_ids == "") & np.isin(sc, ["sensory_ascending", "sensory_ascending_tbc"])] = "sens_ascending_body"
    region_ids[(region_ids == "") & np.isin(sc, ["cb_sensory", "cb_sensory_tbc", "sensory_descending"])] = "sens_mechano_auditory"

    # 8. Motor, Descending & Endocrine Output (Brain)
    region_ids[(region_ids == "") & np.isin(sc, ["descending_neuron", "efferent_descending"])] = "out_descending"
    region_ids[(region_ids == "") & np.isin(sc, ["cb_motor", "cb_efferent"])] = "out_motor"
    region_ids[(region_ids == "") & np.isin(sc, ["cb_endocrine", "ENS"])] = "out_endocrine"

    # 7. Central Integrative Protocerebrum & SEZ
    m_rem = region_ids == ""
    # Route any remaining VNC-located unassigned neurons (e.g., NaN superclass with high Z)
    m_rem_vnc = m_rem & (z_raw > 480.0)
    if m_rem_vnc.any():
        region_ids[m_rem_vnc & (z_raw < 680.0)] = "vnc_leg_t1_pro"
        region_ids[m_rem_vnc & (z_raw >= 680.0) & (z_raw < 860.0)] = "vnc_leg_t2_meso"
        region_ids[m_rem_vnc & (z_raw >= 860.0) & (z_raw < 995.0)] = "vnc_leg_t3_meta"
        region_ids[m_rem_vnc & (z_raw >= 995.0)] = "vnc_abdominal_ganglion"

    m_rem = region_ids == ""
    region_ids[m_rem & (np.isin(prefix, list(SEZ_PREFIXES)) | (cc == "SEZPN") | np.isin(neuromere, ["LB", "MX", "MD"]))] = "cb_gnathal_sez"
    m_rem = region_ids == ""
    region_ids[m_rem & np.isin(prefix, list(SUP_PROTO_PREFIXES))] = "cb_superior_protocerebrum"
    m_rem = region_ids == ""
    region_ids[m_rem & np.isin(prefix, list(VL_PROTO_PREFIXES))] = "cb_ventrolateral_protocerebrum"
    m_rem = region_ids == ""
    region_ids[m_rem & (np.isin(prefix, list(INF_POST_PREFIXES)) | (cc == "mAL"))] = "cb_inferior_posterior_central"

    # Spatial parcellation of remaining central brain neurons using raw Brain Y and distance from midline
    m_rem = region_ids == ""
    if m_rem.any():
        dist_mid = np.abs(x_raw - x_mid_raw)
        # In Male CNS raw um: dorsal KC/CX ~90-180, mid central ~180-290, ventral SEZ/GNG >= 295
        region_ids[m_rem & (y_raw >= 295.0)] = "cb_gnathal_sez"
        region_ids[m_rem & (y_raw < 185.0)] = "cb_superior_protocerebrum"
        region_ids[m_rem & (y_raw >= 185.0) & (y_raw < 295.0) & (dist_mid >= 68.0)] = "cb_ventrolateral_protocerebrum"
        region_ids[m_rem & (y_raw >= 185.0) & (y_raw < 295.0) & (dist_mid < 68.0)] = "cb_inferior_posterior_central"

    unassigned = int((region_ids == "").sum())
    if unassigned != 0:
        raise RuntimeError(f"Male CNS parcellation failed: {unassigned} neurons remain unassigned!")

    macro_lobes = np.array([REGION_TO_MACRO[r] for r in region_ids], dtype=object)
    return region_ids, macro_lobes


def run_male_cns_parcellation(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> BrainAtlasManifest:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    ann_path = raw_dir / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    nt_path = raw_dir / "body-neurotransmitters-male-cns-v1.0.feather"
    wt_path = raw_dir / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"
    dnan_path = raw_dir / "dnan_cluster_function_20260509.csv"
    roi_cap_path = raw_dir / "male-cns-v1.0-traced-synapse-capture-by-roi.csv"

    print(f"[MaleCNS] Loading annotations: {ann_path}")
    ann_raw = ipc.open_file(str(ann_path)).read_all().to_pandas()
    raw_annotation_rows = len(ann_raw)

    print(f"[MaleCNS] Loading traced connectome weights: {wt_path}")
    wt = ipc.open_file(str(wt_path)).read_all().to_pandas()
    total_edges_raw = len(wt)
    total_synapses_raw = int(wt["weight"].sum())
    print(f"[MaleCNS] Loaded {total_edges_raw:,} edges ({total_synapses_raw:,} synapses).")

    # Filter to traced connected CNS neurons present in connectome-weights
    pre_ids = wt["body_pre"].to_numpy(dtype=np.int64)
    post_ids = wt["body_post"].to_numpy(dtype=np.int64)
    syn_w = wt["weight"].to_numpy(dtype=np.int64)
    traced_bodies = np.unique(np.concatenate([pre_ids, post_ids]))

    ann = ann_raw[ann_raw["bodyId"].isin(traced_bodies)].copy().reset_index(drop=True)
    n_neurons = len(ann)
    print(
        f"[MaleCNS] Filtered {raw_annotation_rows:,} raw bodies -> {n_neurons:,} traced connected CNS neurons "
        f"(unique bodies in connectome: {len(traced_bodies):,})."
    )

    # Map bodyId -> row index [0..n_neurons-1] via fast sorted searchsorted
    body_ids = ann["bodyId"].to_numpy(dtype=np.int64)
    sort_order = np.argsort(body_ids)
    sorted_bodies = body_ids[sort_order]

    pre_pos = np.searchsorted(sorted_bodies, pre_ids)
    post_pos = np.searchsorted(sorted_bodies, post_ids)
    pre_valid = (pre_pos < n_neurons) & (sorted_bodies[np.minimum(pre_pos, n_neurons - 1)] == pre_ids)
    post_valid = (post_pos < n_neurons) & (sorted_bodies[np.minimum(post_pos, n_neurons - 1)] == post_ids)
    both_valid = pre_valid & post_valid

    pre_node = sort_order[pre_pos[both_valid]]
    post_node = sort_order[post_pos[both_valid]]
    w_valid = syn_w[both_valid]
    mapped_edges = int(both_valid.sum())
    mapped_synapses = int(w_valid.sum())
    print(f"[MaleCNS] Mapped edges: {mapped_edges:,}/{total_edges_raw:,} ({mapped_edges / total_edges_raw * 100:.4f}%)")

    # Join neurotransmitter predictions
    print(f"[MaleCNS] Loading neurotransmitters: {nt_path}")
    nt_df = ipc.open_file(str(nt_path)).read_all().to_pandas()[
        ["body", "consensus_nt", "predicted_nt", "predicted_nt_confidence"]
    ]
    nt_df = nt_df.drop_duplicates(subset=["body"])
    ann = ann.merge(nt_df, left_on="bodyId", right_on="body", how="left")
    raw_nt = (
        ann["consensus_nt"]
        .fillna(ann["predicted_nt"])
        .fillna("unknown")
        .astype(str)
        .str.lower()
        .str.strip()
    )
    ann["raw_nt"] = raw_nt
    # Map canonical 7 NT keys for viewer compatibility
    ann["top_nt"] = raw_nt.where(raw_nt.isin(CANONICAL_NT_KEYS), "unknown")

    # Compute 3D coordinates (raw um + canonical Three.js Dorsal/Head-Up um) & impute missing
    print("[MaleCNS] Transforming 8 nm voxel coords -> Dorsal/Head-Up um & imputing missing sensory coords ...")
    raw_um, viewer_um, coord_meta = _compute_coordinates_and_impute(ann, pre_node, post_node, w_valid)
    ann["x_raw_um"] = raw_um[:, 0].astype(np.float32)
    ann["y_raw_um"] = raw_um[:, 1].astype(np.float32)
    ann["z_raw_um"] = raw_um[:, 2].astype(np.float32)
    ann["x_um"] = viewer_um[:, 0].astype(np.float32)
    ann["y_um"] = viewer_um[:, 1].astype(np.float32)
    ann["z_um"] = viewer_um[:, 2].astype(np.float32)
    ann["coord_source"] = coord_meta["coord_source_array"]

    # Normalize hemisphere side
    ann["side"] = _normalize_side(ann["somaSide"], ann["rootSide"], viewer_um[:, 0])

    # Assign 12 Macro-Lobes / 38 Sub-Regions
    print("[MaleCNS] Parcellating 100% of traced neurons into 12 Macro-Lobes / 38 Sub-Regions ...")
    region_ids, macro_lobes = assign_male_cns_regions(ann, raw_um, viewer_um)
    ann["region_id"] = region_ids
    ann["macro_lobe"] = macro_lobes
    ann["region_idx"] = np.array([REGION_INDEX_MAP[r] for r in region_ids], dtype=np.int32)

    # Verify anatomical orientation empirically
    ol_l_x = float(ann.loc[(ann["macro_lobe"] == "optic_lobe") & (ann["side"] == "left"), "x_um"].mean())
    ol_r_x = float(ann.loc[(ann["macro_lobe"] == "optic_lobe") & (ann["side"] == "right"), "x_um"].mean())
    cx_y = float(ann.loc[ann["macro_lobe"] == "central_complex", "y_um"].mean())
    abd_y = float(ann.loc[ann["region_id"] == "vnc_abdominal_ganglion", "y_um"].mean())
    brain_z = float(ann.loc[~ann["macro_lobe"].isin(VNC_MACRO_IDS), "z_um"].mean())
    vnc_z = float(ann.loc[ann["macro_lobe"].isin(VNC_MACRO_IDS), "z_um"].mean())
    print(
        f"[MaleCNS] Orientation verification (Viewer um): "
        f"OL_L.x={ol_l_x:+.1f}, OL_R.x={ol_r_x:+.1f} | "
        f"CX.y={cx_y:+.1f}, Abd.y={abd_y:+.1f} | "
        f"Brain.z={brain_z:+.1f}, VNC.z={vnc_z:+.1f}"
    )
    assert ol_r_x > 0.0 > ol_l_x, f"Expected OL_R.x > 0 > OL_L.x, got {ol_r_x}, {ol_l_x}"
    assert cx_y > 0.0 > abd_y, f"Expected CX.y > 0 > Abd.y, got {cx_y}, {abd_y}"
    assert brain_z > vnc_z, f"Expected Brain.z > VNC.z, got {brain_z}, {vnc_z}"

    # Determine per-neuron synaptic sign (E/I polarity):
    # ACh = +1; GABA = -1; Glutamate = +1 for motor neurons (excitatory NMJ!), -1 for central/VNC interneurons (GluCla)
    is_motor = ann["superclass"].isin(["vnc_motor", "cb_motor"]).to_numpy()
    nt_arr = ann["top_nt"].to_numpy()
    node_sign = np.zeros(n_neurons, dtype=np.int8)
    node_sign[nt_arr == "acetylcholine"] = 1
    node_sign[nt_arr == "gaba"] = -1
    node_sign[(nt_arr == "glutamate") & is_motor] = 1
    node_sign[(nt_arr == "glutamate") & (~is_motor)] = -1
    ann["nt_sign"] = node_sign

    # Edge polarity from presynaptic neuron sign
    exc_valid = node_sign[pre_node]
    sw_valid = w_valid * exc_valid.astype(np.int64)

    # Neuron-level degrees, strengths, and PageRank
    in_degree = np.bincount(post_node, minlength=n_neurons)
    out_degree = np.bincount(pre_node, minlength=n_neurons)
    in_synapses = np.bincount(post_node, weights=w_valid, minlength=n_neurons).astype(np.int64)
    out_synapses = np.bincount(pre_node, weights=w_valid, minlength=n_neurons).astype(np.int64)

    print(f"[MaleCNS] Computing full-connectome neuron-level PageRank ({n_neurons:,} nodes) ...")
    neuron_pr = _neuron_level_pagerank(n_neurons, pre_node, post_node, w_valid, damping=0.85, iters=30)

    ann["in_degree"] = in_degree.astype(np.int32)
    ann["out_degree"] = out_degree.astype(np.int32)
    ann["in_synapses"] = in_synapses
    ann["out_synapses"] = out_synapses
    ann["pagerank"] = neuron_pr.astype(np.float64)

    # Region-to-Region 38x38 Connectivity Matrices
    n_reg = len(REGION_METADATA)
    node_reg = ann["region_idx"].to_numpy(dtype=np.int32)
    pre_reg = node_reg[pre_node]
    post_reg = node_reg[post_node]
    pair_idx = pre_reg * n_reg + post_reg

    mat_syn = np.bincount(pair_idx, weights=w_valid, minlength=n_reg * n_reg).reshape(n_reg, n_reg).astype(np.int64)
    mat_edges = np.bincount(pair_idx, minlength=n_reg * n_reg).reshape(n_reg, n_reg).astype(np.int64)
    mat_exc_syn = (
        np.bincount(pair_idx, weights=np.where(exc_valid > 0, w_valid, 0), minlength=n_reg * n_reg)
        .reshape(n_reg, n_reg)
        .astype(np.int64)
    )
    mat_inh_syn = (
        np.bincount(pair_idx, weights=np.where(exc_valid < 0, w_valid, 0), minlength=n_reg * n_reg)
        .reshape(n_reg, n_reg)
        .astype(np.int64)
    )
    mat_net_signed = (
        np.bincount(pair_idx, weights=sw_valid, minlength=n_reg * n_reg).reshape(n_reg, n_reg).astype(np.int64)
    )

    assert int(mat_syn.sum()) == mapped_synapses
    assert int(mat_edges.sum()) == mapped_edges

    reg_pr = _weighted_pagerank_dense(mat_syn, damping=0.85, iters=100)
    reg_hub = _hits_hub_score_dense(mat_syn, iters=100)

    # Build BrainRegionSpec list
    print("[MaleCNS] Computing per-region geometry, NT profiles & graph stats ...")
    regions_out: List[BrainRegionSpec] = []
    region_centroids_um: Dict[str, List[float]] = {}

    for r_idx, rmeta in enumerate(REGION_METADATA):
        rid = rmeta["id"]
        mask = node_reg == r_idx
        sub = ann.loc[mask]
        cnt = int(mask.sum())
        if cnt == 0:
            raise ValueError(f"Region '{rid}' has 0 neurons! Check parcellation rules.")

        pts = sub[["x_um", "y_um", "z_um"]].to_numpy(dtype=np.float64)
        pts_raw = sub[["x_raw_um", "y_raw_um", "z_raw_um"]].to_numpy(dtype=np.float64)

        centroid = [round(float(v), 3) for v in pts.mean(axis=0)]
        centroid_raw = [round(float(v), 3) for v in pts_raw.mean(axis=0)]
        bbox_min = [round(float(v), 3) for v in pts.min(axis=0)]
        bbox_max = [round(float(v), 3) for v in pts.max(axis=0)]
        conv_vol = round(_compute_convex_volume_um3(pts), 2)
        region_centroids_um[rid] = centroid

        sc_vc = sub["side"].value_counts().to_dict()
        side_counts = {
            "left": int(sc_vc.get("left", 0)),
            "right": int(sc_vc.get("right", 0)),
            "center": int(sc_vc.get("center", 0)),
        }

        nt_vc = sub["top_nt"].value_counts().to_dict()
        nt_counts = {k: int(nt_vc.get(k, 0)) for k in CANONICAL_NT_KEYS}
        nt_fractions = {k: round(nt_counts[k] / cnt, 5) for k in CANONICAL_NT_KEYS}

        # E/I ratio (accounting for excitatory glutamatergic motor neurons!)
        n_exc = int((sub["nt_sign"] > 0).sum())
        n_inh = int((sub["nt_sign"] < 0).sum())
        ei_neurons = round(n_exc / n_inh, 4) if n_inh > 0 else None

        reg_exc_out = int(mat_exc_syn[r_idx, :].sum())
        reg_inh_out = int(mat_inh_syn[r_idx, :].sum())
        ei_synapses = round(reg_exc_out / reg_inh_out, 4) if reg_inh_out > 0 else None

        int_syn = int(mat_syn[r_idx, r_idx])
        in_syn_ext = int(mat_syn[:, r_idx].sum() - int_syn)
        out_syn_ext = int(mat_syn[r_idx, :].sum() - int_syn)
        int_edg = int(mat_edges[r_idx, r_idx])
        in_edg_ext = int(mat_edges[:, r_idx].sum() - int_edg)
        out_edg_ext = int(mat_edges[r_idx, :].sum() - int_edg)

        dimorph_cnt = int(sub["dimorphism"].notna().sum())
        frudsx_cnt = int(sub["fruDsx"].notna().sum())
        nmj_exc_glut = int(((sub["top_nt"] == "glutamate") & (sub["nt_sign"] > 0)).sum())

        regions_out.append(
            BrainRegionSpec(
                id=rid,
                macro_lobe_id=rmeta["macro_lobe_id"],
                name_en=rmeta["name_en"],
                name_pt=rmeta["name_pt"],
                color_hex=rmeta["color_hex"],
                description_pt=rmeta["description_pt"],
                human_analogy_pt=rmeta["human_analogy_pt"],
                human_analogy_en=rmeta["human_analogy_en"],
                neuron_count=cnt,
                brain_fraction=round(cnt / n_neurons, 6),
                side_counts=side_counts,
                centroid_um=centroid,
                centroid_raw_um=centroid_raw,
                bbox_min_um=bbox_min,
                bbox_max_um=bbox_max,
                convex_volume_um3=conv_vol,
                nt_counts=nt_counts,
                nt_fractions=nt_fractions,
                ei_ratio_neurons=ei_neurons,
                ei_ratio_synapses=ei_synapses,
                internal_synapses=int_syn,
                incoming_synapses=in_syn_ext,
                outgoing_synapses=out_syn_ext,
                internal_edges=int_edg,
                incoming_edges=in_edg_ext,
                outgoing_edges=out_edg_ext,
                mean_in_degree=round(float(sub["in_degree"].mean()), 2),
                mean_out_degree=round(float(sub["out_degree"].mean()), 2),
                mean_in_synapses=round(float(sub["in_synapses"].mean()), 2),
                mean_out_synapses=round(float(sub["out_synapses"].mean()), 2),
                pagerank_region=round(float(reg_pr[r_idx]), 6),
                pagerank_neuron_sum=round(float(sub["pagerank"].sum()), 6),
                hub_score=round(float(reg_hub[r_idx]), 6),
                top_cell_types=_top_counts(sub["type"], k=10),
                top_cell_classes=_top_counts(sub["class"], k=10),
                top_cell_sub_classes=_top_counts(sub["subclass"], k=10),
                extra={
                    "compartment": "vnc" if rid in VNC_REGION_IDS else "brain",
                    "dimorphic_neurons": dimorph_cnt,
                    "fru_dsx_neurons": frudsx_cnt,
                    "nmj_excitatory_glutamate_neurons": nmj_exc_glut,
                },
            )
        )

    # Build MacroLobeSpec list
    macro_out: List[MacroLobeSpec] = []
    for ml in MACRO_LOBE_METADATA:
        mid = ml["id"]
        r_indices = [i for i, r in enumerate(REGION_METADATA) if r["macro_lobe_id"] == mid]
        r_ids = [REGION_METADATA[i]["id"] for i in r_indices]
        mask = ann["macro_lobe"] == mid
        sub = ann.loc[mask]
        cnt = int(mask.sum())
        pts = sub[["x_um", "y_um", "z_um"]].to_numpy(dtype=np.float64)
        sc_vc = sub["side"].value_counts().to_dict()

        sub_mat = mat_syn[np.ix_(r_indices, r_indices)]
        m_int = int(sub_mat.sum())
        m_in = int(mat_syn[:, r_indices].sum() - m_int)
        m_out = int(mat_syn[r_indices, :].sum() - m_int)

        macro_out.append(
            MacroLobeSpec(
                id=mid,
                name_en=ml["name_en"],
                name_pt=ml["name_pt"],
                color_hex=ml["color_hex"],
                description_pt=ml["description_pt"],
                human_analogy_pt=ml["human_analogy_pt"],
                human_analogy_en=ml["human_analogy_en"],
                region_ids=r_ids,
                neuron_count=cnt,
                brain_fraction=round(cnt / n_neurons, 6),
                side_counts={
                    "left": int(sc_vc.get("left", 0)),
                    "right": int(sc_vc.get("right", 0)),
                    "center": int(sc_vc.get("center", 0)),
                },
                centroid_um=[round(float(v), 3) for v in pts.mean(axis=0)],
                internal_synapses=m_int,
                incoming_synapses=m_in,
                outgoing_synapses=m_out,
            )
        )

    # Build top 150 inter-regional tracts (excluding self-loops)
    tracts_all: List[TractSpec] = []
    for i in range(n_reg):
        for j in range(n_reg):
            if i == j:
                continue
            syn = int(mat_syn[i, j])
            if syn <= 0:
                continue
            src_id = REGION_METADATA[i]["id"]
            tgt_id = REGION_METADATA[j]["id"]
            c_src = region_centroids_um[src_id]
            c_tgt = region_centroids_um[tgt_id]
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(c_src, c_tgt)))
            tracts_all.append(
                TractSpec(
                    source_region_id=src_id,
                    target_region_id=tgt_id,
                    synapse_count=syn,
                    edge_count=int(mat_edges[i, j]),
                    excitatory_synapses=int(mat_exc_syn[i, j]),
                    inhibitory_synapses=int(mat_inh_syn[i, j]),
                    net_signed_weight=int(mat_net_signed[i, j]),
                    source_centroid_um=c_src,
                    target_centroid_um=c_tgt,
                    length_um=round(dist, 2),
                    color_hex=REGION_METADATA[i]["color_hex"],
                )
            )
    tracts_all.sort(key=lambda t: t.synapse_count, reverse=True)
    top_tracts = tracts_all[:150]

    # -------------------------------------------------------------------------
    # Dedicated Brain <-> VNC Cervical Connective Analysis
    # -------------------------------------------------------------------------
    is_vnc_node = ann["macro_lobe"].isin(VNC_MACRO_IDS).to_numpy()
    is_dn_node = (ann["region_id"] == "out_descending").to_numpy()
    is_an_node = (ann["region_id"] == "vnc_ascending_tracts").to_numpy()

    m_brain_to_vnc = (~is_vnc_node[pre_node]) & is_vnc_node[post_node]
    m_vnc_to_brain = is_vnc_node[pre_node] & (~is_vnc_node[post_node])
    m_dn_to_vnc = is_dn_node[pre_node] & is_vnc_node[post_node]
    m_an_to_brain = is_an_node[pre_node] & (~is_vnc_node[post_node])

    # Aggregate DN -> VNC region targets and AN -> Brain region targets
    dn_idx = REGION_INDEX_MAP["out_descending"]
    an_idx = REGION_INDEX_MAP["vnc_ascending_tracts"]

    dn_vnc_targets = [
        {
            "target_region_id": REGION_METADATA[j]["id"],
            "target_name_en": REGION_METADATA[j]["name_en"],
            "synapses": int(mat_syn[dn_idx, j]),
            "edges": int(mat_edges[dn_idx, j]),
            "excitatory_synapses": int(mat_exc_syn[dn_idx, j]),
            "inhibitory_synapses": int(mat_inh_syn[dn_idx, j]),
        }
        for j in range(n_reg)
        if REGION_METADATA[j]["id"] in VNC_REGION_IDS and mat_syn[dn_idx, j] > 0
    ]
    dn_vnc_targets.sort(key=lambda x: x["synapses"], reverse=True)

    an_brain_targets = [
        {
            "target_region_id": REGION_METADATA[j]["id"],
            "target_name_en": REGION_METADATA[j]["name_en"],
            "synapses": int(mat_syn[an_idx, j]),
            "edges": int(mat_edges[an_idx, j]),
            "excitatory_synapses": int(mat_exc_syn[an_idx, j]),
            "inhibitory_synapses": int(mat_inh_syn[an_idx, j]),
        }
        for j in range(n_reg)
        if REGION_METADATA[j]["id"] not in VNC_REGION_IDS and mat_syn[an_idx, j] > 0
    ]
    an_brain_targets.sort(key=lambda x: x["synapses"], reverse=True)

    # Enrich with supplemental DN/AN functional clusters if available
    dnan_summary: Dict[str, Any] = {}
    if dnan_path.exists():
        dnan_df = pd.read_csv(dnan_path)
        func_counts = dnan_df["function"].dropna().value_counts().head(15).to_dict()
        dnan_summary = {
            "annotated_dnan_bodies": int(len(dnan_df)),
            "unique_clusters": int(dnan_df["cluster"].nunique()),
            "top_functional_clusters": [{"function": str(k), "count": int(v)} for k, v in func_counts.items()],
        }

    roi_capture_summary: Dict[str, Any] = {}
    if roi_cap_path.exists():
        rc_df = pd.read_csv(roi_cap_path)
        maj = rc_df[rc_df["compartment"] == "CNS Major Compartments"]
        roi_capture_summary = {
            str(row["roi"]): {
                "presyn": int(row["PreSyn"]),
                "postsyn": int(row["PostSyn"]),
                "synweight_traced_frac": round(float(row["synweight_traced_frac"]), 4),
            }
            for _, row in maj.iterrows()
        }

    cervical_connective_analysis = {
        "total_brain_to_vnc_synapses": int(w_valid[m_brain_to_vnc].sum()),
        "total_brain_to_vnc_edges": int(m_brain_to_vnc.sum()),
        "total_vnc_to_brain_synapses": int(w_valid[m_vnc_to_brain].sum()),
        "total_vnc_to_brain_edges": int(m_vnc_to_brain.sum()),
        "dn_neuron_count": int(is_dn_node.sum()),
        "dn_to_vnc_synapses": int(w_valid[m_dn_to_vnc].sum()),
        "dn_to_vnc_edges": int(m_dn_to_vnc.sum()),
        "an_neuron_count": int(is_an_node.sum()),
        "an_to_brain_synapses": int(w_valid[m_an_to_brain].sum()),
        "an_to_brain_edges": int(m_an_to_brain.sum()),
        "descending_to_ascending_synapse_ratio": round(
            float(w_valid[m_dn_to_vnc].sum()) / max(1.0, float(w_valid[m_an_to_brain].sum())), 4
        ),
        "dn_vnc_targets": dn_vnc_targets,
        "an_brain_targets": an_brain_targets,
        "dnan_functional_clusters": dnan_summary,
    }

    # Global stats & CoordinateSystemSpec
    vmin = viewer_um.min(axis=0)
    vmax = viewer_um.max(axis=0)
    vdims = vmax - vmin
    brain_neuron_count = int((~is_vnc_node).sum())
    vnc_neuron_count = int(is_vnc_node.sum())

    global_nt_vc = ann["top_nt"].value_counts().to_dict()
    global_nt_counts = {k: int(global_nt_vc.get(k, 0)) for k in CANONICAL_NT_KEYS}
    global_exc_neurons = int((ann["nt_sign"] > 0).sum())
    global_inh_neurons = int((ann["nt_sign"] < 0).sum())

    coord_spec = CoordinateSystemSpec(
        unit="um",
        coordinate_source="somaLocation_plus_synapse_arbor_centroid",
        coordinate_source_note=(
            f"8 nm isotropic voxels (0.008 um/voxel). Coordinates sourced from somaLocation "
            f"({coord_meta['n_somaLocation']:,}), tosomaLocation ({coord_meta['n_tosomaLocation']:,}), "
            f"and 2-pass synapse-weighted partner arbor centroids ({coord_meta['n_imputed_synapse_pass1'] + coord_meta['n_imputed_synapse_pass2']:,} "
            f"peripheral sensory afferents; {coord_meta['n_fallback_median']} median fallbacks). "
            f"Rigidly transformed to Three.js Dorsal/Head-Up frame (+X Right, +Y Head/Dorsal, +Z Anterior) "
            f"with +{HEAD_UP_PITCH_DEG:.0f} deg Y-Z pitch so VNC descends cleanly along -Y/-Z."
        ),
        voxel_size_um=list(VOXEL_UM),
        origin_raw_um=coord_meta["origin_raw_um"],
        raw_bounds_min_um=coord_meta["raw_min_um"],
        raw_bounds_max_um=coord_meta["raw_max_um"],
        centered_bounds_min_um=[round(float(v), 3) for v in vmin],
        centered_bounds_max_um=[round(float(v), 3) for v in vmax],
        dimensions_um=[round(float(v), 3) for v in vdims],
        axes={
            "x": "left (-X) to right (+X)",
            "y": "ventral/posterior VNC (-Y) to dorsal/head Brain (+Y) [Three.js Head-Up]",
            "z": "posterior VNC (-Z) to anterior Brain (+Z)",
        },
    )

    manifest = BrainAtlasManifest(
        atlas_id="male_cns_v1",
        species_or_model="Drosophila melanogaster — Male Whole CNS (Brain + Cervical Connective + VNC, Janelia FlyEM v1.0)",
        title_en="Male CNS v1.0 Whole-Body Connectome (Brain + VNC)",
        title_pt="Conectoma Completo do SNC Masculino — Cérebro + Cordão Nervoso Ventral (FlyEM v1.0)",
        description_pt=(
            "Conectoma completo do sistema nervoso central de um macho adulto de Drosophila melanogaster "
            "(Janelia FlyEM Male CNS v1.0), unificando Cérebro, Conectivo Cervical e Cordão Nervoso Ventral (VNC) "
            "com 164.587 neurônios rastreados e mais de 124 milhões de sinapses."
        ),
        data_source="Janelia FlyEM Male CNS v1.0 (minconf-0.5 traced-only connectome)",
        coordinate_system=coord_spec,
        global_stats={
            "raw_annotation_rows": raw_annotation_rows,
            "total_neurons": n_neurons,
            "brain_neurons": brain_neuron_count,
            "vnc_neurons": vnc_neuron_count,
            "total_edges": mapped_edges,
            "total_edges_raw": total_edges_raw,
            "total_synapses": mapped_synapses,
            "total_synapses_raw": total_synapses_raw,
            "macro_lobe_count": len(macro_out),
            "region_count": len(regions_out),
            "nt_counts": global_nt_counts,
            "ei_ratio_neurons": round(global_exc_neurons / max(1, global_inh_neurons), 4),
            "ei_ratio_synapses": round(int(mat_exc_syn.sum()) / max(1, int(mat_inh_syn.sum())), 4),
            "nmj_excitatory_glutamate_note": (
                "VNC and cranial glutamatergic motor neurons are counted as excitatory (+1) at the "
                "neuromuscular junction (NMJ), whereas central/VNC glutamatergic interneurons are "
                "counted as inhibitory (-1 via GluCla)."
            ),
            "dimorphic_annotated_neurons": int(ann["dimorphism"].notna().sum()),
            "fru_dsx_annotated_neurons": int(ann["fruDsx"].notna().sum()),
            "coordinate_imputation": {
                k: v for k, v in coord_meta.items() if k != "coord_source_array"
            },
            "orientation_check_um": {
                "ol_left_x": round(ol_l_x, 2),
                "ol_right_x": round(ol_r_x, 2),
                "central_complex_y": round(cx_y, 2),
                "abdominal_ganglion_y": round(abd_y, 2),
                "brain_mean_z": round(brain_z, 2),
                "vnc_mean_z": round(vnc_z, 2),
            },
            "cervical_connective": cervical_connective_analysis,
            "traced_synapse_capture_by_roi": roi_capture_summary,
        },
        macro_lobes=macro_out,
        regions=regions_out,
        connectivity_matrix={
            "region_ids": [r["id"] for r in REGION_METADATA],
            "synapses": mat_syn.tolist(),
            "edges": mat_edges.tolist(),
            "excitatory_synapses": mat_exc_syn.tolist(),
            "inhibitory_synapses": mat_inh_syn.tolist(),
            "net_signed_weight": mat_net_signed.tolist(),
        },
        top_tracts=top_tracts,
        experiments=[],
        files={
            "neurons_parquet": "male_cns_v1_neurons_parcellated.parquet",
            "connectome_stats": "male_cns_v1_connectome_stats.json",
        },
    )

    errors = manifest.validate()
    if errors:
        raise ValueError(f"Male CNS manifest validation failed: {errors}")

    # Save parquet (select clean, compact columns)
    keep_cols = [
        "bodyId",
        "superclass",
        "class",
        "subclass",
        "type",
        "flywireType",
        "mancType",
        "hemibrainType",
        "somaNeuromere",
        "entryNerve",
        "exitNerve",
        "trumanHl",
        "dimorphism",
        "fruDsx",
        "birthtime",
        "side",
        "top_nt",
        "raw_nt",
        "nt_sign",
        "region_id",
        "macro_lobe",
        "region_idx",
        "x_um",
        "y_um",
        "z_um",
        "x_raw_um",
        "y_raw_um",
        "z_raw_um",
        "coord_source",
        "in_degree",
        "out_degree",
        "in_synapses",
        "out_synapses",
        "pagerank",
    ]
    parquet_path = output_dir / "male_cns_v1_neurons_parcellated.parquet"
    ann[keep_cols].to_parquet(parquet_path, index=False)

    stats_path = output_dir / "male_cns_v1_connectome_stats.json"
    manifest.save_json(stats_path, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"[MaleCNS] Done in {elapsed:.1f}s!")
    print(f"[MaleCNS] Saved parquet: {parquet_path} ({parquet_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[MaleCNS] Saved stats:   {stats_path} ({stats_path.stat().st_size / 1e3:.1f} KB)")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Parcellate Janelia FlyEM Male CNS v1.0 connectome.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_male_cns_parcellation(raw_dir=args.raw_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
