"""
Whole-CNS Male Drosophila (Janelia FlyEM Male CNS v1.0) Stochastic LIF
Neurophysiology, Causal Lesion, & Female-vs-Male Comparison Suite
(`BrainAtlas/run_male_cns_experiments.py`).

Runs 8 whole-CNS biophysical scenarios across 164,587 traced neurons and
24,893,987 nonzero signed directed edges (out of 25,563,197 traced edges;
Brain + Cervical Connective + Ventral Nerve Cord)
over n=10 stochastic seeds (500 ms, dt=0.2 ms, 2.0 ms bins) with Student-t
95% confidence intervals, a w_syn +/-20% sensitivity sweep (n=5 seeds), and
direct quantitative comparison against Female FlyWire v783.

Outputs:
  - <data_dir>/brain_atlas/male_cns_v1_experiments.json
  - BrainAtlasViewer/data/atlases/male_cns_v1/experiments.json

Usage:
  python -m BrainAtlas.run_male_cns_experiments --data-dir <path>
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .atlas_schema import ExperimentSpec, SCHEMA_VERSION
from .lif_engine import (
    ConnectomeCSR,
    LIFParams,
    PoissonStimulus,
    SimulationResult,
    WholeBrainLIFSimulator,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = Path(os.environ.get("MALE_CNS_ATLAS_DATA_DIR", str(REPO_ROOT / "data")))
DEFAULT_VIEWER_OUT = (
    REPO_ROOT / "BrainAtlasViewer" / "data" / "atlases" / "male_cns_v1" / "experiments.json"
)

# Synapse-capture normalization factor from comparative_female_vs_male.json
# (Male CNS v1.0 has ~1.80x higher synapse capture per shared edge vs FlyWire v783)
BASE_W_SYN_MV = 0.275
SCALE_MALE_TO_FEMALE = 0.55561
CALIBRATED_W_SYN_MV = round(BASE_W_SYN_MV * SCALE_MALE_TO_FEMALE, 4)  # 0.1528 mV

# Student-t two-tailed 95% critical values (alpha=0.05)
T_CRIT_95 = {
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    19: 2.093024,
    29: 2.045230,
}

# Walking / steering descending neurons annotated in dnan_cluster_function_20260509.csv
WALKING_DN_TYPES = [
    "DNa01", "DNa02", "MDN", "DNb05", "DNg13", "DNg100", "DNg75",
    "DNge050", "DNge053", "DNg97", "DNb02", "DNb06", "DNa03",
    "DNa11", "DNp09", "DNp15",
]

FOOD_ORN_TYPES = [
    "ORN_DM1", "ORN_DM2", "ORN_DM4", "ORN_VA2", "ORN_VM2", "ORN_VM5d", "ORN_DP1m",
]

WING_SONG_MN_TYPES = [
    "ps1 MN", "b1 MN", "b2 MN", "hg1 MN", "hg2 MN", "hg3 MN", "hg4 MN", "i1 MN",
]


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------
def _t_crit(n: int) -> float:
    df = max(1, n - 1)
    return T_CRIT_95.get(df, 1.96)


def summarize_samples(vals: Sequence[float], clip_low_zero: bool = True) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n > 0 else 0.0
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 1 else 0.0
    ci_half = _t_crit(n) * sem if n > 1 else 0.0
    ci_low = mean - ci_half
    if clip_low_zero:
        ci_low = max(0.0, ci_low)
    ci_high = mean + ci_half
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "sem": round(sem, 4),
        "ci95_half": round(ci_half, 4),
        "ci95_low": round(ci_low, 4),
        "ci95_high": round(ci_high, 4),
    }


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    if denom < 1e-12:
        return 1.0 if np.allclose(x, y) else 0.0
    return float(np.dot(xm, ym) / denom)


def _compute_reduction_ci(pre_vals: Sequence[float], post_vals: Sequence[float]) -> Dict[str, Any]:
    pre = np.asarray(pre_vals, dtype=np.float64)
    post = np.asarray(post_vals, dtype=np.float64)
    pre_s = summarize_samples(pre, clip_low_zero=True)
    post_s = summarize_samples(post, clip_low_zero=True)
    reds = np.where(pre > 1e-9, 100.0 * (pre - post) / np.maximum(pre, 1e-9), 0.0)
    red_s = summarize_samples(reds, clip_low_zero=False)
    mean_red_ratio = (
        100.0 * (pre_s["mean"] - post_s["mean"]) / pre_s["mean"] if pre_s["mean"] > 1e-9 else 0.0
    )
    return {
        "pre_lesion_hz": round(pre_s["mean"], 4),
        "pre_lesion_ci95_half_hz": round(pre_s["ci95_half"], 4),
        "post_lesion_hz": round(post_s["mean"], 4),
        "post_lesion_ci95_half_hz": round(post_s["ci95_half"], 4),
        "reduction_pct": round(mean_red_ratio, 2),
        "reduction_pct_std": round(red_s["std"], 2),
        "reduction_pct_ci95_half": round(red_s["ci95_half"], 2),
    }


# ---------------------------------------------------------------------------
# Neurotransmitter Polarity & CSR Connectome Loading
# ---------------------------------------------------------------------------
def compute_nt_polarity(df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Assign biophysical neurotransmitter signs for whole-CNS (Brain + VNC):
      - acetylcholine, dopamine, serotonin, octopamine -> +1 (excitatory)
      - gaba -> -1 (inhibitory)
      - glutamate -> -1 in Brain/VNC interneurons (GluCl-alpha),
                     +1 in Motor Neurons (vnc_motor, cb_motor, out_motor)
      - mb_kenyon_cells -> +1 (cholinergic biological override)
      - unknown -> 0 (unassigned / histaminergic photoreceptors)
    """
    n = len(df)
    top_nt = df["top_nt"].fillna("unknown").astype(str).str.lower().to_numpy(dtype=str)
    superclass = df["superclass"].fillna("").astype(str).to_numpy(dtype=str)
    region_id = df["region_id"].astype(str).to_numpy(dtype=str)

    sign = np.zeros(n, dtype=np.float32)
    sign[np.isin(top_nt, ["acetylcholine", "dopamine", "serotonin", "octopamine"])] = 1.0
    sign[top_nt == "gaba"] = -1.0
    sign[top_nt == "glutamate"] = -1.0

    # Biological overrides
    sign[region_id == "mb_kenyon_cells"] = 1.0
    is_motor = np.isin(superclass, ["vnc_motor", "cb_motor"]) | (region_id == "out_motor")
    glut_motor_mask = is_motor & (top_nt == "glutamate")
    sign[glut_motor_mask] = 1.0

    summary = {
        "excitatory_neurons": int(np.sum(sign > 0)),
        "inhibitory_neurons": int(np.sum(sign < 0)),
        "unassigned_unknown_neurons": int(np.sum(sign == 0)),
        "glutamatergic_motor_excitatory_override": int(np.sum(glut_motor_mask)),
        "kenyon_cell_excitatory_override": int(np.sum(region_id == "mb_kenyon_cells")),
    }
    return sign, summary


def load_or_build_male_cns_csr(
    df: pd.DataFrame,
    sign: np.ndarray,
    weights_feather: Path,
    cache_npz: Path,
) -> ConnectomeCSR:
    """Load cached Male CNS v1.0 CSR graph or build it from the traced-only feather table."""
    n_neurons = len(df)
    if cache_npz.exists():
        data = np.load(cache_npz)
        if int(data["n_neurons"]) == n_neurons:
            return ConnectomeCSR(
                n_neurons=int(data["n_neurons"]),
                indptr=data["indptr"],
                indices=data["indices"],
                weights=data["weights"],
            )

    cw = pd.read_feather(weights_feather, columns=["body_pre", "body_post", "weight"])
    body_ids = df["bodyId"].to_numpy(dtype=np.int64)
    sort_order = np.argsort(body_ids)
    sorted_bodies = body_ids[sort_order]

    def map_bodies(arr: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(sorted_bodies, arr)
        pos_clipped = np.minimum(pos, n_neurons - 1)
        matched = sorted_bodies[pos_clipped] == arr
        out = np.full(len(arr), -1, dtype=np.int64)
        out[matched] = sort_order[pos_clipped[matched]]
        return out

    pre_idx = map_bodies(cw["body_pre"].to_numpy(dtype=np.int64, copy=False))
    post_idx = map_bodies(cw["body_post"].to_numpy(dtype=np.int64, copy=False))
    w_raw = cw["weight"].to_numpy(dtype=np.float32, copy=False)
    valid = (pre_idx >= 0) & (post_idx >= 0)
    pre_idx = pre_idx[valid]
    post_idx = post_idx[valid]
    signed_w = w_raw[valid] * sign[pre_idx]

    csr = ConnectomeCSR.from_arrays(
        n_neurons=n_neurons,
        pre_idx=pre_idx,
        post_idx=post_idx,
        signed_weight=signed_w,
    )
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_npz,
        n_neurons=np.int64(csr.n_neurons),
        indptr=csr.indptr,
        indices=csr.indices,
        weights=csr.weights,
    )
    return csr


# ---------------------------------------------------------------------------
# Population & Canonical Marker Indexing
# ---------------------------------------------------------------------------
def build_male_cns_indices(df: pd.DataFrame) -> Dict[str, Any]:
    n_sim = len(df)
    region_ids = sorted(df["region_id"].unique().tolist())
    region_to_idx = {rid: i for i, rid in enumerate(region_ids)}
    n_regions = len(region_ids)

    neuron_region_idx = df["region_id"].map(region_to_idx).to_numpy(dtype=np.int32)
    region_counts = np.bincount(neuron_region_idx, minlength=n_regions).astype(np.int32)

    body_arr = df["bodyId"].to_numpy(dtype=np.int64)
    t_arr = df["type"].fillna("").astype(str).to_numpy(dtype=str)
    ft_arr = df["flywireType"].fillna("").astype(str).to_numpy(dtype=str)
    reg_arr = df["region_id"].astype(str).to_numpy(dtype=str)
    side_arr = df["side"].fillna("na").astype(str).to_numpy(dtype=str)

    # Compact metadata arrays (faster & lighter than a 164k-entry dict)
    meta = {
        "body_id": body_arr,
        "cell_type": t_arr,
        "region_id": reg_arr,
        "side": side_arr,
    }

    # 1. Baseline: 5% reproducible sample across Brain + VNC sensory afferent regions
    sens_regs = [
        "ol_visual_sensory",
        "olf_sensory_receptors",
        "chemo_gustatory_sensory",
        "sens_mechano_auditory",
        "sens_ascending_body",
        "vnc_proprio_sensory",
    ]
    sens_idx = np.nonzero(np.isin(reg_arr, sens_regs))[0].astype(np.int32)
    rng_base = np.random.default_rng(1000)
    base_n = int(round(0.05 * len(sens_idx)))
    baseline_idx = np.sort(rng_base.choice(sens_idx, size=base_n, replace=False)).astype(np.int32)

    # 2. Visual looming: right-eye R1-8 + L1/L2/L4 + T4/T5 (strictly upstream of vp_lobula_columnar)
    is_right = side_arr == "right"
    vis_mask = is_right & (
        (reg_arr == "ol_visual_sensory")
        | np.isin(t_arr, ["L1", "L2", "L4"])
        | np.char.startswith(t_arr, "T4")
        | np.char.startswith(t_arr, "T5")
    )
    visual_idx = np.nonzero(vis_mask)[0].astype(np.int32)

    # 3. Male courtship multisensory trigger: ORN_DA1 + ORN_VA1v + LC10a (strictly upstream of pC1 & pIP10)
    courtship_idx = np.nonzero(np.isin(t_arr, ["ORN_DA1", "ORN_VA1v", "LC10a"]))[0].astype(np.int32)

    # 4. Gustatory: Sugar GRNs (LB3) and Bitter GRNs (LB1a-e)
    sugar_idx = np.nonzero(ft_arr == "LB3")[0].astype(np.int32)
    bitter_idx = np.nonzero(np.isin(t_arr, ["LB1a", "LB1b", "LB1c", "LB1d", "LB1e"]))[0].astype(np.int32)

    # 5. Olfactory food attraction ORNs
    olfactory_idx = np.nonzero(
        np.isin(t_arr, FOOD_ORN_TYPES) | np.isin(ft_arr, FOOD_ORN_TYPES)
    )[0].astype(np.int32)

    # 6. VNC leg locomotion feedback: walking DNs + 10% VNC leg proprioceptive afferents
    walk_dn_idx = np.nonzero(np.isin(t_arr, WALKING_DN_TYPES))[0].astype(np.int32)
    proprio_all = np.nonzero(reg_arr == "vnc_proprio_sensory")[0].astype(np.int32)
    rng_prop = np.random.default_rng(1006)
    proprio_idx = np.sort(
        rng_prop.choice(proprio_all, size=int(round(0.10 * len(proprio_all))), replace=False)
    ).astype(np.int32)

    # 7. Antennal grooming: Male Johnston's Organ JO-C*, JO-E*, JO-F*, JO-D*
    groom_mask = (
        np.char.startswith(t_arr, "JO-C")
        | np.char.startswith(t_arr, "JO-E")
        | np.char.startswith(t_arr, "JO-F")
        | np.char.startswith(t_arr, "JO-D")
    )
    grooming_idx = np.nonzero(groom_mask)[0].astype(np.int32)

    # Canonical Brain + VNC marker neuron indices
    pc1_idx = np.nonzero(np.char.startswith(t_arr, "pC1"))[0].astype(np.int32)
    pip10_idx = np.nonzero(t_arr == "pIP10")[0].astype(np.int32)

    markers = {
        "MN9": np.nonzero(t_arr == "MN9")[0].astype(np.int32),
        "aBN1": np.nonzero(t_arr == "SAD093")[0].astype(np.int32),
        "aDN1": np.nonzero(t_arr == "DNg62")[0].astype(np.int32),
        "aDN2": np.nonzero(t_arr == "DNge078")[0].astype(np.int32),
        "DNp01": np.nonzero(t_arr == "DNp01")[0].astype(np.int32),
        "LC4": np.nonzero(t_arr == "LC4")[0].astype(np.int32),
        "LPLC2": np.nonzero(t_arr == "LPLC2")[0].astype(np.int32),
        "TTMn": np.nonzero(t_arr == "TTMn")[0].astype(np.int32),
        "DLMn": np.nonzero(np.char.startswith(t_arr, "DLMn"))[0].astype(np.int32),
        "pC1": pc1_idx,
        "pIP10": pip10_idx,
        "dPR1": np.nonzero(t_arr == "dPR1")[0].astype(np.int32),
        "TN1": np.nonzero(np.char.startswith(t_arr, "TN1"))[0].astype(np.int32),
        "vMS": np.nonzero(np.char.startswith(t_arr, "vMS"))[0].astype(np.int32),
        "dMS": np.nonzero(np.char.startswith(t_arr, "dMS"))[0].astype(np.int32),
        "wing_song_MN": np.nonzero(np.isin(t_arr, WING_SONG_MN_TYPES))[0].astype(np.int32),
    }

    # Silencing masks for Scenario 8 (strictly disjoint & downstream of stimulated populations)
    mask_out_desc = reg_arr == "out_descending"
    mask_courtship_cmd = np.zeros(n_sim, dtype=bool)
    mask_courtship_cmd[pc1_idx] = True
    mask_courtship_cmd[pip10_idx] = True
    mask_vnc_asc = reg_arr == "vnc_ascending_tracts"

    silencing_masks = {
        "out_descending": mask_out_desc,
        "pC1_plus_pIP10": mask_courtship_cmd,
        "vnc_ascending_tracts": mask_vnc_asc,
    }

    canonical_alias_by_sim: Dict[int, str] = {}
    for alias, key in [
        ("MN9", "MN9"),
        ("aBN1 (SAD093)", "aBN1"),
        ("aDN1 (DNg62)", "aDN1"),
        ("aDN2 (DNge078)", "aDN2"),
        ("DNp01 (Giant Fiber)", "DNp01"),
        ("TTMn (Jump MN)", "TTMn"),
        ("pIP10", "pIP10"),
        ("dPR1", "dPR1"),
    ]:
        for ci in markers[key].tolist():
            canonical_alias_by_sim[int(ci)] = alias

    return {
        "n_sim": n_sim,
        "region_ids": region_ids,
        "region_to_idx": region_to_idx,
        "neuron_region_idx": neuron_region_idx,
        "region_counts": region_counts,
        "meta": meta,
        "populations": {
            "baseline": baseline_idx,
            "visual": visual_idx,
            "courtship": courtship_idx,
            "sugar": sugar_idx,
            "bitter": bitter_idx,
            "olfactory": olfactory_idx,
            "walk_dn": walk_dn_idx,
            "proprio": proprio_idx,
            "grooming": grooming_idx,
        },
        "markers": markers,
        "silencing_masks": silencing_masks,
        "canonical_alias_by_sim": canonical_alias_by_sim,
    }


# ---------------------------------------------------------------------------
# Trial Aggregation & Canonical Marker Extraction
# ---------------------------------------------------------------------------
def _safe_mean(arr: np.ndarray) -> float:
    return float(arr.mean()) if len(arr) > 0 else 0.0


def _safe_max(arr: np.ndarray) -> float:
    return float(arr.max()) if len(arr) > 0 else 0.0


def extract_trial_markers(res: SimulationResult, markers: Dict[str, np.ndarray]) -> Dict[str, float]:
    dur_s = res.duration_ms / 1000.0
    rates = res.spike_counts_per_neuron.astype(np.float64) / dur_s

    return {
        "MN9_mean_hz": _safe_mean(rates[markers["MN9"]]),
        "MN9_max_hz": _safe_max(rates[markers["MN9"]]),
        "aBN1_max_hz": _safe_max(rates[markers["aBN1"]]),
        "aDN1_max_hz": _safe_max(rates[markers["aDN1"]]),
        "aDN2_max_hz": _safe_max(rates[markers["aDN2"]]),
        "DNp01_giant_fiber_mean_hz": _safe_mean(rates[markers["DNp01"]]),
        "DNp01_giant_fiber_max_hz": _safe_max(rates[markers["DNp01"]]),
        "LPLC2_mean_hz": _safe_mean(rates[markers["LPLC2"]]),
        "LPLC2_active_count": float(np.sum(rates[markers["LPLC2"]] > 0.0)),
        "LC4_mean_hz": _safe_mean(rates[markers["LC4"]]),
        "LC4_active_count": float(np.sum(rates[markers["LC4"]] > 0.0)),
        "TTMn_jump_motor_max_hz": _safe_max(rates[markers["TTMn"]]),
        "DLMn_wing_motor_mean_hz": _safe_mean(rates[markers["DLMn"]]),
        "pC1_cluster_mean_hz": _safe_mean(rates[markers["pC1"]]),
        "pC1_active_count": float(np.sum(rates[markers["pC1"]] > 0.0)),
        "pIP10_song_dn_max_hz": _safe_max(rates[markers["pIP10"]]),
        "dPR1_song_cpg_max_hz": _safe_max(rates[markers["dPR1"]]),
        "TN1_song_cpg_mean_hz": _safe_mean(rates[markers["TN1"]]),
        "vMS_song_cpg_mean_hz": _safe_mean(rates[markers["vMS"]]),
        "dMS_song_cpg_mean_hz": _safe_mean(rates[markers["dMS"]]),
        "wing_song_MN_mean_hz": _safe_mean(rates[markers["wing_song_MN"]]),
    }


def aggregate_trials(
    trials: List[SimulationResult],
    idx_info: Dict[str, Any],
    stimulated_indices: np.ndarray,
) -> Dict[str, Any]:
    n_trials = len(trials)
    dur_s = trials[0].duration_ms / 1000.0
    bin_ms = trials[0].bin_ms
    bin_s = bin_ms / 1000.0
    region_ids: List[str] = idx_info["region_ids"]
    n_regions = len(region_ids)
    region_counts: np.ndarray = idx_info["region_counts"]
    neuron_region_idx: np.ndarray = idx_info["neuron_region_idx"]
    markers = idx_info["markers"]
    meta = idx_info["meta"]
    canonical_alias_by_sim = idx_info["canonical_alias_by_sim"]

    reg_rates = np.zeros((n_trials, n_regions), dtype=np.float64)
    reg_active = np.zeros((n_trials, n_regions), dtype=np.float64)
    n_bins = trials[0].region_bin_spikes.shape[1]
    reg_ts = np.zeros((n_trials, n_regions, n_bins), dtype=np.float64)

    total_spikes_list: List[int] = []
    total_active_list: List[int] = []
    wall_times: List[float] = []
    marker_trials: Dict[str, List[float]] = {}

    spike_matrix = np.zeros((n_trials, idx_info["n_sim"]), dtype=np.float64)

    for ti, res in enumerate(trials):
        total_spikes_list.append(res.total_spikes)
        total_active_list.append(int(np.sum(res.spike_counts_per_neuron > 0)))
        wall_times.append(res.wall_time_s)
        spike_matrix[ti] = res.spike_counts_per_neuron.astype(np.float64) / dur_s

        reg_spikes = np.bincount(
            neuron_region_idx,
            weights=res.spike_counts_per_neuron,
            minlength=n_regions,
        )
        reg_act = np.bincount(
            neuron_region_idx,
            weights=(res.spike_counts_per_neuron > 0).astype(np.float64),
            minlength=n_regions,
        )
        denom = np.maximum(region_counts, 1).astype(np.float64)
        reg_rates[ti] = reg_spikes / (denom * dur_s)
        reg_active[ti] = reg_act
        reg_ts[ti] = res.region_bin_spikes.astype(np.float64) / (denom[:, None] * bin_s)

        tm = extract_trial_markers(res, markers)
        for k, v in tm.items():
            marker_trials.setdefault(k, []).append(v)

    mean_reg_rates = reg_rates.mean(axis=0)
    max_log_rate = float(np.log1p(mean_reg_rates.max())) if mean_reg_rates.max() > 0 else 1.0
    mean_reg_ts = reg_ts.mean(axis=0)

    regions_full: Dict[str, Dict[str, Any]] = {}
    regions_viewer: Dict[str, Dict[str, Any]] = {}
    for ri, rid in enumerate(region_ids):
        s = summarize_samples(reg_rates[:, ri], clip_low_zero=True)
        act_mean = float(reg_active[:, ri].mean())
        tot_cnt = int(region_counts[ri])
        act_frac = act_mean / max(tot_cnt, 1)
        ts_r = mean_reg_ts[ri]
        peak_hz = float(ts_r.max())
        onset_thresh = max(0.05, 0.05 * peak_hz)
        onset_bins = np.nonzero(ts_r >= onset_thresh)[0]
        onset_ms = (
            round(float(onset_bins[0] * bin_ms), 1) if len(onset_bins) > 0 and peak_hz > 0.0 else None
        )
        norm_act = (
            float(np.log1p(s["mean"]) / max_log_rate) if s["mean"] > 0.0 and max_log_rate > 0 else 0.0
        )

        regions_full[rid] = {
            "mean_firing_rate_hz": round(s["mean"], 4),
            "std_firing_rate_hz": round(s["std"], 4),
            "sem_firing_rate_hz": round(s["sem"], 4),
            "ci95_half_hz": round(s["ci95_half"], 4),
            "ci95_low_hz": round(s["ci95_low"], 4),
            "ci95_high_hz": round(s["ci95_high"], 4),
            "active_neuron_count": round(act_mean, 2),
            "total_neuron_count": tot_cnt,
            "active_neuron_fraction": round(act_frac, 5),
            "peak_rate_hz": round(peak_hz, 4),
            "onset_latency_ms": onset_ms,
            "normalized_activity": round(norm_act, 5),
        }
        regions_viewer[rid] = {
            "mean_hz": round(s["mean"], 4),
            "std_hz": round(s["std"], 4),
            "ci95_half_hz": round(s["ci95_half"], 4),
            "active_frac": round(act_frac, 5),
            "peak_hz": round(peak_hz, 4),
            "onset_ms": onset_ms,
            "norm": round(norm_act, 5),
        }

    canonical_flat: Dict[str, Any] = {}
    canonical_ci95: Dict[str, Dict[str, float]] = {}
    for k, vals in marker_trials.items():
        st = summarize_samples(vals, clip_low_zero=True)
        if k.endswith("_count"):
            canonical_flat[k] = int(round(st["mean"]))
        else:
            canonical_flat[k] = round(st["mean"], 3)
        canonical_ci95[k] = {
            "mean": round(st["mean"], 3),
            "std": round(st["std"], 3),
            "sem": round(st["sem"], 3),
            "ci95_half": round(st["ci95_half"], 3),
            "ci95_low": round(st["ci95_low"], 3),
            "ci95_high": round(st["ci95_high"], 3),
        }

    # Top downstream neurons (excluding directly stimulated neurons)
    mean_n_rates = spike_matrix.mean(axis=0)
    std_n_rates = spike_matrix.std(axis=0, ddof=1) if n_trials > 1 else np.zeros_like(mean_n_rates)
    stim_set = set(int(x) for x in stimulated_indices.tolist())

    non_stim_rates = mean_n_rates.copy()
    if len(stimulated_indices) > 0:
        non_stim_rates[stimulated_indices] = -1.0
    top_k_idx = np.argsort(-non_stim_rates)[:12]
    top_downstream: List[Dict[str, Any]] = []
    for ci in top_k_idx:
        if non_stim_rates[ci] <= 0.0:
            break
        top_downstream.append(
            {
                "body_id": int(meta["body_id"][ci]),
                "cell_type": str(meta["cell_type"][ci]),
                "canonical_alias": canonical_alias_by_sim.get(int(ci), ""),
                "region_id": str(meta["region_id"][ci]),
                "side": str(meta["side"][ci]),
                "firing_rate_hz": round(float(mean_n_rates[ci]), 3),
                "std_hz": round(float(std_n_rates[ci]), 3),
                "is_stimulated": int(ci) in stim_set,
            }
        )

    return {
        "total_spikes_mean": round(float(np.mean(total_spikes_list)), 1),
        "total_spikes_ci95_half": round(summarize_samples(total_spikes_list)["ci95_half"], 1),
        "total_active_neurons_mean": round(float(np.mean(total_active_list)), 1),
        "mean_wall_time_s": round(float(np.mean(wall_times)), 3),
        "regions_full": regions_full,
        "regions_viewer": regions_viewer,
        "canonical_markers": canonical_flat,
        "canonical_markers_ci95": canonical_ci95,
        "top_downstream_neurons": top_downstream,
        "per_trial_reg_rates": reg_rates,
        "per_trial_markers": marker_trials,
    }


# ---------------------------------------------------------------------------
# Matched Female FlyWire v783 Courtship Sex-Divergence Benchmark
# ---------------------------------------------------------------------------
def run_female_matched_courtship(
    data_dir: Path,
    seeds: Sequence[int],
    duration_ms: float = 500.0,
    dt_ms: float = 0.2,
    bin_ms: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """
    Stimulate the exact homologous sensory/visual courtship trigger
    (ORN_DA1 + ORN_VA1v + LC10a at 150 Hz) in Female FlyWire v783 (w_syn=0.275 mV)
    to quantify Male vs. Female sexual dimorphism directly.
    """
    fw_parquet = data_dir / "brain_atlas" / "flywire_v783_neurons_parcellated.parquet"
    fw_csr_path = data_dir / "cache" / "flywire_v783_csr.npz"
    if not fw_parquet.exists() or not fw_csr_path.exists():
        return None

    fw_df = pd.read_parquet(fw_parquet)
    fw_m = fw_df[fw_df["completeness_idx"] >= 0]
    fw_data = np.load(fw_csr_path)
    fw_csr = ConnectomeCSR(
        n_neurons=int(fw_data["n_neurons"]),
        indptr=fw_data["indptr"],
        indices=fw_data["indices"],
        weights=fw_data["weights"],
    )
    fw_sim = WholeBrainLIFSimulator(fw_csr, LIFParams())

    fw_court_idx = np.sort(
        fw_m.loc[fw_m["cell_type"].isin(["ORN_DA1", "ORN_VA1v", "LC10a"]), "completeness_idx"]
        .unique()
        .astype(np.int32)
    )
    fw_pc1_idx = np.sort(
        fw_m.loc[fw_m["cell_type"].fillna("").str.startswith("pC1"), "completeness_idx"]
        .unique()
        .astype(np.int32)
    )
    fw_desc_idx = np.sort(
        fw_m.loc[fw_m["region_id"] == "out_descending", "completeness_idx"].unique().astype(np.int32)
    )
    fw_sup_idx = np.sort(
        fw_m.loc[fw_m["region_id"] == "cb_superior_protocerebrum", "completeness_idx"]
        .unique()
        .astype(np.int32)
    )

    tot_spikes: List[float] = []
    pc1_rates: List[float] = []
    desc_rates: List[float] = []
    sup_rates: List[float] = []
    dur_s = duration_ms / 1000.0

    for sd in seeds:
        res = fw_sim.run_trial(
            stimuli=[PoissonStimulus(fw_court_idx, rate_hz=150.0)],
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            bin_ms=bin_ms,
            seed=int(sd),
            w_syn_scale=1.0,
        )
        rates = res.spike_counts_per_neuron.astype(np.float64) / dur_s
        tot_spikes.append(float(res.total_spikes))
        pc1_rates.append(_safe_mean(rates[fw_pc1_idx]))
        desc_rates.append(_safe_mean(rates[fw_desc_idx]))
        sup_rates.append(_safe_mean(rates[fw_sup_idx]))

    return {
        "atlas_id": "flywire_v783",
        "stimulus": "ORN_DA1 + ORN_VA1v + LC10a at 150 Hz",
        "w_syn_mv": BASE_W_SYN_MV,
        "n_trials": len(seeds),
        "stimulated_neuron_count": int(len(fw_court_idx)),
        "pC1_neuron_count": int(len(fw_pc1_idx)),
        "pIP10_neuron_count": 0,
        "total_spikes": summarize_samples(tot_spikes),
        "pC1_cluster_mean_hz": summarize_samples(pc1_rates),
        "pIP10_song_dn_max_hz": {"mean": 0.0, "std": 0.0, "sem": 0.0, "ci95_half": 0.0, "ci95_low": 0.0, "ci95_high": 0.0},
        "out_descending_mean_hz": summarize_samples(desc_rates),
        "cb_superior_protocerebrum_mean_hz": summarize_samples(sup_rates),
    }


# ---------------------------------------------------------------------------
# Incremental Stage Checkpoint Helpers
# ---------------------------------------------------------------------------
def _load_ckpt(
    ckpt_dir: Path,
    stage_name: str,
    expected_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Any]:
    path = ckpt_dir / f"{stage_name}.json"
    if not path.exists():
        return False, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("_stage") != stage_name or "data" not in payload:
            return False, None
        if expected_meta is not None and payload.get("_meta") != expected_meta:
            return False, None
        return True, payload["data"]
    except Exception:
        return False, None


def _save_ckpt(
    ckpt_dir: Path,
    stage_name: str,
    data: Any,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"{stage_name}.json"
    tmp_path = ckpt_dir / f"{stage_name}.json.tmp"
    envelope = {"_stage": stage_name, "_meta": meta, "data": data}
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(envelope, f, ensure_ascii=False)
    tmp_path.replace(path)


def _agg_to_jsonable(agg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(agg)
    if isinstance(out.get("per_trial_reg_rates"), np.ndarray):
        out["per_trial_reg_rates"] = out["per_trial_reg_rates"].tolist()
    return out


def _agg_from_jsonable(data: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(data)
    if "per_trial_reg_rates" in out and not isinstance(out["per_trial_reg_rates"], np.ndarray):
        out["per_trial_reg_rates"] = np.asarray(out["per_trial_reg_rates"], dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# Main Suite Runner
# ---------------------------------------------------------------------------
def run_full_suite(
    data_dir: Path,
    viewer_out_path: Path,
    seeds_main: Sequence[int] = tuple(range(101, 111)),
    seeds_sens: Sequence[int] = tuple(range(101, 106)),
) -> Dict[str, Any]:
    t_suite = time.perf_counter()
    parquet_path = data_dir / "brain_atlas" / "male_cns_v1_neurons_parcellated.parquet"
    weights_feather = data_dir / "male_cns" / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"
    csr_cache_path = data_dir / "cache" / "male_cns_v1_csr.npz"
    ckpt_dir = data_dir / "cache" / "male_cns_exp_ckpt"
    full_out_path = data_dir / "brain_atlas" / "male_cns_v1_experiments.json"
    female_exp_path = data_dir / "brain_atlas" / "flywire_v783_experiments.json"

    print(f"[male_cns] Loading parcellated neurons: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    sign, nt_summary = compute_nt_polarity(df)
    idx_info = build_male_cns_indices(df)
    n_sim = idx_info["n_sim"]
    region_ids = idx_info["region_ids"]
    region_to_idx = idx_info["region_to_idx"]
    n_regions = len(region_ids)

    print(f"[male_cns] Loading/building CSR connectome (N={n_sim:,})...")
    csr = load_or_build_male_cns_csr(df, sign, weights_feather, csr_cache_path)
    print(f"[male_cns] CSR ready: {csr.n_edges:,} signed directed edges.")
    sim = WholeBrainLIFSimulator(csr, LIFParams())

    pops = idx_info["populations"]
    duration_ms = 500.0
    dt_ms = 0.2
    bin_ms = 2.0
    ckpt_meta: Dict[str, Any] = {
        "seeds_main": list(seeds_main),
        "seeds_sens": list(seeds_sens),
        "w_syn_mv": CALIBRATED_W_SYN_MV,
        "duration_ms": duration_ms,
        "dt_ms": dt_ms,
        "bin_ms": bin_ms,
    }
    print(f"[male_cns] Incremental checkpoint dir: {ckpt_dir}", flush=True)

    def run_scenario_trials(
        stimuli: Sequence[PoissonStimulus],
        seeds: Sequence[int],
        dt: float = 0.2,
        w_syn_scale: float = SCALE_MALE_TO_FEMALE,
        silenced_mask: Optional[np.ndarray] = None,
    ) -> List[SimulationResult]:
        out: List[SimulationResult] = []
        for sd in seeds:
            out.append(
                sim.run_trial(
                    stimuli=stimuli,
                    duration_ms=duration_ms,
                    dt_ms=dt,
                    bin_ms=bin_ms,
                    seed=int(sd),
                    w_syn_scale=w_syn_scale,
                    silenced_mask=silenced_mask,
                    neuron_region_idx=idx_info["neuron_region_idx"],
                    n_regions=n_regions,
                )
            )
        return out

    # -----------------------------------------------------------------------
    # 1-Trial Raw vs. Synapse-Capture-Normalized w_syn Calibration Check
    # -----------------------------------------------------------------------
    cal_hit, cal_cached = _load_ckpt(ckpt_dir, "calibration_check", ckpt_meta)
    if cal_hit:
        print("[male_cns] [ckpt] Loaded calibration_check from checkpoint.", flush=True)
        calibration_check = cal_cached
    else:
        print("[male_cns] Running 1-trial raw (0.275 mV) vs calibrated (0.1528 mV) check...", flush=True)
        cal_scenarios = [
            ("baseline_spontaneous", [PoissonStimulus(pops["baseline"], rate_hz=5.0, weight_mv=5.0, disable_refractory=False)]),
            ("visual_looming_escape_whole_body", [PoissonStimulus(pops["visual"], rate_hz=150.0)]),
            ("sugar_feeding_per_male", [PoissonStimulus(pops["sugar"], rate_hz=180.0)]),
        ]
        calibration_check = {
            "scale_male_to_female": SCALE_MALE_TO_FEMALE,
            "raw_flywire_w_syn_mv": BASE_W_SYN_MV,
            "calibrated_male_cns_w_syn_mv": CALIBRATED_W_SYN_MV,
            "rationale": (
                "Male CNS v1.0 exhibits ~1.80x higher EM synapse capture per shared edge vs. "
                "FlyWire v783 (global_scale_factor_male_to_female = 0.55561). Unscaled w_syn = 0.275 mV "
                "triggers runaway whole-CNS epileptic firing in sugar feeding (>600k spikes vs. 10.9k in Female), "
                "whereas synapse-capture-normalized w_syn = 0.1528 mV preserves resting stability and "
                "physiological Brain-to-VNC cascades."
            ),
            "single_trial_seed101_comparison": {},
        }
        for cal_id, cal_stims in cal_scenarios:
            r_raw = run_scenario_trials(cal_stims, seeds=[101], w_syn_scale=1.0)[0]
            r_cal = run_scenario_trials(cal_stims, seeds=[101], w_syn_scale=SCALE_MALE_TO_FEMALE)[0]
            m_raw = extract_trial_markers(r_raw, idx_info["markers"])
            m_cal = extract_trial_markers(r_cal, idx_info["markers"])
            calibration_check["single_trial_seed101_comparison"][cal_id] = {
                "raw_0.275_mV": {
                    "total_spikes": int(r_raw.total_spikes),
                    "MN9_mean_hz": round(m_raw["MN9_mean_hz"], 2),
                    "DNp01_max_hz": round(m_raw["DNp01_giant_fiber_max_hz"], 2),
                    "TTMn_max_hz": round(m_raw["TTMn_jump_motor_max_hz"], 2),
                },
                "calibrated_0.1528_mV": {
                    "total_spikes": int(r_cal.total_spikes),
                    "MN9_mean_hz": round(m_cal["MN9_mean_hz"], 2),
                    "DNp01_max_hz": round(m_cal["DNp01_giant_fiber_max_hz"], 2),
                    "TTMn_max_hz": round(m_cal["TTMn_jump_motor_max_hz"], 2),
                },
            }
            print(
                f"    cal[{cal_id}]: raw 0.275mV={r_raw.total_spikes:,} spikes | "
                f"cal 0.1528mV={r_cal.total_spikes:,} spikes",
                flush=True,
            )
        _save_ckpt(ckpt_dir, "calibration_check", calibration_check, ckpt_meta)

    # -----------------------------------------------------------------------
    # Define the 7 Primary Stimulus Scenarios (Scenario 8 = Virtual Lesions)
    # -----------------------------------------------------------------------
    scenario_defs = [
        {
            "id": "baseline_spontaneous",
            "name_pt": "Atividade Espontânea de Repouso no SNC Completo (Baseline)",
            "name_en": "Whole-CNS Spontaneous Resting Baseline",
            "description_pt": "Ruído sináptico sublimiar tônico (5 Hz, 5 mV) em 5% das aferências sensoriais do cérebro e do cordão nervoso ventral (VNC) para medir o repouso basal nos 164.587 neurônios.",
            "biological_hypothesis_en": "Weak sub-threshold 5 Hz (5.0 mV) tonic Poisson noise across 5% of Brain + VNC sensory afferents maintains sparse resting activity without igniting motor or descending cascades.",
            "experiment_type": "baseline",
            "stimulated_regions": [
                "ol_visual_sensory", "olf_sensory_receptors", "chemo_gustatory_sensory",
                "sens_mechano_auditory", "sens_ascending_body", "vnc_proprio_sensory",
            ],
            "stimuli": [PoissonStimulus(pops["baseline"], rate_hz=5.0, weight_mv=5.0, disable_refractory=False)],
            "stim_indices": pops["baseline"],
            "rate_hz": 5.0,
            "criteria": "5% reproducible random sample (seed=1000) across all 6 Brain + VNC sensory afferent regions at 5 Hz sub-threshold (5.0 mV) Poisson noise",
        },
        {
            "id": "visual_looming_escape_whole_body",
            "name_pt": "Fuga a Predador de Corpo Inteiro (Olho -> DNp01 -> VNC TTMn/DLMn)",
            "name_en": "Whole-Body Visual Looming Escape (Eye -> DNp01 -> VNC TTMn/DLMn)",
            "description_pt": "Estimulação visual unilateral no olho direito (fotorreceptores R1-8 + L1/L2/L4 + T4/T5 a 150 Hz), traçando a cascata completa Olho -> LPLC2 -> Fibra Gigante DNp01 -> Conectivo Cervical -> Motores de Salto (TTMn) e Asa (DLMn) no VNC.",
            "biological_hypothesis_en": "Unilateral right-eye visual looming drive propagates through optic columns and LPLC2 to Giant Fiber DNp01, descending through the cervical connective to recruit VNC jump (TTMn) and wing-elevation (DLMn) motor neurons with millisecond precision.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["ol_visual_sensory", "ol_lamina", "ol_medulla_lobula_plate"],
            "stimuli": [PoissonStimulus(pops["visual"], rate_hz=150.0)],
            "stim_indices": pops["visual"],
            "rate_hz": 150.0,
            "criteria": "Right-eye photoreceptors (ol_visual_sensory) + right-eye L1/L2/L4 + right-eye T4/T5 motion detectors at 150 Hz (strictly upstream of vp_lobula_columnar)",
        },
        {
            "id": "male_courtship_song_cascade",
            "name_pt": "Cascata de Canto de Cortejo Masculino (DA1/VA1v + LC10a -> pC1 -> pIP10 -> VNC)",
            "name_en": "Male Courtship Song Cascade (ORN_DA1/VA1v + LC10a -> pC1 -> pIP10 -> VNC Song CPG)",
            "description_pt": "Gatilho multissensorial de cortejo masculino (feromônios ORN_DA1/ORN_VA1v + perseguição visual LC10a a 150 Hz), recrutando naturalmente pC1 -> pIP10 -> gerador de padrão de canto (dPR1/TN1/vMS/dMS) e motores de asa no VNC.",
            "biological_hypothesis_en": "Co-activating pheromone receptors (ORN_DA1, ORN_VA1v) and visual pursuit neurons (LC10a) at 150 Hz recruits the sexually dimorphic pC1/P1 cluster and male-specific pIP10 descending neuron, driving VNC wing-song CPGs (dPR1, TN1, vMS, dMS) and wing motor neurons.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["olf_sensory_receptors", "vp_lobula_columnar"],
            "stimuli": [PoissonStimulus(pops["courtship"], rate_hz=150.0)],
            "stim_indices": pops["courtship"],
            "rate_hz": 150.0,
            "criteria": "Matched multisensory courtship trigger: ORN_DA1 + ORN_VA1v + LC10a at 150 Hz (strictly upstream of pC1 and pIP10; directly comparable to Female FlyWire v783)",
        },
        {
            "id": "sugar_feeding_per_male",
            "name_pt": "Reflexo de Alimentação por Açúcar no Macho (LB3 -> SEZ -> MN9) + Supressão Amarga",
            "name_en": "Male Sugar Feeding Reflex (LB3 -> SEZ -> MN9) & Bitter Suppression",
            "description_pt": "Estimulação a 180 Hz dos 87 receptores labiais de açúcar (LB3) no macho, recrutando a zona subesofágica (SEZ) até o neurônio motor proboscidal MN9, além de co-estimulação com amargo (LB1a-e a 150 Hz) para validar a supressão inibitória.",
            "biological_hypothesis_en": "Activating male labellar sugar GRNs (LB3) at 180 Hz recruits SEZ circuits and proboscis motor neuron MN9, while co-activating bitter GRNs (LB1a-e at 150 Hz) strongly suppresses MN9 firing.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["chemo_gustatory_sensory"],
            "stimuli": [PoissonStimulus(pops["sugar"], rate_hz=180.0)],
            "stim_indices": pops["sugar"],
            "rate_hz": 180.0,
            "criteria": "87 male labellar sugar-sensing GRNs (flywireType=LB3) at 180 Hz (plus sugar 180 Hz + 57 bitter LB1a-e GRNs 150 Hz co-stimulation check)",
        },
        {
            "id": "olfactory_food_attraction_male",
            "name_pt": "Atração Olfativa a Alimento no Macho (AL -> MB & Corno Lateral)",
            "name_en": "Male Olfactory Food Attraction (AL -> MB & Lateral Horn)",
            "description_pt": "Estimulação a 150 Hz dos 399 receptores olfativos de atração alimentar (ORN_DM1/DM2/DM4/VA2/VM2/VM5d/DP1m), comparando a bifurcação Lobo Antenal -> Corpo Cogumelo (KC/MBON) e Corno Lateral entre Macho e Fêmea.",
            "biological_hypothesis_en": "Driving 399 male food-attractive ORNs at 150 Hz activates the Antennal Lobe and bifurcates cleanly into the Mushroom Body (Kenyon cells -> MBONs) and Lateral Horn in conserved homology with Female FlyWire v783.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["olf_sensory_receptors"],
            "stimuli": [PoissonStimulus(pops["olfactory"], rate_hz=150.0)],
            "stim_indices": pops["olfactory"],
            "rate_hz": 150.0,
            "criteria": "399 food-attraction ORNs (ORN_DM1, ORN_DM2, ORN_DM4, ORN_VA2, ORN_VM2, ORN_VM5d, ORN_DP1m) at 150 Hz",
        },
        {
            "id": "vnc_leg_locomotion_feedback",
            "name_pt": "Locomoção de Pernas no VNC e Retroalimentação Ascendente (DN -> T1-T3 -> AN -> Cérebro)",
            "name_en": "VNC Leg Locomotion & Closed-Loop Ascending Feedback (DN -> T1-T3 -> AN -> Brain)",
            "description_pt": "Co-estimulação de 36 neurônios descendentes de marcha (DNa01/DNa02/MDN/DNb05/DNg13 etc. a 150 Hz) e 10% dos proprioceptores de perna no VNC (80 Hz), traçando os CPGs locomotores T1/T2/T3 e o retorno ascendente via AN para o cérebro.",
            "biological_hypothesis_en": "Driving walking command descending neurons (150 Hz) alongside VNC leg proprioceptors (80 Hz) recruits T1/T2/T3 leg premotor circuits and drives bidirectional ascending feedback via vnc_ascending_tracts back to Brain SEZ/VLP/IPC.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["out_descending", "vnc_proprio_sensory"],
            "stimuli": [
                PoissonStimulus(pops["walk_dn"], rate_hz=150.0),
                PoissonStimulus(pops["proprio"], rate_hz=80.0),
            ],
            "stim_indices": np.concatenate([pops["walk_dn"], pops["proprio"]]),
            "rate_hz": 150.0,
            "criteria": "36 walking command DNs (150 Hz) + 10% VNC leg proprioceptors (634 neurons, 80 Hz) driving Brain->VNC leg CPGs and VNC->AN->Brain feedback",
        },
        {
            "id": "antennal_grooming_whole_cns",
            "name_pt": "Limpeza Antenal no SNC Completo (JO -> aBN1 -> aDN1/2 -> VNC T1)",
            "name_en": "Whole-CNS Antennal Grooming Circuit (JO -> aBN1 -> aDN1/2 -> VNC T1)",
            "description_pt": "Estimulação a 180 Hz dos 421 mecanorreceptores antenais do Órgão de Johnston (JO-C/E/F/D), recrutando aBN1 (SAD093), os descendentes aDN1 (DNg62) e aDN2 (DNge078) e os circuitos motores protorácicos T1 de limpeza.",
            "biological_hypothesis_en": "Activating 421 Johnston's Organ grooming mechanosensors (JO-C/E/F/D) at 180 Hz recruits command interneuron aBN1 (SAD093), descending neurons aDN1 (DNg62) and aDN2 (DNge078), and prothoracic T1 leg grooming circuits in the VNC.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["sens_mechano_auditory"],
            "stimuli": [PoissonStimulus(pops["grooming"], rate_hz=180.0)],
            "stim_indices": pops["grooming"],
            "rate_hz": 180.0,
            "criteria": "421 Male Johnston's Organ grooming mechanosensory neurons (JO-C*, JO-E*, JO-F*, JO-D*) at 180 Hz",
        },
    ]

    core_sens_ids = {
        "visual_looming_escape_whole_body",
        "male_courtship_song_cascade",
        "olfactory_food_attraction_male",
    }
    main_aggs: Dict[str, Dict[str, Any]] = {}

    for sdef in scenario_defs:
        sid = sdef["id"]
        stage_name = f"scenario_{sid}"
        hit, cached = _load_ckpt(ckpt_dir, stage_name, ckpt_meta)
        if hit:
            agg = _agg_from_jsonable(cached)
            main_aggs[sid] = agg
            cm = agg["canonical_markers"]
            print(
                f"[male_cns] [ckpt] Loaded {sid}: spikes={agg['total_spikes_mean']:.0f}, "
                f"active={agg['total_active_neurons_mean']:.0f} | DNp01={cm['DNp01_giant_fiber_max_hz']:.1f}, "
                f"TTMn={cm['TTMn_jump_motor_max_hz']:.1f}, pIP10={cm['pIP10_song_dn_max_hz']:.1f}, "
                f"MN9={cm['MN9_mean_hz']:.1f}, aBN1={cm['aBN1_max_hz']:.1f}",
                flush=True,
            )
            continue

        print(f"[male_cns] Running n={len(seeds_main)} trials: {sid} ...", flush=True)
        trials = run_scenario_trials(
            sdef["stimuli"], seeds=seeds_main, dt=dt_ms, w_syn_scale=SCALE_MALE_TO_FEMALE
        )
        agg = aggregate_trials(trials, idx_info, sdef["stim_indices"])
        if sid in core_sens_ids:
            nom_5_agg = aggregate_trials(trials[: len(seeds_sens)], idx_info, sdef["stim_indices"])
            agg["nom_5_summary"] = {
                "total_spikes_mean": nom_5_agg["total_spikes_mean"],
                "canonical_markers": nom_5_agg["canonical_markers"],
                "canonical_markers_ci95": nom_5_agg["canonical_markers_ci95"],
                "region_mean_hz": {
                    r: nom_5_agg["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids
                },
            }
        main_aggs[sid] = agg
        _save_ckpt(ckpt_dir, stage_name, _agg_to_jsonable(agg), ckpt_meta)
        cm = agg["canonical_markers"]
        print(
            f"    -> spikes={agg['total_spikes_mean']:.0f}, active={agg['total_active_neurons_mean']:.0f}, "
            f"wall={agg['mean_wall_time_s']:.2f}s/trial | DNp01={cm['DNp01_giant_fiber_max_hz']:.1f}, "
            f"TTMn={cm['TTMn_jump_motor_max_hz']:.1f}, pIP10={cm['pIP10_song_dn_max_hz']:.1f}, "
            f"MN9={cm['MN9_mean_hz']:.1f}, aBN1={cm['aBN1_max_hz']:.1f}",
            flush=True,
        )

    # Sugar + Bitter co-stimulation check (n=10 seeds)
    costim_hit, costim_cached = _load_ckpt(ckpt_dir, "sugar_bitter_co_stimulation", ckpt_meta)
    if costim_hit:
        costim_agg = _agg_from_jsonable(costim_cached["costim_agg"])
        mn9_suppression = costim_cached["mn9_suppression"]
        print(
            f"[male_cns] [ckpt] Loaded sugar_bitter_co_stimulation: MN9 "
            f"{mn9_suppression['pre_lesion_hz']:.1f} -> {mn9_suppression['post_lesion_hz']:.1f} Hz "
            f"(suppression={mn9_suppression['reduction_pct']:.2f}% +/- {mn9_suppression['reduction_pct_ci95_half']:.2f}%)",
            flush=True,
        )
    else:
        print(f"[male_cns] Running n={len(seeds_main)} trials: sugar_bitter_co_stimulation ...", flush=True)
        costim_stimuli = [
            PoissonStimulus(pops["sugar"], rate_hz=180.0),
            PoissonStimulus(pops["bitter"], rate_hz=150.0),
        ]
        costim_indices = np.concatenate([pops["sugar"], pops["bitter"]])
        costim_trials = run_scenario_trials(
            costim_stimuli, seeds=seeds_main, dt=dt_ms, w_syn_scale=SCALE_MALE_TO_FEMALE
        )
        costim_agg = aggregate_trials(costim_trials, idx_info, costim_indices)
        mn9_suppression = _compute_reduction_ci(
            main_aggs["sugar_feeding_per_male"]["per_trial_markers"]["MN9_mean_hz"],
            costim_agg["per_trial_markers"]["MN9_mean_hz"],
        )
        _save_ckpt(
            ckpt_dir,
            "sugar_bitter_co_stimulation",
            {"costim_agg": _agg_to_jsonable(costim_agg), "mn9_suppression": mn9_suppression},
            ckpt_meta,
        )
        print(
            f"    -> Sugar+Bitter MN9: {mn9_suppression['pre_lesion_hz']:.1f} -> "
            f"{mn9_suppression['post_lesion_hz']:.1f} Hz "
            f"(suppression={mn9_suppression['reduction_pct']:.2f}% +/- {mn9_suppression['reduction_pct_ci95_half']:.2f}%)",
            flush=True,
        )

    # Matched Female FlyWire v783 Courtship Sex-Divergence Benchmark (n=10 seeds)
    fc_hit, fc_cached = _load_ckpt(ckpt_dir, "female_courtship_match", ckpt_meta)
    if fc_hit:
        female_courtship_match = fc_cached
        print("[male_cns] [ckpt] Loaded female_courtship_match from checkpoint.", flush=True)
    else:
        print(f"[male_cns] Running n={len(seeds_main)} trials: matched Female FlyWire v783 courtship stimulus ...", flush=True)
        female_courtship_match = run_female_matched_courtship(
            data_dir=data_dir, seeds=seeds_main, duration_ms=duration_ms, dt_ms=dt_ms, bin_ms=bin_ms
        )
        _save_ckpt(ckpt_dir, "female_courtship_match", female_courtship_match, ckpt_meta)
        if female_courtship_match is not None:
            print(
                f"    -> Female matched courtship: spikes={female_courtship_match['total_spikes']['mean']:.0f}, "
                f"pC1={female_courtship_match['pC1_cluster_mean_hz']['mean']:.2f} Hz, pIP10=0.0 Hz (absent)",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # Scenario 8: 3 Targeted Whole-CNS Causal Lesions (n=10 seeds each)
    # -----------------------------------------------------------------------
    lesion_defs = [
        {
            "id": "lesion_a_cervical_neck_transection",
            "name_pt": "Lesão A: Transecção Cervical Virtual (out_descending silenciado na Fuga Visual)",
            "name_en": "Lesion A: Virtual Cervical Neck Transection (out_descending silenced during Visual Looming)",
            "base_scenario_id": "visual_looming_escape_whole_body",
            "silenced_target": "out_descending",
            "silenced_region": "out_descending",
            "downstream_regions": [
                "vnc_wing_motor_song",
                "vnc_leg_t2_meso",
                "vnc_wing_tectulum",
                "cb_ventrolateral_protocerebrum",
                "vp_lobula_columnar",
            ],
            "canonical_keys": ["TTMn_jump_motor_max_hz", "DLMn_wing_motor_mean_hz"],
        },
        {
            "id": "lesion_b_courtship_command_silencing",
            "name_pt": "Lesão B: Silenciamento do Comando de Cortejo (pC1 + pIP10)",
            "name_en": "Lesion B: Courtship Command Silencing (pC1 + pIP10)",
            "base_scenario_id": "male_courtship_song_cascade",
            "silenced_target": "pC1_plus_pIP10",
            "silenced_region": "cb_superior_protocerebrum",
            "downstream_regions": [
                "vnc_wing_motor_song",
                "vnc_wing_tectulum",
                "vnc_ascending_tracts",
            ],
            "canonical_keys": [
                "TN1_song_cpg_mean_hz",
                "dPR1_song_cpg_max_hz",
                "vMS_song_cpg_mean_hz",
                "wing_song_MN_mean_hz",
            ],
        },
        {
            "id": "lesion_c_ascending_feedback_silencing",
            "name_pt": "Lesão C: Silenciamento do Retorno Ascendente do VNC (vnc_ascending_tracts)",
            "name_en": "Lesion C: VNC Ascending Body-State Feedback Silencing (vnc_ascending_tracts)",
            "base_scenario_id": "vnc_leg_locomotion_feedback",
            "silenced_target": "vnc_ascending_tracts",
            "silenced_region": "vnc_ascending_tracts",
            "downstream_regions": [
                "cb_ventrolateral_protocerebrum",
                "cb_gnathal_sez",
                "cb_inferior_posterior_central",
            ],
            "canonical_keys": [],
        },
    ]

    sdef_by_id = {s["id"]: s for s in scenario_defs}
    lesions_results: List[Dict[str, Any]] = []
    lesion_region_delta_full: Dict[str, Dict[str, Any]] = {}
    lesion_region_delta_viewer: Dict[str, Dict[str, Any]] = {}

    for ldef in lesion_defs:
        stage_name = f"lesion_{ldef['id']}"
        l_hit, l_cached = _load_ckpt(ckpt_dir, stage_name, ckpt_meta)
        if l_hit:
            print(f"[male_cns] [ckpt] Loaded {ldef['id']} from checkpoint.", flush=True)
            lesion_entry = l_cached
        else:
            base_id = ldef["base_scenario_id"]
            starget = ldef["silenced_target"]
            smask = idx_info["silencing_masks"][starget]
            # Verify strict disjointness between stimulated and silenced populations
            overlap = int(np.sum(smask[sdef_by_id[base_id]["stim_indices"]]))
            if overlap != 0:
                raise RuntimeError(
                    f"Lesion {ldef['id']} violates disjointness: {overlap} stimulated neurons are silenced!"
                )

            print(
                f"[male_cns] Running n={len(seeds_main)} lesion trials: {ldef['id']} "
                f"(silencing {int(smask.sum())} neurons, overlap=0)...",
                flush=True,
            )
            ltrials = run_scenario_trials(
                sdef_by_id[base_id]["stimuli"],
                seeds=seeds_main,
                dt=dt_ms,
                w_syn_scale=SCALE_MALE_TO_FEMALE,
                silenced_mask=smask,
            )
            lagg = aggregate_trials(ltrials, idx_info, sdef_by_id[base_id]["stim_indices"])
            base_agg = main_aggs[base_id]

            ds_effects: Dict[str, Any] = {}
            for dreg in ldef["downstream_regions"]:
                ri = region_to_idx[dreg]
                ds_effects[dreg] = _compute_reduction_ci(
                    base_agg["per_trial_reg_rates"][:, ri],
                    lagg["per_trial_reg_rates"][:, ri],
                )

            can_effects: Dict[str, Any] = {}
            for ck in ldef["canonical_keys"]:
                can_effects[ck] = _compute_reduction_ci(
                    base_agg["per_trial_markers"][ck],
                    lagg["per_trial_markers"][ck],
                )

            lesion_entry = {
                "id": ldef["id"],
                "name_pt": ldef["name_pt"],
                "name_en": ldef["name_en"],
                "base_scenario_id": base_id,
                "silenced_target": starget,
                "silenced_region": ldef["silenced_region"],
                "silenced_neuron_count": int(smask.sum()),
                "stim_silenced_overlap": 0,
                "downstream_effects": ds_effects,
                "canonical_neuron_effects": can_effects,
            }
            _save_ckpt(ckpt_dir, stage_name, lesion_entry, ckpt_meta)

        for dreg, eff in lesion_entry["downstream_effects"].items():
            if dreg not in lesion_region_delta_full:
                lesion_region_delta_full[dreg] = eff
        lesions_results.append(lesion_entry)

    for rid in region_ids:
        if rid in lesion_region_delta_full:
            eff = lesion_region_delta_full[rid]
            red_norm = float(np.clip(eff["reduction_pct"] / 100.0, 0.0, 1.0))
            lesion_region_delta_viewer[rid] = {
                "mean_hz": eff["post_lesion_hz"],
                "std_hz": 0.0,
                "ci95_half_hz": eff["post_lesion_ci95_half_hz"],
                "active_frac": round(red_norm, 5),
                "peak_hz": eff["pre_lesion_hz"],
                "onset_ms": None,
                "norm": round(red_norm, 5),
            }
        elif rid in ("out_descending", "vnc_ascending_tracts"):
            lesion_region_delta_viewer[rid] = {
                "mean_hz": 0.0,
                "std_hz": 0.0,
                "ci95_half_hz": 0.0,
                "active_frac": 1.0,
                "peak_hz": 0.0,
                "onset_ms": None,
                "norm": 1.0,
            }
        else:
            lesion_region_delta_viewer[rid] = {
                "mean_hz": 0.0,
                "std_hz": 0.0,
                "ci95_half_hz": 0.0,
                "active_frac": 0.0,
                "peak_hz": 0.0,
                "onset_ms": None,
                "norm": 0.0,
            }

    lesion_canonical_markers = {
        "TTMn_lesion_a_drop_pct": lesions_results[0]["canonical_neuron_effects"]["TTMn_jump_motor_max_hz"]["reduction_pct"],
        "DLMn_lesion_a_drop_pct": lesions_results[0]["canonical_neuron_effects"]["DLMn_wing_motor_mean_hz"]["reduction_pct"],
        "vnc_wing_lesion_a_drop_pct": lesions_results[0]["downstream_effects"]["vnc_wing_motor_song"]["reduction_pct"],
        "brain_VLP_lesion_a_preserved_pct": round(
            100.0 - lesions_results[0]["downstream_effects"]["cb_ventrolateral_protocerebrum"]["reduction_pct"], 2
        ),
        "TN1_lesion_b_drop_pct": lesions_results[1]["canonical_neuron_effects"]["TN1_song_cpg_mean_hz"]["reduction_pct"],
        "wing_MN_lesion_b_drop_pct": lesions_results[1]["canonical_neuron_effects"]["wing_song_MN_mean_hz"]["reduction_pct"],
        "VLP_lesion_c_drop_pct": lesions_results[2]["downstream_effects"]["cb_ventrolateral_protocerebrum"]["reduction_pct"],
        "SEZ_lesion_c_drop_pct": lesions_results[2]["downstream_effects"]["cb_gnathal_sez"]["reduction_pct"],
    }

    # -----------------------------------------------------------------------
    # Parameter Sensitivity Sweep: w_syn +/- 20% (n=5 seeds on 3 core circuits)
    # -----------------------------------------------------------------------
    core_sens_defs = [
        (
            "visual_looming_escape_whole_body",
            sdef_by_id["visual_looming_escape_whole_body"]["stimuli"],
            pops["visual"],
        ),
        (
            "male_courtship_song_cascade",
            sdef_by_id["male_courtship_song_cascade"]["stimuli"],
            pops["courtship"],
        ),
        (
            "olfactory_food_attraction_male",
            sdef_by_id["olfactory_food_attraction_male"]["stimuli"],
            pops["olfactory"],
        ),
    ]

    w_syn_sweep: Dict[str, Any] = {}
    w_minus_mv = round(CALIBRATED_W_SYN_MV * 0.8, 4)
    w_plus_mv = round(CALIBRATED_W_SYN_MV * 1.2, 4)
    k_nom = f"w_syn_{CALIBRATED_W_SYN_MV:.4f}_mV_nominal"
    k_minus = f"w_syn_{w_minus_mv:.4f}_mV_minus20pct"
    k_plus = f"w_syn_{w_plus_mv:.4f}_mV_plus20pct"

    for sc_id, sc_stim, sc_idx in core_sens_defs:
        sens_stage = f"sensitivity_{sc_id}"
        s_hit, s_cached = _load_ckpt(ckpt_dir, sens_stage, ckpt_meta)
        if s_hit:
            print(f"[sensitivity] [ckpt] Loaded {sc_id} from checkpoint.", flush=True)
            w_syn_sweep[sc_id] = s_cached
            continue

        nom_5_summary = main_aggs[sc_id].get("nom_5_summary")
        if nom_5_summary is None:
            nom_trials_5 = run_scenario_trials(
                sc_stim, seeds=seeds_sens, dt=dt_ms, w_syn_scale=SCALE_MALE_TO_FEMALE
            )
            nom_agg = aggregate_trials(nom_trials_5, idx_info, sc_idx)
            nom_5_summary = {
                "total_spikes_mean": nom_agg["total_spikes_mean"],
                "canonical_markers": nom_agg["canonical_markers"],
                "canonical_markers_ci95": nom_agg["canonical_markers_ci95"],
                "region_mean_hz": {r: nom_agg["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids},
            }

        nom_vec = np.array(
            [nom_5_summary["region_mean_hz"][r] for r in region_ids], dtype=np.float64
        )

        w_entries: Dict[str, Any] = {
            k_nom: {
                "w_syn_mv": CALIBRATED_W_SYN_MV,
                "relative_scale": 1.0,
                "effective_scale_vs_flywire": round(SCALE_MALE_TO_FEMALE, 5),
                "pearson_r_vs_nominal": 1.0,
                "mae_hz_vs_nominal": 0.0,
                "total_spikes_mean": nom_5_summary["total_spikes_mean"],
                "canonical_markers": nom_5_summary["canonical_markers"],
                "canonical_markers_ci95": nom_5_summary["canonical_markers_ci95"],
                "region_mean_hz": nom_5_summary["region_mean_hz"],
            }
        }

        for label, rel_scale, w_mv in [
            (k_minus, 0.8, w_minus_mv),
            (k_plus, 1.2, w_plus_mv),
        ]:
            print(f"[sensitivity] {sc_id} | {label} (n={len(seeds_sens)})...", flush=True)
            eff_scale = SCALE_MALE_TO_FEMALE * rel_scale
            tr = run_scenario_trials(sc_stim, seeds=seeds_sens, dt=dt_ms, w_syn_scale=eff_scale)
            ag = aggregate_trials(tr, idx_info, sc_idx)
            vec = np.array(
                [ag["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids], dtype=np.float64
            )
            w_entries[label] = {
                "w_syn_mv": w_mv,
                "relative_scale": rel_scale,
                "effective_scale_vs_flywire": round(eff_scale, 5),
                "pearson_r_vs_nominal": round(pearson_r(nom_vec, vec), 5),
                "mae_hz_vs_nominal": round(float(np.mean(np.abs(vec - nom_vec))), 4),
                "total_spikes_mean": ag["total_spikes_mean"],
                "canonical_markers": ag["canonical_markers"],
                "canonical_markers_ci95": ag["canonical_markers_ci95"],
                "region_mean_hz": {r: ag["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids},
            }

        w_syn_sweep[sc_id] = w_entries
        _save_ckpt(ckpt_dir, sens_stage, w_entries, ckpt_meta)

    all_w_minus_r = [v[k_minus]["pearson_r_vs_nominal"] for v in w_syn_sweep.values()]
    all_w_plus_r = [v[k_plus]["pearson_r_vs_nominal"] for v in w_syn_sweep.values()]

    sensitivity_section = {
        "n_trials": len(seeds_sens),
        "seeds": list(seeds_sens),
        "core_scenarios": [x[0] for x in core_sens_defs],
        "nominal_w_syn_mv": CALIBRATED_W_SYN_MV,
        "summary": {
            "w_syn_minus20pct_mean_pearson_r": round(float(np.mean(all_w_minus_r)), 5),
            "w_syn_plus20pct_mean_pearson_r": round(float(np.mean(all_w_plus_r)), 5),
        },
        "calibration_check": calibration_check,
        "w_syn_sweep": w_syn_sweep,
    }

    # -----------------------------------------------------------------------
    # Female FlyWire v783 vs. Male CNS v1.0 Quantitative Comparison Summary
    # -----------------------------------------------------------------------
    female_vs_male: Dict[str, Any] = {}
    if female_exp_path.exists():
        fexp_json = json.loads(female_exp_path.read_text(encoding="utf-8"))
        f_by_id = {e["id"]: e for e in fexp_json.get("experiments", [])}
        m_vis = main_aggs["visual_looming_escape_whole_body"]
        m_sug = main_aggs["sugar_feeding_per_male"]
        m_olf = main_aggs["olfactory_food_attraction_male"]
        m_grm = main_aggs["antennal_grooming_whole_cns"]
        m_crt = main_aggs["male_courtship_song_cascade"]
        m_bas = main_aggs["baseline_spontaneous"]

        female_vs_male = {
            "baseline_spontaneous": {
                "female_total_spikes": f_by_id["baseline_spontaneous"]["total_spikes_mean"],
                "male_total_spikes": m_bas["total_spikes_mean"],
            },
            "visual_looming_escape": {
                "female_DNp01_max_hz": f_by_id["visual_looming_escape"]["canonical_markers"]["DNp01_giant_fiber_max_hz"],
                "male_DNp01_max_hz": m_vis["canonical_markers"]["DNp01_giant_fiber_max_hz"],
                "male_VNC_TTMn_jump_max_hz": m_vis["canonical_markers"]["TTMn_jump_motor_max_hz"],
                "male_VNC_DLMn_wing_mean_hz": m_vis["canonical_markers"]["DLMn_wing_motor_mean_hz"],
            },
            "sugar_feeding_per": {
                "female_MN9_hz": f_by_id["sugar_feeding_per"]["canonical_markers"]["MN9_hz"],
                "male_MN9_mean_hz": m_sug["canonical_markers"]["MN9_mean_hz"],
                "male_MN9_max_hz": m_sug["canonical_markers"]["MN9_max_hz"],
                "female_bitter_suppression_pct": f_by_id["bitter_avoidance"]["co_stimulation"]["MN9_suppression"]["reduction_pct"],
                "male_bitter_suppression_pct": mn9_suppression["reduction_pct"],
            },
            "olfactory_food_attraction": {
                "female_total_spikes": f_by_id["olfactory_food_attraction"]["total_spikes_mean"],
                "male_total_spikes": m_olf["total_spikes_mean"],
                "female_AL_hz": f_by_id["olfactory_food_attraction"]["regions"]["olf_antennal_lobe"]["mean_firing_rate_hz"],
                "male_AL_hz": m_olf["regions_full"]["olf_antennal_lobe"]["mean_firing_rate_hz"],
                "female_KC_hz": f_by_id["olfactory_food_attraction"]["regions"]["mb_kenyon_cells"]["mean_firing_rate_hz"],
                "male_KC_hz": m_olf["regions_full"]["mb_kenyon_cells"]["mean_firing_rate_hz"],
                "female_LH_hz": f_by_id["olfactory_food_attraction"]["regions"]["olf_lateral_horn"]["mean_firing_rate_hz"],
                "male_LH_hz": m_olf["regions_full"]["olf_lateral_horn"]["mean_firing_rate_hz"],
                "female_MBON_hz": f_by_id["olfactory_food_attraction"]["regions"]["mb_output_neurons"]["mean_firing_rate_hz"],
                "male_MBON_hz": m_olf["regions_full"]["mb_output_neurons"]["mean_firing_rate_hz"],
            },
            "antennal_grooming": {
                "female_aBN1_hz": f_by_id["antennal_grooming"]["canonical_markers"]["aBN1_hz"],
                "male_aBN1_max_hz": m_grm["canonical_markers"]["aBN1_max_hz"],
                "female_aDN1_hz": f_by_id["antennal_grooming"]["canonical_markers"]["aDN1_hz"],
                "male_aDN1_max_hz": m_grm["canonical_markers"]["aDN1_max_hz"],
                "female_aDN2_hz": f_by_id["antennal_grooming"]["canonical_markers"]["aDN2_hz"],
                "male_aDN2_max_hz": m_grm["canonical_markers"]["aDN2_max_hz"],
                "male_VNC_T1_leg_hz": m_grm["regions_full"]["vnc_leg_t1_pro"]["mean_firing_rate_hz"],
            },
            "courtship_sex_divergence": {
                "male_pC1_mean_hz": m_crt["canonical_markers"]["pC1_cluster_mean_hz"],
                "male_pIP10_max_hz": m_crt["canonical_markers"]["pIP10_song_dn_max_hz"],
                "male_dPR1_max_hz": m_crt["canonical_markers"]["dPR1_song_cpg_max_hz"],
                "male_TN1_mean_hz": m_crt["canonical_markers"]["TN1_song_cpg_mean_hz"],
                "male_wing_song_MN_mean_hz": m_crt["canonical_markers"]["wing_song_MN_mean_hz"],
                "female_matched_response": female_courtship_match,
            },
        }

    # -----------------------------------------------------------------------
    # Assemble Full & Viewer JSON Outputs
    # -----------------------------------------------------------------------
    now_utc = datetime.now(timezone.utc).isoformat()
    total_wall = round(time.perf_counter() - t_suite, 2)

    full_experiments: List[Dict[str, Any]] = []
    viewer_experiments: List[Dict[str, Any]] = []

    for sdef in scenario_defs:
        sid = sdef["id"]
        agg = main_aggs[sid]

        full_entry: Dict[str, Any] = {
            "id": sid,
            "name_pt": sdef["name_pt"],
            "name_en": sdef["name_en"],
            "description_pt": sdef["description_pt"],
            "biological_hypothesis_en": sdef["biological_hypothesis_en"],
            "experiment_type": sdef["experiment_type"],
            "stimulated_regions": sdef["stimulated_regions"],
            "stimulated_neuron_count": int(len(sdef["stim_indices"])),
            "stimulation_criteria": sdef["criteria"],
            "stimulus_rate_hz": sdef["rate_hz"],
            "duration_ms": duration_ms,
            "dt_ms": dt_ms,
            "bin_ms": bin_ms,
            "n_trials": len(seeds_main),
            "seeds": list(seeds_main),
            "total_spikes_mean": agg["total_spikes_mean"],
            "total_spikes_ci95_half": agg["total_spikes_ci95_half"],
            "total_active_neurons_mean": agg["total_active_neurons_mean"],
            "mean_wall_time_s": agg["mean_wall_time_s"],
            "regions": agg["regions_full"],
            "canonical_markers": agg["canonical_markers"],
            "canonical_markers_ci95": agg["canonical_markers_ci95"],
            "top_downstream_neurons": agg["top_downstream_neurons"],
        }

        extra_viewer: Dict[str, Any] = {
            "biological_hypothesis_en": sdef["biological_hypothesis_en"],
            "top_downstream_neurons": agg["top_downstream_neurons"][:8],
            "canonical_markers_ci95": agg["canonical_markers_ci95"],
        }

        if sid == "visual_looming_escape_whole_body":
            cascade_regs = [
                "ol_visual_sensory",
                "ol_medulla_lobula_plate",
                "vp_lobula_columnar",
                "out_descending",
                "vnc_wing_motor_song",
                "vnc_leg_t2_meso",
            ]
            cascade_lat = {r: agg["regions_full"][r]["onset_latency_ms"] for r in cascade_regs}
            full_entry["latency_cascade_ms"] = cascade_lat
            extra_viewer["latency_cascade_ms"] = cascade_lat

        if sid == "male_courtship_song_cascade" and female_courtship_match is not None:
            full_entry["female_sex_divergence_comparison"] = female_courtship_match
            extra_viewer["female_sex_divergence_comparison"] = female_courtship_match

        if sid == "sugar_feeding_per_male":
            co_payload = {
                "protocol": f"Sugar GRNs ({len(pops['sugar'])} LB3, 180 Hz) + Bitter GRNs ({len(pops['bitter'])} LB1a-e, 150 Hz)",
                "n_trials": len(seeds_main),
                "MN9_suppression": mn9_suppression,
                "total_spikes_mean": costim_agg["total_spikes_mean"],
                "canonical_markers": costim_agg["canonical_markers"],
                "canonical_markers_ci95": costim_agg["canonical_markers_ci95"],
            }
            full_entry["co_stimulation"] = co_payload
            extra_viewer["co_stimulation"] = co_payload

        full_experiments.append(full_entry)

        spec = ExperimentSpec(
            id=sid,
            name_en=sdef["name_en"],
            name_pt=sdef["name_pt"],
            description_pt=sdef["description_pt"],
            experiment_type=sdef["experiment_type"],
            stimulated_regions=sdef["stimulated_regions"],
            recorded_regions=region_ids,
            stimulus_protocol={
                "rate_hz": sdef["rate_hz"],
                "stimulated_neuron_count": int(len(sdef["stim_indices"])),
                "criteria": sdef["criteria"],
                "duration_ms": duration_ms,
                "dt_ms": dt_ms,
                "n_trials": len(seeds_main),
                "seeds": list(seeds_main),
            },
            timeseries_file=None,
            metrics={
                "total_spikes_mean": agg["total_spikes_mean"],
                "total_spikes_ci95_half": agg["total_spikes_ci95_half"],
                "total_active_neurons_mean": agg["total_active_neurons_mean"],
                "canonical_markers": agg["canonical_markers"],
                "region_activity": agg["regions_viewer"],
            },
            extra=extra_viewer,
        )
        viewer_experiments.append(spec.__dict__)

    # Add Scenario 8: virtual_lesions_cns_bottleneck
    total_silenced = sum(l["silenced_neuron_count"] for l in lesions_results)
    lesion_full_entry = {
        "id": "virtual_lesions_cns_bottleneck",
        "name_pt": "Lesões Virtuais em Gargalos do SNC Completo (3 Ablações Causais)",
        "name_en": "Whole-CNS Bottleneck Virtual Lesions (3 Causal Ablations)",
        "description_pt": "Silenciamento causal das sinapses eferentes em 3 gargalos cérebro-VNC: Transecção Cervical (out_descending), Comando de Cortejo (pC1 + pIP10) e Retorno Ascendente do VNC (vnc_ascending_tracts).",
        "biological_hypothesis_en": "Silencing Brain-VNC bottlenecks causally abolishes VNC escape motor output while preserving Brain vision (Lesion A), attenuates VNC wing-song CPGs (Lesion B), and disrupts body-state ascending feedback into Brain SEZ/VLP (Lesion C).",
        "experiment_type": "ablation",
        "stimulated_regions": ["out_descending", "cb_superior_protocerebrum", "vnc_ascending_tracts"],
        "stimulated_neuron_count": int(total_silenced),
        "stimulation_criteria": f"3 causal whole-CNS silencing lesions (outgoing synapses = 0 mV, n={len(seeds_main)} seeds): out_descending, pC1+pIP10, vnc_ascending_tracts",
        "stimulus_rate_hz": 0.0,
        "duration_ms": duration_ms,
        "dt_ms": dt_ms,
        "bin_ms": bin_ms,
        "n_trials": len(seeds_main),
        "seeds": list(seeds_main),
        "total_spikes_mean": 0.0,
        "total_active_neurons_mean": 0.0,
        "mean_wall_time_s": 0.0,
        "regions": lesion_region_delta_viewer,
        "canonical_markers": lesion_canonical_markers,
        "lesions": lesions_results,
    }
    full_experiments.append(lesion_full_entry)

    lesion_spec = ExperimentSpec(
        id="virtual_lesions_cns_bottleneck",
        name_en=lesion_full_entry["name_en"],
        name_pt=lesion_full_entry["name_pt"],
        description_pt=lesion_full_entry["description_pt"],
        experiment_type="ablation",
        stimulated_regions=lesion_full_entry["stimulated_regions"],
        recorded_regions=region_ids,
        stimulus_protocol={
            "rate_hz": 0.0,
            "stimulated_neuron_count": int(total_silenced),
            "criteria": lesion_full_entry["stimulation_criteria"],
            "duration_ms": duration_ms,
            "dt_ms": dt_ms,
            "n_trials": len(seeds_main),
            "seeds": list(seeds_main),
        },
        timeseries_file=None,
        metrics={
            "total_spikes_mean": 0.0,
            "total_active_neurons_mean": 0.0,
            "canonical_markers": lesion_canonical_markers,
            "region_activity": lesion_region_delta_viewer,
        },
        extra={
            "biological_hypothesis_en": lesion_full_entry["biological_hypothesis_en"],
            "top_downstream_neurons": [],
            "lesions": lesions_results,
        },
    )
    viewer_experiments.append(lesion_spec.__dict__)

    # Validate every viewer experiment against ExperimentSpec
    for exp_dict in viewer_experiments:
        ExperimentSpec.from_dict(exp_dict)

    full_payload = {
        "schema_version": SCHEMA_VERSION,
        "atlas_id": "male_cns_v1",
        "generated_at_utc": now_utc,
        "total_wall_time_s": total_wall,
        "model_parameters": {
            "reference": "Shiu et al. (2024, Nature) Whole-CNS Drosophila LIF model adapted to Janelia FlyEM Male CNS v1.0",
            "n_neurons_simulated": n_sim,
            "n_signed_edges_simulated": csr.n_edges,
            "n_regions": n_regions,
            "v_rest_mv": -52.0,
            "v_reset_mv": -52.0,
            "v_thresh_mv": -45.0,
            "t_mbr_ms": 20.0,
            "tau_syn_ms": 5.0,
            "t_rfc_ms": 2.2,
            "t_dly_ms": 1.8,
            "w_syn_raw_flywire_mv": BASE_W_SYN_MV,
            "scale_male_to_female": SCALE_MALE_TO_FEMALE,
            "w_syn_mv": CALIBRATED_W_SYN_MV,
            "f_poi": 250.0,
            "duration_ms": duration_ms,
            "dt_ms": dt_ms,
            "bin_ms": bin_ms,
            "n_trials": len(seeds_main),
            "seeds": list(seeds_main),
            "ci95_method": "Student-t (df=n-1, two-tailed alpha=0.05)",
            "neurotransmitter_polarity": nt_summary,
        },
        "region_ids": region_ids,
        "experiments": full_experiments,
        "sensitivity_analysis": sensitivity_section,
        "female_vs_male_comparison": female_vs_male,
    }

    viewer_payload = {
        "schema_version": SCHEMA_VERSION,
        "atlas_id": "male_cns_v1",
        "generated_at_utc": now_utc,
        "model_reference": "Shiu et al. (2024, Nature) Whole-CNS LIF model (w_syn=0.1528 mV synapse-capture normalized)",
        "n_trials": len(seeds_main),
        "ci95_method": "Student-t (df=9, t=2.262157)",
        "experiments": viewer_experiments,
        "sensitivity_summary": {
            "n_trials": sensitivity_section["n_trials"],
            "nominal_w_syn_mv": CALIBRATED_W_SYN_MV,
            "summary": sensitivity_section["summary"],
            "w_syn_sweep_pearson_r": {
                k: {
                    "minus20pct": v[k_minus]["pearson_r_vs_nominal"],
                    "plus20pct": v[k_plus]["pearson_r_vs_nominal"],
                }
                for k, v in w_syn_sweep.items()
            },
        },
    }

    full_out_path.parent.mkdir(parents=True, exist_ok=True)
    with full_out_path.open("w", encoding="utf-8") as f:
        json.dump(full_payload, f, ensure_ascii=False, indent=2)

    viewer_out_path.parent.mkdir(parents=True, exist_ok=True)
    with viewer_out_path.open("w", encoding="utf-8") as f:
        json.dump(viewer_payload, f, ensure_ascii=False, indent=2)

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        print(f"[male_cns] Cleaned up incremental checkpoint dir: {ckpt_dir}", flush=True)

    print(
        f"[male_cns] Completed full suite in {total_wall:.2f}s.\n"
        f"  Full JSON:   {full_out_path} ({full_out_path.stat().st_size:,} bytes)\n"
        f"  Viewer JSON: {viewer_out_path} ({viewer_out_path.stat().st_size:,} bytes)",
        flush=True,
    )
    return full_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Janelia FlyEM Male CNS v1.0 n=10 whole-CNS LIF experiments & sensitivity suite."
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Root data directory.")
    parser.add_argument("--viewer-out", type=str, default=None, help="Viewer experiments.json output path.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_ROOT
    viewer_out = Path(args.viewer_out) if args.viewer_out else DEFAULT_VIEWER_OUT

    run_full_suite(data_dir=data_dir, viewer_out_path=viewer_out)


if __name__ == "__main__":
    main()
