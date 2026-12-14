"""
Whole-Brain FlyWire v783 Stochastic LIF Experiments & Sensitivity Suite
(`BrainAtlas/run_experiments.py`).

Runs all 8 whole-brain biophysical scenarios across n=10 stochastic seeds
(500 ms, dt=0.2 ms, 2 ms bins) with Student-t 95% confidence intervals,
plus a parameter sensitivity (w_syn +/-20%) and timestep convergence
(dt=0.1 ms vs 0.2 ms) suite across 5 core circuits (n=5 seeds).

Outputs:
  - <data_dir>/brain_atlas/flywire_v783_experiments.json
  - BrainAtlasViewer/data/atlases/flywire_v783/experiments.json

Usage:
  python -m BrainAtlas.run_experiments [--data-dir <path>]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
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
DEFAULT_DATA_ROOT = Path(os.environ.get("FLYWIRE_ATLAS_DATA_DIR", str(REPO_ROOT / "data")))
DEFAULT_CONNECTIVITY = Path(
    os.environ.get(
        "FLYWIRE_CONNECTIVITY_PARQUET",
        str(DEFAULT_DATA_ROOT / "flywire" / "Connectivity_783.parquet"),
    )
)
DEFAULT_COMPLETENESS = Path(
    os.environ.get(
        "FLYWIRE_COMPLETENESS_CSV",
        str(DEFAULT_DATA_ROOT / "flywire" / "Completeness_783.csv"),
    )
)
DEFAULT_VIEWER_OUT = (
    REPO_ROOT / "BrainAtlasViewer" / "data" / "atlases" / "flywire_v783" / "experiments.json"
)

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

# ---------------------------------------------------------------------------
# Canonical Shiu et al. (2024, Nature) FlyWire v783 Neuron IDs
# ---------------------------------------------------------------------------
SHIU_SUGAR_RIGHT_IDS = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]
SHIU_SUGAR_LEFT_IDS = [
    720575940620589838, 720575940631147148, 720575940608305161, 720575940629388135,
    720575940630968335, 720575940606801282, 720575940617398502, 720575940616167218,
    720575940620296641, 720575940627961104,
]
SHIU_BITTER_IDS = [
    720575940621778381, 720575940602353632, 720575940617094208, 720575940619197093,
    720575940626287336, 720575940618600651, 720575940627692048, 720575940630195909,
    720575940646212996, 720575940610483162, 720575940645743412, 720575940627578156,
    720575940622298631, 720575940621008895, 720575940629146711, 720575940610259370,
    720575940610481370, 720575940619028208, 720575940614281266, 720575940613061118,
    720575940604027168,
]
SHIU_JON_CE_IDS = [
    720575940619341105, 720575940630122015, 720575940611061526, 720575940615848788,
    720575940628444667, 720575940627941431, 720575940632449619, 720575940650244342,
    720575940631866508, 720575940638681845, 720575940628978450, 720575940609522461,
    720575940621442224, 720575940602506208, 720575940629022149, 720575940627109991,
    720575940630020111, 720575940615986459, 720575940618684481, 720575940620382889,
    720575940630080071, 720575940626565455, 720575940630319671, 720575940602720940,
    720575940630564179, 720575940637632419, 720575940615809349, 720575940626042149,
    720575940637054835, 720575940602132509, 720575940614188149, 720575940616951124,
    720575940628101126, 720575940629055721, 720575940616589878, 720575940622449388,
    720575940614427195, 720575940625797617, 720575940638664437, 720575940618467195,
    720575940621729757, 720575940613971485, 720575940627585688, 720575940629650997,
    720575940630059847, 720575940608742409, 720575940614351477, 720575940633153375,
    720575940622937528, 720575940604753437, 720575940611783464, 720575940618599872,
    720575940609541917, 720575940637410869, 720575940630070343, 720575940621397417,
    720575940614035485, 720575940610018266, 720575940626307902, 720575940634634606,
    720575940614060829, 720575940624799290, 720575940641921421, 720575940623298559,
    720575940625559358, 720575940629138959, 720575940621625597, 720575940625962568,
    720575940632767383, 720575940624915230,
]
SHIU_JON_F_IDS = [
    720575940606239243, 720575940626956777, 720575940604973746, 720575940622222856,
    720575940642517284, 720575940629719404, 720575940616613022, 720575940604299454,
    720575940615473186, 720575940622217992, 720575940606800341, 720575940629267498,
    720575940637366335, 720575940624224408, 720575940609543197, 720575940633364179,
    720575940629502009, 720575940606431189, 720575940625733960, 720575940638529525,
    720575940617524053, 720575940628935564, 720575940624308355, 720575940631170346,
    720575940627704375, 720575940625885512, 720575940614929245, 720575940647493241,
    720575940618888368, 720575940625087546, 720575940606657493, 720575940617273560,
    720575940640591861, 720575940639410035, 720575940621532413, 720575940627523584,
    720575940621521917, 720575940621097398, 720575940625915338, 720575940606222428,
    720575940627868471, 720575940622179497, 720575940608297774, 720575940614026269,
    720575940613012959, 720575940628100614, 720575940606611401, 720575940628649465,
    720575940610008217, 720575940623791152, 720575940625571240, 720575940634923621,
    720575940609530653, 720575940635968745, 720575940625703434, 720575940613105311,
    720575940629386819, 720575940623077389, 720575940625763015, 720575940628359017,
]
SHIU_JON_DM_IDS = [
    720575940630834171, 720575940622892988, 720575940621289537, 720575940641395163,
    720575940616064546, 720575940628978409, 720575940652566177, 720575940627493096,
    720575940619085397, 720575940635545310, 720575940645728803, 720575940629141775,
    720575940626557995, 720575940631098338, 720575940639904475, 720575940635067034,
]

CANONICAL_SINGLE_IDS = {
    "MN9": 720575940660219265,
    "aDN1": 720575940616185531,
    "aDN2": 720575940629806974,
    "aBN1": 720575940630907434,
}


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


# ---------------------------------------------------------------------------
# Population & Marker Indexing
# ---------------------------------------------------------------------------
def build_flywire_indices(
    parcellated_df: pd.DataFrame,
    completeness_csv: Path,
) -> Dict[str, Any]:
    comp = pd.read_csv(completeness_csv, index_col=0)
    n_sim = len(comp)
    comp_ids = comp.index.to_numpy(dtype=np.int64)
    root_to_sim = {int(rid): i for i, rid in enumerate(comp_ids)}

    region_ids = sorted(parcellated_df["region_id"].unique().tolist())
    region_to_idx = {rid: i for i, rid in enumerate(region_ids)}
    n_regions = len(region_ids)

    # Map each simulated neuron (0..n_sim-1) to its region index (-1 if unmapped)
    neuron_region_idx = np.full(n_sim, -1, dtype=np.int32)
    sim_to_row: Dict[int, Dict[str, Any]] = {}

    matched_df = parcellated_df[parcellated_df["completeness_idx"] >= 0]
    cidx_arr = matched_df["completeness_idx"].to_numpy(dtype=np.int64)
    ridx_arr = matched_df["region_id"].map(region_to_idx).to_numpy(dtype=np.int32)
    valid = (cidx_arr >= 0) & (cidx_arr < n_sim)
    neuron_region_idx[cidx_arr[valid]] = ridx_arr[valid]

    region_counts = np.bincount(
        neuron_region_idx[neuron_region_idx >= 0], minlength=n_regions
    ).astype(np.int32)

    # Lookup metadata for top downstream neuron reporting
    root_arr = matched_df["root_id"].to_numpy(dtype=np.int64)
    ctype_arr = matched_df["cell_type"].fillna("").astype(str).to_numpy()
    reg_arr = matched_df["region_id"].astype(str).to_numpy()
    side_arr = matched_df["side"].fillna("na").astype(str).to_numpy()
    for ci, rid, ct, rg, sd in zip(cidx_arr, root_arr, ctype_arr, reg_arr, side_arr):
        if 0 <= ci < n_sim:
            sim_to_row[int(ci)] = {
                "root_id": int(rid),
                "cell_type": ct,
                "region_id": rg,
                "side": sd,
            }

    def map_root_ids(id_list: Sequence[int]) -> np.ndarray:
        return np.array([root_to_sim[i] for i in id_list if i in root_to_sim], dtype=np.int32)

    # 1. Baseline: 5% reproducible sample across 5 sensory afferent regions
    sens_regs = [
        "ol_visual_sensory",
        "olf_sensory_receptors",
        "chemo_gustatory_sensory",
        "sens_mechano_auditory",
        "sens_ascending_body",
    ]
    sens_cidx = np.sort(
        matched_df.loc[matched_df["region_id"].isin(sens_regs), "completeness_idx"].to_numpy(dtype=np.int32)
    )
    rng_base = np.random.default_rng(783)
    base_n = int(round(0.05 * len(sens_cidx)))
    baseline_idx = np.sort(rng_base.choice(sens_cidx, size=base_n, replace=False)).astype(np.int32)

    # 2. Sugar GRNs (29 bilateral Shiu et al. 2024)
    sugar_idx = map_root_ids(SHIU_SUGAR_RIGHT_IDS + SHIU_SUGAR_LEFT_IDS)

    # 3. Bitter GRNs (20 Shiu et al. 2024)
    bitter_idx = map_root_ids(SHIU_BITTER_IDS)

    # 4. Visual looming: right-eye photoreceptors + right-eye L1/L2/L4 + right-eye T4a-d (10,720)
    right_m = matched_df[matched_df["side"] == "right"]
    vis_mask = (
        (right_m["region_id"] == "ol_visual_sensory")
        | right_m["cell_type"].isin(["L1", "L2", "L4"])
        | right_m["cell_type"].str.startswith("T4", na=False)
    )
    visual_idx = np.sort(right_m.loc[vis_mask, "completeness_idx"].unique().astype(np.int32))

    # 5. Olfactory food attraction: 365 ORNs
    olf_types = ["ORN_DM1", "ORN_DM2", "ORN_DM4", "ORN_VA2", "ORN_VM2", "ORN_VM5d", "ORN_DP1m"]
    olfactory_idx = np.sort(
        matched_df.loc[matched_df["cell_type"].isin(olf_types), "completeness_idx"].unique().astype(np.int32)
    )

    # 6. Antennal grooming: 145 Shiu et al. JON-CE + JON-F + JON-D_m
    grooming_idx = map_root_ids(SHIU_JON_CE_IDS + SHIU_JON_F_IDS + SHIU_JON_DM_IDS)

    # 7. Auditory & wind navigation: 844 JO-A*, JO-B*, JO-C*, JO-D*, JO-E*
    aud_mask = matched_df["cell_type"].str.startswith(("JO-A", "JO-B", "JO-C", "JO-D", "JO-E"), na=False)
    auditory_idx = np.sort(matched_df.loc[aud_mask, "completeness_idx"].unique().astype(np.int32))

    # Canonical marker indices
    markers = {
        "MN9": root_to_sim[CANONICAL_SINGLE_IDS["MN9"]],
        "aDN1": root_to_sim[CANONICAL_SINGLE_IDS["aDN1"]],
        "aDN2": root_to_sim[CANONICAL_SINGLE_IDS["aDN2"]],
        "aBN1": root_to_sim[CANONICAL_SINGLE_IDS["aBN1"]],
        "DNp01": np.sort(matched_df.loc[matched_df["cell_type"] == "DNp01", "completeness_idx"].to_numpy(dtype=np.int32)),
        "LC4": np.sort(matched_df.loc[matched_df["cell_type"] == "LC4", "completeness_idx"].to_numpy(dtype=np.int32)),
        "LPLC2": np.sort(matched_df.loc[matched_df["cell_type"] == "LPLC2", "completeness_idx"].to_numpy(dtype=np.int32)),
    }

    # Region silencing masks
    region_masks = {}
    for rid in ("vp_lobula_columnar", "olf_antennal_lobe", "cb_gnathal_sez"):
        mask = neuron_region_idx == region_to_idx[rid]
        region_masks[rid] = mask

    return {
        "n_sim": n_sim,
        "region_ids": region_ids,
        "region_to_idx": region_to_idx,
        "neuron_region_idx": neuron_region_idx,
        "region_counts": region_counts,
        "sim_to_row": sim_to_row,
        "populations": {
            "baseline": baseline_idx,
            "sugar": sugar_idx,
            "bitter": bitter_idx,
            "visual": visual_idx,
            "olfactory": olfactory_idx,
            "grooming": grooming_idx,
            "auditory": auditory_idx,
        },
        "markers": markers,
        "region_masks": region_masks,
    }


# ---------------------------------------------------------------------------
# Trial Aggregation & Canonical Marker Extraction
# ---------------------------------------------------------------------------
def extract_trial_markers(
    res: SimulationResult,
    markers: Dict[str, Any],
) -> Dict[str, float]:
    dur_s = res.duration_ms / 1000.0
    rates = res.spike_counts_per_neuron.astype(np.float64) / dur_s

    dnp01_rates = rates[markers["DNp01"]]
    lc4_rates = rates[markers["LC4"]]
    lplc2_rates = rates[markers["LPLC2"]]

    return {
        "MN9_hz": float(rates[markers["MN9"]]),
        "aDN1_hz": float(rates[markers["aDN1"]]),
        "aDN2_hz": float(rates[markers["aDN2"]]),
        "aBN1_hz": float(rates[markers["aBN1"]]),
        "DNp01_giant_fiber_mean_hz": float(dnp01_rates.mean()) if len(dnp01_rates) else 0.0,
        "DNp01_giant_fiber_max_hz": float(dnp01_rates.max()) if len(dnp01_rates) else 0.0,
        "LC4_mean_hz": float(lc4_rates.mean()) if len(lc4_rates) else 0.0,
        "LC4_active_count": float(np.sum(lc4_rates > 0.0)),
        "LPLC2_mean_hz": float(lplc2_rates.mean()) if len(lplc2_rates) else 0.0,
        "LPLC2_active_count": float(np.sum(lplc2_rates > 0.0)),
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
    sim_to_row = idx_info["sim_to_row"]

    # Per-trial regional firing rates [n_trials, n_regions]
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

        # Regional rates
        valid_mask = neuron_region_idx >= 0
        reg_spikes = np.bincount(
            neuron_region_idx[valid_mask],
            weights=res.spike_counts_per_neuron[valid_mask],
            minlength=n_regions,
        )
        reg_act = np.bincount(
            neuron_region_idx[valid_mask],
            weights=(res.spike_counts_per_neuron[valid_mask] > 0).astype(np.float64),
            minlength=n_regions,
        )
        denom = np.maximum(region_counts, 1).astype(np.float64)
        reg_rates[ti] = reg_spikes / (denom * dur_s)
        reg_active[ti] = reg_act
        reg_ts[ti] = res.region_bin_spikes.astype(np.float64) / (denom[:, None] * bin_s)

        tm = extract_trial_markers(res, markers)
        for k, v in tm.items():
            marker_trials.setdefault(k, []).append(v)

    # Mean regional rates & log-normalized activity across regions
    mean_reg_rates = reg_rates.mean(axis=0)
    max_log_rate = float(np.log1p(mean_reg_rates.max())) if mean_reg_rates.max() > 0 else 1.0
    mean_reg_ts = reg_ts.mean(axis=0)  # [n_regions, n_bins]

    regions_full: Dict[str, Dict[str, Any]] = {}
    regions_viewer: Dict[str, Dict[str, Any]] = {}
    for ri, rid in enumerate(region_ids):
        s = summarize_samples(reg_rates[:, ri], clip_low_zero=True)
        act_mean = float(reg_active[:, ri].mean())
        tot_cnt = int(region_counts[ri])
        act_frac = act_mean / max(tot_cnt, 1)
        ts_r = mean_reg_ts[ri]
        peak_hz = float(ts_r.max())
        # Onset latency: first bin where mean rate >= max(0.05 Hz, 5% of peak)
        onset_thresh = max(0.05, 0.05 * peak_hz)
        onset_bins = np.nonzero(ts_r >= onset_thresh)[0]
        onset_ms = round(float(onset_bins[0] * bin_ms), 1) if len(onset_bins) > 0 and peak_hz > 0.0 else None
        norm_act = float(np.log1p(s["mean"]) / max_log_rate) if s["mean"] > 0.0 and max_log_rate > 0 else 0.0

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

    # Canonical markers (legacy flat means + full CI95 stats)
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
    canonical_alias_by_sim = {
        markers["MN9"]: "MN9",
        markers["aDN1"]: "aDN1",
        markers["aDN2"]: "aDN2",
        markers["aBN1"]: "aBN1",
    }
    for ci in markers["DNp01"].tolist():
        canonical_alias_by_sim[int(ci)] = "DNp01"

    non_stim_rates = mean_n_rates.copy()
    if len(stimulated_indices) > 0:
        non_stim_rates[stimulated_indices] = -1.0
    top_k_idx = np.argsort(-non_stim_rates)[:12]
    top_downstream: List[Dict[str, Any]] = []
    for ci in top_k_idx:
        if non_stim_rates[ci] <= 0.0:
            break
        info = sim_to_row.get(int(ci), {"root_id": -1, "cell_type": "", "region_id": "", "side": "na"})
        top_downstream.append(
            {
                "root_id": info["root_id"],
                "cell_type": info["cell_type"],
                "canonical_alias": canonical_alias_by_sim.get(int(ci), ""),
                "region_id": info["region_id"],
                "side": info["side"],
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


def _compute_reduction_ci(pre_vals: Sequence[float], post_vals: Sequence[float]) -> Dict[str, Any]:
    pre = np.asarray(pre_vals, dtype=np.float64)
    post = np.asarray(post_vals, dtype=np.float64)
    pre_s = summarize_samples(pre, clip_low_zero=True)
    post_s = summarize_samples(post, clip_low_zero=True)
    # Per-trial paired reduction (%)
    reds = np.where(pre > 1e-9, 100.0 * (pre - post) / np.maximum(pre, 1e-9), 0.0)
    red_s = summarize_samples(reds, clip_low_zero=False)
    mean_red_ratio = 100.0 * (pre_s["mean"] - post_s["mean"]) / pre_s["mean"] if pre_s["mean"] > 1e-9 else 0.0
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
# Main Suite Runner
# ---------------------------------------------------------------------------
def run_full_suite(
    data_dir: Path,
    connectivity_path: Path,
    completeness_path: Path,
    viewer_out_path: Path,
    seeds_main: Sequence[int] = tuple(range(101, 111)),
    seeds_sens: Sequence[int] = tuple(range(101, 106)),
) -> Dict[str, Any]:
    t_suite = time.perf_counter()
    parquet_path = data_dir / "brain_atlas" / "flywire_v783_neurons_parcellated.parquet"
    csr_cache_path = data_dir / "cache" / "flywire_v783_csr.npz"
    full_out_path = data_dir / "brain_atlas" / "flywire_v783_experiments.json"

    print(f"[run_experiments] Loading parcellated neurons: {parquet_path}")
    parcellated_df = pd.read_parquet(parquet_path)
    idx_info = build_flywire_indices(parcellated_df, completeness_path)
    n_sim = idx_info["n_sim"]
    region_ids = idx_info["region_ids"]
    region_to_idx = idx_info["region_to_idx"]
    n_regions = len(region_ids)

    print(f"[run_experiments] Loading/building CSR connectome (N={n_sim:,})...")
    csr = ConnectomeCSR.from_flywire_parquet(
        connectivity_parquet=connectivity_path,
        n_neurons=n_sim,
        cache_npz=csr_cache_path,
    )
    print(f"[run_experiments] CSR ready: {csr.n_edges:,} directed synapses.")
    sim = WholeBrainLIFSimulator(csr, LIFParams())

    pops = idx_info["populations"]
    duration_ms = 500.0
    dt_ms = 0.2
    bin_ms = 2.0

    def run_scenario_trials(
        stimuli: Sequence[PoissonStimulus],
        seeds: Sequence[int],
        dt: float = 0.2,
        w_syn_scale: float = 1.0,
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

    # Define the 7 primary stimulus protocols (+ bitter co-stim)
    scenario_defs = [
        {
            "id": "baseline_spontaneous",
            "name_pt": "Atividade Espontânea de Repouso (Baseline)",
            "name_en": "Spontaneous Resting Baseline",
            "description_pt": "Ruído sináptico sublimiar tônico (5 Hz, 5 mV) em 5% das aferências sensoriais para medir o estado basal de repouso da rede de 138.639 neurônios.",
            "biological_hypothesis_en": "Weak sub-threshold 5 Hz (5.0 mV) tonic Poisson noise across 5% of sensory afferents maintains sparse spontaneous resting activity without igniting runaway sensory-motor cascades.",
            "experiment_type": "baseline",
            "stimulated_regions": [
                "ol_visual_sensory", "olf_sensory_receptors", "chemo_gustatory_sensory",
                "sens_mechano_auditory", "sens_ascending_body",
            ],
            "stimuli": [PoissonStimulus(pops["baseline"], rate_hz=5.0, weight_mv=5.0, disable_refractory=False)],
            "stim_indices": pops["baseline"],
            "rate_hz": 5.0,
            "criteria": "5% reproducible random sample (seed=783) across all 5 sensory afferent regions at 5 Hz sub-threshold (5.0 mV) Poisson noise",
        },
        {
            "id": "sugar_feeding_per",
            "name_pt": "Reflexo de Alimentação por Açúcar (PER / MN9)",
            "name_en": "Sugar Feeding Reflex (PER / MN9)",
            "description_pt": "Estimulação a 180 Hz dos 29 receptores labiais de açúcar de Shiu et al. (2024, Nature), recrutando a zona subesofágica (SEZ) até o neurônio motor proboscidal MN9.",
            "biological_hypothesis_en": "Activating the 29 bilateral Shiu et al. (2024) labellar sugar-sensing GRNs (LB3) at 180 Hz drives robust SEZ processing and reliably recruits proboscis extension motor neuron MN9 (~90-110 Hz).",
            "experiment_type": "stimulation",
            "stimulated_regions": ["chemo_gustatory_sensory"],
            "stimuli": [PoissonStimulus(pops["sugar"], rate_hz=180.0)],
            "stim_indices": pops["sugar"],
            "rate_hz": 180.0,
            "criteria": "29 bilateral Shiu et al. (2024, Nature) labellar sugar-sensing GRNs (cell_type=LB3) at 180 Hz",
        },
        {
            "id": "bitter_avoidance",
            "name_pt": "Aversão a Sabor Amargo e Supressão de Alimentação",
            "name_en": "Bitter Taste Avoidance & Feeding Suppression",
            "description_pt": "Estimulação a 150 Hz dos 20 receptores labiais de amargo de Shiu et al. (2024) isoladamente e em co-estimulação com açúcar (180 Hz) para testar a supressão inibitória do MN9.",
            "biological_hypothesis_en": "Activating Shiu et al. (2024) labellar bitter GRNs (LB1a-d) at 150 Hz recruits aversive SEZ circuits without triggering MN9 (0 Hz) and strongly suppresses MN9 firing during sugar+bitter co-presentation.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["chemo_gustatory_sensory"],
            "stimuli": [PoissonStimulus(pops["bitter"], rate_hz=150.0)],
            "stim_indices": pops["bitter"],
            "rate_hz": 150.0,
            "criteria": "20 Shiu et al. (2024, Nature) labellar bitter-sensing GRNs (LB1a-d) at 150 Hz (plus sugar 180 Hz + bitter 150 Hz co-stimulation)",
        },
        {
            "id": "visual_looming_escape",
            "name_pt": "Fuga a Predador em Aproximação (Visual Looming / Giant Fiber)",
            "name_en": "Visual Looming Escape (LPLC2 -> Giant Fiber DNp01)",
            "description_pt": "Estimulação visual unilateral no olho direito (fotorreceptores + lâmina L1/L2/L4 + detectores T4 a 150 Hz), propagando pela coluna óptica até LPLC2 e o neurônio gigante DNp01.",
            "biological_hypothesis_en": "Unilateral right-eye visual drive (photoreceptors + lamina L1/L2/L4 + T4 motion detectors at 150 Hz) activates lobula columnar looming detectors (LPLC2) and recruits the Giant Fiber descending neuron DNp01.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["ol_visual_sensory", "ol_lamina", "ol_medulla_lobula_plate"],
            "stimuli": [PoissonStimulus(pops["visual"], rate_hz=150.0)],
            "stim_indices": pops["visual"],
            "rate_hz": 150.0,
            "criteria": "Right-eye photoreceptors (ol_visual_sensory) + right-eye lamina L1/L2/L4 + right-eye T4 motion detectors at 150 Hz (10,720 neurons upstream of vp_lobula_columnar)",
        },
        {
            "id": "olfactory_food_attraction",
            "name_pt": "Atração Olfativa a Alimento (AL -> MB & Corno Lateral)",
            "name_en": "Olfactory Food Attraction (AL -> MB & Lateral Horn)",
            "description_pt": "Estimulação a 150 Hz dos 365 receptores olfativos de atração alimentar (ORN_DM1/DM2/DM4/VA2/VM2/VM5d/DP1m), bifurcando do Lobo Antenal para o Corpo Cogumelo e Corno Lateral.",
            "biological_hypothesis_en": "Driving 365 food-attractive ORNs at 150 Hz activates the Antennal Lobe and bifurcates cleanly into the Mushroom Body (associative Kenyon cells) and Lateral Horn (innate attraction).",
            "experiment_type": "stimulation",
            "stimulated_regions": ["olf_sensory_receptors"],
            "stimuli": [PoissonStimulus(pops["olfactory"], rate_hz=150.0)],
            "stim_indices": pops["olfactory"],
            "rate_hz": 150.0,
            "criteria": "365 food-attraction ORNs (ORN_DM1, ORN_DM2, ORN_DM4, ORN_VA2, ORN_VM2, ORN_VM5d, ORN_DP1m) at 150 Hz",
        },
        {
            "id": "antennal_grooming",
            "name_pt": "Limpeza Antenal Mecanossensorial (JON -> aBN1 -> aDN1/2)",
            "name_en": "Antennal Grooming Circuit (JON -> aBN1 -> aDN1/aDN2)",
            "description_pt": "Estimulação a 180 Hz dos 145 mecanorreceptores antenais do Órgão de Johnston (JON-CE, JON-F, JON-D_m de Shiu et al. Fig. 5b), recrutando o circuito aBN1 -> aDN1/aDN2.",
            "biological_hypothesis_en": "Activating 145 Johnston's Organ grooming neurons (JON-CE, JON-F, JON-D_m) at 180 Hz recruits antennal grooming command interneuron aBN1 and descending neurons aDN1 and aDN2.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["sens_mechano_auditory"],
            "stimuli": [PoissonStimulus(pops["grooming"], rate_hz=180.0)],
            "stim_indices": pops["grooming"],
            "rate_hz": 180.0,
            "criteria": "145 Shiu et al. (2024, Nature Fig. 5b) Johnston's Organ grooming neurons (JON-CE, JON-F, JON-D_m) at 180 Hz",
        },
        {
            "id": "auditory_wind_navigation",
            "name_pt": "Audição de Cortejo e Navegação por Vento (JO-A..E -> AMMC/CX)",
            "name_en": "Courtship Audition & Wind Navigation (JO-A..E -> AMMC/CX)",
            "description_pt": "Estimulação a 150 Hz de 844 neurônios mecanossensoriais auditivos (JO-A/B) e de vento/gravidade (JO-C/D/E), propagando para o protocérebro ventrolateral e complexo central.",
            "biological_hypothesis_en": "Activating 844 auditory (JO-A/B) and wind/gravity (JO-C/D/E) mechanosensory neurons at 150 Hz drives strong ventrolateral protocerebrum (AMMC/WED) and descending motor responses.",
            "experiment_type": "stimulation",
            "stimulated_regions": ["sens_mechano_auditory"],
            "stimuli": [PoissonStimulus(pops["auditory"], rate_hz=150.0)],
            "stim_indices": pops["auditory"],
            "rate_hz": 150.0,
            "criteria": "844 auditory (JO-A*, JO-B*) and wind/gravity (JO-C*, JO-D*, JO-E*) mechanosensory neurons at 150 Hz",
        },
    ]

    main_trials: Dict[str, List[SimulationResult]] = {}
    main_aggs: Dict[str, Dict[str, Any]] = {}

    for sdef in scenario_defs:
        sid = sdef["id"]
        print(f"[run_experiments] Running n={len(seeds_main)} trials: {sid} ...")
        trials = run_scenario_trials(sdef["stimuli"], seeds=seeds_main, dt=dt_ms, w_syn_scale=1.0)
        main_trials[sid] = trials
        main_aggs[sid] = aggregate_trials(trials, idx_info, sdef["stim_indices"])
        agg = main_aggs[sid]
        print(
            f"    -> spikes={agg['total_spikes_mean']:.0f}, active={agg['total_active_neurons_mean']:.0f}, "
            f"wall={agg['mean_wall_time_s']:.2f}s/trial, MN9={agg['canonical_markers']['MN9_hz']:.1f}Hz, "
            f"DNp01_max={agg['canonical_markers']['DNp01_giant_fiber_max_hz']:.1f}Hz, "
            f"aBN1={agg['canonical_markers']['aBN1_hz']:.1f}Hz"
        )

    # Bitter + Sugar co-stimulation (n=10 seeds)
    print(f"[run_experiments] Running n={len(seeds_main)} trials: bitter_co_stimulation (sugar 180Hz + bitter 150Hz) ...")
    costim_stimuli = [
        PoissonStimulus(pops["sugar"], rate_hz=180.0),
        PoissonStimulus(pops["bitter"], rate_hz=150.0),
    ]
    costim_indices = np.concatenate([pops["sugar"], pops["bitter"]])
    costim_trials = run_scenario_trials(costim_stimuli, seeds=seeds_main, dt=dt_ms, w_syn_scale=1.0)
    costim_agg = aggregate_trials(costim_trials, idx_info, costim_indices)
    mn9_sugar_vals = main_aggs["sugar_feeding_per"]["per_trial_markers"]["MN9_hz"]
    mn9_costim_vals = costim_agg["per_trial_markers"]["MN9_hz"]
    mn9_suppression = _compute_reduction_ci(mn9_sugar_vals, mn9_costim_vals)
    print(
        f"    -> Sugar+Bitter MN9: {mn9_suppression['pre_lesion_hz']:.1f} -> {mn9_suppression['post_lesion_hz']:.1f} Hz "
        f"(suppression={mn9_suppression['reduction_pct']:.2f}% +/- {mn9_suppression['reduction_pct_ci95_half']:.2f}%)"
    )

    # Scenario 8: Virtual Lesions / Causal Ablations (n=10 seeds each)
    lesion_defs = [
        {
            "id": "lesion_a_optic_central_bridge",
            "name_pt": "Lesão A: Silenciamento da Ponte Óptico-Central (vp_lobula_columnar)",
            "name_en": "Lesion A: Optic-to-Central Bridge Silencing (vp_lobula_columnar)",
            "base_scenario_id": "visual_looming_escape",
            "silenced_region": "vp_lobula_columnar",
            "downstream_regions": [
                "cb_ventrolateral_protocerebrum",
                "out_descending",
                "cb_superior_protocerebrum",
                "cb_inferior_posterior_central",
            ],
            "canonical_keys": ["DNp01_giant_fiber_max_hz", "DNp01_giant_fiber_mean_hz"],
        },
        {
            "id": "lesion_b_antennal_lobe_relay",
            "name_pt": "Lesão B: Silenciamento do Relé do Lobo Antenal (olf_antennal_lobe)",
            "name_en": "Lesion B: Antennal Lobe Relay Silencing (olf_antennal_lobe)",
            "base_scenario_id": "olfactory_food_attraction",
            "silenced_region": "olf_antennal_lobe",
            "downstream_regions": [
                "mb_kenyon_cells",
                "olf_lateral_horn",
                "mb_output_neurons",
                "cb_superior_protocerebrum",
            ],
            "canonical_keys": [],
        },
        {
            "id": "lesion_c_sez_feeding_hub",
            "name_pt": "Lesão C: Silenciamento do Hub Alimentar da SEZ (cb_gnathal_sez)",
            "name_en": "Lesion C: SEZ Feeding Hub Silencing (cb_gnathal_sez)",
            "base_scenario_id": "sugar_feeding_per",
            "silenced_region": "cb_gnathal_sez",
            "downstream_regions": [
                "out_motor",
                "out_descending",
                "cb_superior_protocerebrum",
            ],
            "canonical_keys": ["MN9_hz"],
        },
    ]

    sdef_by_id = {s["id"]: s for s in scenario_defs}
    lesions_results: List[Dict[str, Any]] = []
    lesion_region_delta_viewer: Dict[str, Dict[str, Any]] = {}
    lesion_region_delta_full: Dict[str, Dict[str, Any]] = {}

    for ldef in lesion_defs:
        base_id = ldef["base_scenario_id"]
        sreg = ldef["silenced_region"]
        smask = idx_info["region_masks"][sreg]
        print(f"[run_experiments] Running n={len(seeds_main)} lesion trials: {ldef['id']} (silencing {int(smask.sum())} neurons)...")
        ltrials = run_scenario_trials(
            sdef_by_id[base_id]["stimuli"],
            seeds=seeds_main,
            dt=dt_ms,
            w_syn_scale=1.0,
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
            lesion_region_delta_full[dreg] = ds_effects[dreg]

        can_effects: Dict[str, Any] = {}
        for ck in ldef["canonical_keys"]:
            can_effects[ck] = _compute_reduction_ci(
                base_agg["per_trial_markers"][ck],
                lagg["per_trial_markers"][ck],
            )

        lesions_results.append(
            {
                "id": ldef["id"],
                "name_pt": ldef["name_pt"],
                "name_en": ldef["name_en"],
                "base_scenario_id": base_id,
                "silenced_region": sreg,
                "silenced_neuron_count": int(smask.sum()),
                "downstream_effects": ds_effects,
                "canonical_neuron_effects": can_effects,
            }
        )

    # Build viewer-compatible region_activity map for virtual_lesions_ablation
    # (showing causal reduction magnitude across affected regions)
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
        elif rid in ("vp_lobula_columnar", "olf_antennal_lobe", "cb_gnathal_sez"):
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
        "DNp01_lesion_a_drop_pct": lesions_results[0]["canonical_neuron_effects"]["DNp01_giant_fiber_max_hz"]["reduction_pct"],
        "DNp01_lesion_a_drop_ci95_half": lesions_results[0]["canonical_neuron_effects"]["DNp01_giant_fiber_max_hz"]["reduction_pct_ci95_half"],
        "MB_KC_lesion_b_drop_pct": lesions_results[1]["downstream_effects"]["mb_kenyon_cells"]["reduction_pct"],
        "MB_KC_lesion_b_drop_ci95_half": lesions_results[1]["downstream_effects"]["mb_kenyon_cells"]["reduction_pct_ci95_half"],
        "LH_lesion_b_drop_pct": lesions_results[1]["downstream_effects"]["olf_lateral_horn"]["reduction_pct"],
        "LH_lesion_b_drop_ci95_half": lesions_results[1]["downstream_effects"]["olf_lateral_horn"]["reduction_pct_ci95_half"],
        "MN9_lesion_c_drop_pct": lesions_results[2]["canonical_neuron_effects"]["MN9_hz"]["reduction_pct"],
        "MN9_lesion_c_drop_ci95_half": lesions_results[2]["canonical_neuron_effects"]["MN9_hz"]["reduction_pct_ci95_half"],
    }

    # -----------------------------------------------------------------------
    # Parameter Sensitivity (w_syn +/- 20%) & Timestep Convergence (dt=0.1 vs 0.2)
    # -----------------------------------------------------------------------
    core_sens_defs = [
        ("sugar_feeding_per", sdef_by_id["sugar_feeding_per"]["stimuli"], pops["sugar"], main_trials["sugar_feeding_per"]),
        ("bitter_co_stimulation", costim_stimuli, costim_indices, costim_trials),
        ("visual_looming_escape", sdef_by_id["visual_looming_escape"]["stimuli"], pops["visual"], main_trials["visual_looming_escape"]),
        ("olfactory_food_attraction", sdef_by_id["olfactory_food_attraction"]["stimuli"], pops["olfactory"], main_trials["olfactory_food_attraction"]),
        ("antennal_grooming", sdef_by_id["antennal_grooming"]["stimuli"], pops["grooming"], main_trials["antennal_grooming"]),
    ]

    w_syn_sweep: Dict[str, Any] = {}
    dt_convergence: Dict[str, Any] = {}

    for sc_id, sc_stim, sc_idx, nominal_10_trials in core_sens_defs:
        # Nominal (w_syn = 0.275 mV, dt = 0.2 ms) on seeds_sens = [101..105] (already computed!)
        nom_trials_5 = nominal_10_trials[: len(seeds_sens)]
        nom_agg = aggregate_trials(nom_trials_5, idx_info, sc_idx)
        nom_vec = np.array([nom_agg["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids], dtype=np.float64)

        w_entries: Dict[str, Any] = {
            "w_syn_0.275_mV_nominal": {
                "w_syn_mv": 0.275,
                "scale": 1.0,
                "pearson_r_vs_nominal": 1.0,
                "mae_hz_vs_nominal": 0.0,
                "total_spikes_mean": nom_agg["total_spikes_mean"],
                "canonical_markers": nom_agg["canonical_markers"],
                "canonical_markers_ci95": nom_agg["canonical_markers_ci95"],
                "region_mean_hz": {r: nom_agg["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids},
            }
        }

        for label, scale, w_mv in [
            ("w_syn_0.220_mV_minus20pct", 0.8, 0.220),
            ("w_syn_0.330_mV_plus20pct", 1.2, 0.330),
        ]:
            print(f"[sensitivity] {sc_id} | {label} (n={len(seeds_sens)})...")
            tr = run_scenario_trials(sc_stim, seeds=seeds_sens, dt=0.2, w_syn_scale=scale)
            ag = aggregate_trials(tr, idx_info, sc_idx)
            vec = np.array([ag["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids], dtype=np.float64)
            w_entries[label] = {
                "w_syn_mv": w_mv,
                "scale": scale,
                "pearson_r_vs_nominal": round(pearson_r(nom_vec, vec), 5),
                "mae_hz_vs_nominal": round(float(np.mean(np.abs(vec - nom_vec))), 4),
                "total_spikes_mean": ag["total_spikes_mean"],
                "canonical_markers": ag["canonical_markers"],
                "canonical_markers_ci95": ag["canonical_markers_ci95"],
                "region_mean_hz": {r: ag["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids},
            }

        w_syn_sweep[sc_id] = w_entries

        # dt = 0.1 ms convergence check
        print(f"[sensitivity] {sc_id} | dt=0.1 ms convergence (n={len(seeds_sens)})...")
        tr_dt01 = run_scenario_trials(sc_stim, seeds=seeds_sens, dt=0.1, w_syn_scale=1.0)
        ag_dt01 = aggregate_trials(tr_dt01, idx_info, sc_idx)
        vec_dt01 = np.array([ag_dt01["regions_full"][r]["mean_firing_rate_hz"] for r in region_ids], dtype=np.float64)
        r_dt = pearson_r(nom_vec, vec_dt01)
        mae_dt = float(np.mean(np.abs(vec_dt01 - nom_vec)))
        max_abs_dt = float(np.max(np.abs(vec_dt01 - nom_vec)))
        dt_convergence[sc_id] = {
            "dt_0.2_ms_vs_dt_0.1_ms": {
                "n_trials": len(seeds_sens),
                "seeds": list(seeds_sens),
                "pearson_r_29_regions": round(r_dt, 5),
                "mae_hz_29_regions": round(mae_dt, 4),
                "max_abs_diff_hz": round(max_abs_dt, 4),
                "total_spikes_dt02_mean": nom_agg["total_spikes_mean"],
                "total_spikes_dt01_mean": ag_dt01["total_spikes_mean"],
                "canonical_markers_dt02": nom_agg["canonical_markers"],
                "canonical_markers_dt01": ag_dt01["canonical_markers"],
            }
        }
        print(f"    -> dt=0.1 vs 0.2: Pearson r={r_dt:.5f}, MAE={mae_dt:.4f} Hz")

    # Summary statistics across sensitivity suite
    all_dt_r = [v["dt_0.2_ms_vs_dt_0.1_ms"]["pearson_r_29_regions"] for v in dt_convergence.values()]
    all_dt_mae = [v["dt_0.2_ms_vs_dt_0.1_ms"]["mae_hz_29_regions"] for v in dt_convergence.values()]
    all_w_minus_r = [v["w_syn_0.220_mV_minus20pct"]["pearson_r_vs_nominal"] for v in w_syn_sweep.values()]
    all_w_plus_r = [v["w_syn_0.330_mV_plus20pct"]["pearson_r_vs_nominal"] for v in w_syn_sweep.values()]

    sensitivity_section = {
        "n_trials": len(seeds_sens),
        "seeds": list(seeds_sens),
        "core_scenarios": [x[0] for x in core_sens_defs],
        "summary": {
            "dt_convergence_mean_pearson_r": round(float(np.mean(all_dt_r)), 5),
            "dt_convergence_min_pearson_r": round(float(np.min(all_dt_r)), 5),
            "dt_convergence_mean_mae_hz": round(float(np.mean(all_dt_mae)), 4),
            "w_syn_minus20pct_mean_pearson_r": round(float(np.mean(all_w_minus_r)), 5),
            "w_syn_plus20pct_mean_pearson_r": round(float(np.mean(all_w_plus_r)), 5),
        },
        "w_syn_sweep": w_syn_sweep,
        "dt_convergence": dt_convergence,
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

        if sid == "bitter_avoidance":
            co_payload = {
                "protocol": "Sugar GRNs (29 neurons, 180 Hz) + Bitter GRNs (20 neurons, 150 Hz)",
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

    # Add Scenario 8: virtual_lesions_ablation
    total_silenced = sum(l["silenced_neuron_count"] for l in lesions_results)
    lesion_full_entry = {
        "id": "virtual_lesions_ablation",
        "name_pt": "Lesões Virtuais e Ablação Sináptica Causal (3 Gargalos)",
        "name_en": "Virtual Lesions & Causal Synaptic Ablation (3 Bottlenecks)",
        "description_pt": "Silenciamento causal das sinapses eferentes de 3 gargalos anatômicos (vp_lobula_columnar, olf_antennal_lobe e cb_gnathal_sez) para verificar abolição das vias visuais (DNp01), olfativas (MB/LH) e alimentares (MN9).",
        "biological_hypothesis_en": "Silencing anatomical bottlenecks (vp_lobula_columnar, olf_antennal_lobe, cb_gnathal_sez) causally abolishes or strongly attenuates downstream visual escape (DNp01), olfactory associative/innate (MB/LH), and proboscis motor (MN9) responses.",
        "experiment_type": "ablation",
        "stimulated_regions": ["vp_lobula_columnar", "olf_antennal_lobe", "cb_gnathal_sez"],
        "stimulated_neuron_count": int(total_silenced),
        "stimulation_criteria": f"3 causal silencing lesions (outgoing synapses = 0 mV, n={len(seeds_main)} seeds): vp_lobula_columnar, olf_antennal_lobe, cb_gnathal_sez",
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
        id="virtual_lesions_ablation",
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
        "atlas_id": "flywire_v783",
        "generated_at_utc": now_utc,
        "total_wall_time_s": total_wall,
        "model_parameters": {
            "reference": "Shiu et al. (2024, Nature) Whole-brain Drosophila LIF model",
            "n_neurons_simulated": n_sim,
            "n_synapses_simulated": csr.n_edges,
            "n_regions": n_regions,
            "v_rest_mv": -52.0,
            "v_reset_mv": -52.0,
            "v_thresh_mv": -45.0,
            "t_mbr_ms": 20.0,
            "tau_syn_ms": 5.0,
            "t_rfc_ms": 2.2,
            "t_dly_ms": 1.8,
            "w_syn_mv": 0.275,
            "f_poi": 250.0,
            "duration_ms": duration_ms,
            "dt_ms": dt_ms,
            "bin_ms": bin_ms,
            "n_trials": len(seeds_main),
            "seeds": list(seeds_main),
            "ci95_method": "Student-t (df=n-1, two-tailed alpha=0.05)",
        },
        "region_ids": region_ids,
        "experiments": full_experiments,
        "sensitivity_analysis": sensitivity_section,
    }

    viewer_payload = {
        "schema_version": SCHEMA_VERSION,
        "atlas_id": "flywire_v783",
        "generated_at_utc": now_utc,
        "model_reference": "Shiu et al. (2024, Nature) Whole-brain Drosophila LIF model",
        "n_trials": len(seeds_main),
        "ci95_method": "Student-t (df=9, t=2.262157)",
        "experiments": viewer_experiments,
        "sensitivity_summary": {
            "n_trials": sensitivity_section["n_trials"],
            "summary": sensitivity_section["summary"],
            "dt_convergence": {
                k: {
                    "pearson_r": v["dt_0.2_ms_vs_dt_0.1_ms"]["pearson_r_29_regions"],
                    "mae_hz": v["dt_0.2_ms_vs_dt_0.1_ms"]["mae_hz_29_regions"],
                }
                for k, v in dt_convergence.items()
            },
            "w_syn_sweep_pearson_r": {
                k: {
                    "minus20pct": v["w_syn_0.220_mV_minus20pct"]["pearson_r_vs_nominal"],
                    "plus20pct": v["w_syn_0.330_mV_plus20pct"]["pearson_r_vs_nominal"],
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

    print(
        f"[run_experiments] Completed full suite in {total_wall:.2f}s.\n"
        f"  Full JSON:   {full_out_path} ({full_out_path.stat().st_size:,} bytes)\n"
        f"  Viewer JSON: {viewer_out_path} ({viewer_out_path.stat().st_size:,} bytes)"
    )
    return full_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FlyWire v783 n=10 LIF experiments & sensitivity suite.")
    parser.add_argument("--data-dir", type=str, default=None, help="Root data directory.")
    parser.add_argument("--connectivity", type=str, default=None, help="Connectivity_783.parquet path.")
    parser.add_argument("--completeness", type=str, default=None, help="Completeness_783.csv path.")
    parser.add_argument("--viewer-out", type=str, default=None, help="Viewer experiments.json output path.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_ROOT
    conn_path = Path(args.connectivity) if args.connectivity else DEFAULT_CONNECTIVITY
    comp_path = Path(args.completeness) if args.completeness else DEFAULT_COMPLETENESS
    viewer_out = Path(args.viewer_out) if args.viewer_out else DEFAULT_VIEWER_OUT

    run_full_suite(
        data_dir=data_dir,
        connectivity_path=conn_path,
        completeness_path=comp_path,
        viewer_out_path=viewer_out,
    )


if __name__ == "__main__":
    main()
