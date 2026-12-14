"""
Rigorous Statistical Comparative Study:
Female FlyWire v783 Whole-Brain Connectome vs. Male CNS v1.0 Whole-Body Connectome.

Two core scientific pillars:
  1. Cross-Individual Synaptic Plasticity ("Different Learned Life Experiences"):
     - Maps homologous cell types across Female (FlyWire v783) and Male (Male CNS v1.0)
     - Compares synaptic conservation (Pearson r on log10(w+1), Spearman rho,
       scale-normalized relative divergence, CV) across plastic associative memory
       circuits (KC->MBON, DAN->MBON, MBON->SMP/SLP) vs. innate hardwired
       sensory-motor circuits (ORN->ALPN, ALPN->LH, LC/LPLC->DN, CX compass)
     - Computes Intra-Individual Left-vs-Right baselines inside both flies vs.
       Inter-Individual Female-vs-Male divergence
     - Runs Mann-Whitney U (with tie correction + rank-biserial effect size) and
       10,000-iteration permutation tests
  2. Sexual Dimorphism ("Male vs. Female Brain Architecture & Decision Circuits"):
     - Quantifies dimorphic & fru/dsx populations, sex-specific cell types,
       8-macro-lobe Brain proportion comparison, and targeted courtship/song
       vs. female receptivity/oviposition circuit divergence.

Output:
  <output_dir>/comparative_female_vs_male.json

Usage:
  python -m BrainAtlas.comparative_female_vs_male --data-dir <dir> --male-raw-dir <dir>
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

from .male_cns_parcellation import VNC_MACRO_IDS

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = Path(os.environ.get("ATLAS_OUTPUT_DIR", str(REPO_ROOT / "data" / "brain_atlas")))
DEFAULT_MALE_RAW_DIR = Path(os.environ.get("MALE_CNS_RAW_DIR", str(REPO_ROOT / "data" / "male_cns")))
DEFAULT_FW_CONN_PARQUET = Path(
    os.environ.get(
        "FLYWIRE_CONNECTIVITY_PARQUET",
        str(REPO_ROOT / "data" / "flywire" / "Connectivity_783.parquet"),
    )
)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Statistical Functions (Zero SciPy dependency)
# ---------------------------------------------------------------------------
def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie handling."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(xm, ym) / denom)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return pearson_r(_average_ranks(x), _average_ranks(y))


def mann_whitney_u_test(
    a: np.ndarray,
    b: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Two-sided Mann-Whitney U test with tie correction, rank-biserial correlation
    effect size (r_rb > 0 means group `a` tends to be larger than group `b`),
    and a 10,000-iteration two-sided permutation test on the median difference.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return {"n1": n1, "n2": n2, "error": "empty_group"}

    combined = np.concatenate([a, b])
    ranks = _average_ranks(combined)
    r1 = float(ranks[:n1].sum())
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_min = min(u1, u2)

    # Tie correction
    _, tie_counts = np.unique(combined, return_counts=True)
    n_tot = n1 + n2
    tie_term = float(np.sum(tie_counts.astype(np.float64) ** 3 - tie_counts.astype(np.float64)))
    mu_u = 0.5 * n1 * n2
    sigma_u_sq = (n1 * n2 / 12.0) * ((n_tot + 1.0) - tie_term / max(1.0, n_tot * (n_tot - 1.0)))
    sigma_u = math.sqrt(max(sigma_u_sq, 1e-12))

    # Continuity-corrected Z
    z = (abs(u1 - mu_u) - 0.5) / sigma_u
    z = max(0.0, z)
    p_mw = math.erfc(z / math.sqrt(2.0))

    # Rank-biserial correlation: r_rb = (2 * u1) / (n1 * n2) - 1  (positive if a > b)
    r_rb = (2.0 * u1) / (n1 * n2) - 1.0

    # Permutation test on median difference (a - b)
    rng = np.random.default_rng(seed)
    obs_diff = float(np.median(a) - np.median(b))
    abs_obs = abs(obs_diff)
    exceed = 0
    # Vectorized in batches of 1000 for speed
    batch = 500
    done = 0
    while done < n_perm:
        cur = min(batch, n_perm - done)
        for _ in range(cur):
            perm = rng.permutation(n_tot)
            d = float(np.median(combined[perm[:n1]]) - np.median(combined[perm[n1:]]))
            if abs(d) >= abs_obs:
                exceed += 1
        done += cur
    p_perm = (exceed + 1.0) / (n_perm + 1.0)

    return {
        "n_group_a": n1,
        "n_group_b": n2,
        "median_a": round(float(np.median(a)), 5),
        "median_b": round(float(np.median(b)), 5),
        "median_diff_a_minus_b": round(obs_diff, 5),
        "mean_a": round(float(np.mean(a)), 5),
        "mean_b": round(float(np.mean(b)), 5),
        "U_stat_a": round(u1, 1),
        "U_min": round(u_min, 1),
        "z_score": round(z, 4),
        "mann_whitney_p": float(f"{p_mw:.6e}"),
        "rank_biserial_effect_size": round(r_rb, 4),
        "permutation_iters": n_perm,
        "permutation_p": float(f"{p_perm:.6e}"),
    }


# ---------------------------------------------------------------------------
# Fast Type-Pair Aggregation
# ---------------------------------------------------------------------------
def _aggregate_type_pairs(
    pre_types: np.ndarray,
    post_types: np.ndarray,
    weights: np.ndarray,
    pre_sides: np.ndarray | None = None,
    post_sides: np.ndarray | None = None,
    side_filter: str | None = None,
) -> pd.DataFrame:
    """Aggregate directed neuron-level edges into (pre_type, post_type) total weights."""
    mask = (pre_types != "") & (post_types != "")
    if side_filter is not None and pre_sides is not None and post_sides is not None:
        mask &= (pre_sides == side_filter) & (post_sides == side_filter)
    sub = pd.DataFrame(
        {
            "pre_type": pre_types[mask],
            "post_type": post_types[mask],
            "weight": weights[mask],
        }
    )
    agg = sub.groupby(["pre_type", "post_type"], sort=False, as_index=False)["weight"].sum()
    return agg


def _classify_circuit_pairs(
    df_pairs: pd.DataFrame,
    type_to_region: Dict[str, str],
    type_to_class: Dict[str, str],
) -> np.ndarray:
    """Assign each (pre_type, post_type) pair to a canonical functional circuit class."""
    pre_r = df_pairs["pre_type"].map(type_to_region).fillna("").to_numpy()
    post_r = df_pairs["post_type"].map(type_to_region).fillna("").to_numpy()
    post_c = df_pairs["post_type"].map(type_to_class).fillna("").to_numpy()
    pre_t = df_pairs["pre_type"].astype(str).to_numpy()

    circuit = np.full(len(df_pairs), "other", dtype=object)

    # Plastic / Associative Memory Circuits
    circuit[(pre_r == "mb_kenyon_cells") & (post_r == "mb_output_neurons")] = "KC_to_MBON"
    circuit[(pre_r == "mb_dopaminergic_modulatory") & (post_r == "mb_output_neurons")] = "DAN_to_MBON"
    circuit[(pre_r == "mb_output_neurons") & (post_r == "cb_superior_protocerebrum")] = "MBON_to_SMP_SLP"

    # Innate / Hardwired Sensory-Motor Circuits
    is_orn_alpn = (pre_r == "olf_sensory_receptors") & (post_r == "olf_antennal_lobe") & (post_c == "ALPN")
    circuit[is_orn_alpn] = "ORN_to_ALPN"
    circuit[(pre_r == "olf_antennal_lobe") & (post_r == "olf_lateral_horn")] = "ALPN_to_LH"
    circuit[(pre_r == "vp_lobula_columnar") & (post_r == "out_descending")] = "LC_LPLC_to_DN"
    is_cx = np.isin(pre_r, ["cx_columnar_compass", "cx_ring_tangential"]) & np.isin(
        post_r, ["cx_columnar_compass", "cx_ring_tangential"]
    )
    circuit[is_cx] = "CX_compass"

    return circuit


def _evaluate_pair_conservation(
    w_a: np.ndarray,
    w_b: np.ndarray,
    pre_t: np.ndarray,
    post_t: np.ndarray,
    scale_b_to_a: float,
    min_pair_weight: float = 5.0,
) -> Dict[str, Any]:
    """
    Compute conservation and divergence metrics between two weight vectors (w_a, w_b)
    aligned on identical (pre_type, post_type) pairs.
    """
    # Scale-normalized B so global synapse detection gain does not bias divergence
    wb_norm = w_b * scale_b_to_a

    # Restrict to meaningful connections (>= min_pair_weight in at least one side)
    sig_mask = (w_a >= min_pair_weight) | (wb_norm >= min_pair_weight)
    wa_s = w_a[sig_mask]
    wb_s = wb_norm[sig_mask]
    pre_s = pre_t[sig_mask]
    post_s = post_t[sig_mask]

    both_pos = (wa_s > 0) & (wb_s > 0)
    n_union = int(len(wa_s))
    n_shared = int(both_pos.sum())
    if n_union == 0:
        return {"n_union_pairs": 0, "n_shared_pairs": 0, "rel_div_array": np.array([])}

    # Normalized relative divergence: |wA - wB_norm| / (wA + wB_norm) in [0, 1]
    rel_div_all = np.abs(wa_s - wb_s) / np.maximum(wa_s + wb_s, 1e-9)
    rel_div_shared = rel_div_all[both_pos] if n_shared > 0 else np.array([], dtype=np.float64)

    # Coefficient of variation across the 2 observations: std / mean = |a - b| / (a + b) * sqrt(2) / sqrt(2) = rel_div (for ddof=0)
    # Using sample std (ddof=1): |a - b| / (sqrt(2) * mean) = sqrt(2) * |a - b| / (a + b)
    cv_shared = math.sqrt(2.0) * rel_div_shared

    log_a = np.log10(wa_s + 1.0)
    log_b = np.log10(wb_s + 1.0)
    r_all = pearson_r(log_a, log_b)
    rho_all = spearman_rho(wa_s, wb_s)

    r_shared = pearson_r(np.log10(wa_s[both_pos] + 1.0), np.log10(wb_s[both_pos] + 1.0)) if n_shared >= 3 else float("nan")
    rho_shared = spearman_rho(wa_s[both_pos], wb_s[both_pos]) if n_shared >= 3 else float("nan")

    # Top 5 most divergent pairs (among pairs with total weight >= 20)
    strong = (wa_s + wb_s) >= 20.0
    top_div: List[Dict[str, Any]] = []
    if strong.any():
        idx_s = np.nonzero(strong)[0]
        ord_d = idx_s[np.argsort(-rel_div_all[idx_s])[:5]]
        for idx in ord_d:
            top_div.append(
                {
                    "pre_type": str(pre_s[idx]),
                    "post_type": str(post_s[idx]),
                    "weight_a": round(float(wa_s[idx]), 1),
                    "weight_b_norm": round(float(wb_s[idx]), 1),
                    "rel_divergence": round(float(rel_div_all[idx]), 4),
                }
            )

    return {
        "n_union_pairs": n_union,
        "n_shared_pairs": n_shared,
        "jaccard_overlap": round(n_shared / max(1, n_union), 4),
        "pearson_r_log10_union": round(r_all, 4) if math.isfinite(r_all) else None,
        "spearman_rho_union": round(rho_all, 4) if math.isfinite(rho_all) else None,
        "pearson_r_log10_shared": round(r_shared, 4) if math.isfinite(r_shared) else None,
        "spearman_rho_shared": round(rho_shared, 4) if math.isfinite(rho_shared) else None,
        "median_rel_divergence_union": round(float(np.median(rel_div_all)), 4),
        "mean_rel_divergence_union": round(float(np.mean(rel_div_all)), 4),
        "median_rel_divergence_shared": round(float(np.median(rel_div_shared)), 4) if n_shared > 0 else None,
        "mean_rel_divergence_shared": round(float(np.mean(rel_div_shared)), 4) if n_shared > 0 else None,
        "median_cv_shared": round(float(np.median(cv_shared)), 4) if n_shared > 0 else None,
        "top_divergent_pairs": top_div,
        "rel_div_union_array": rel_div_all,
        "rel_div_shared_array": rel_div_shared,
    }


def run_comparative_analysis(
    data_dir: Path = DEFAULT_DATA_DIR,
    male_raw_dir: Path = DEFAULT_MALE_RAW_DIR,
    fw_conn_parquet: Path = DEFAULT_FW_CONN_PARQUET,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("[Comparative] Loading Female FlyWire v783 & Male CNS v1.0 parcellated neurons ...")
    fw_df = pd.read_parquet(data_dir / "flywire_v783_neurons_parcellated.parquet")
    mc_df = pd.read_parquet(data_dir / "male_cns_v1_neurons_parcellated.parquet")

    # Homologous cell type in Male CNS: prefer flywireType, fallback to type
    mc_df["homolog_type"] = (
        mc_df["flywireType"].fillna(mc_df["type"]).fillna("").astype(str).str.strip()
    )
    fw_df["homolog_type"] = fw_df["cell_type"].fillna("").astype(str).str.strip()

    fw_types = set(fw_df.loc[fw_df["homolog_type"] != "", "homolog_type"])
    mc_brain = mc_df[~mc_df["macro_lobe"].isin(VNC_MACRO_IDS)]
    mc_types_all = set(mc_df.loc[mc_df["homolog_type"] != "", "homolog_type"])
    mc_types_brain = set(mc_brain.loc[mc_brain["homolog_type"] != "", "homolog_type"])
    shared_types = fw_types & mc_types_all

    fw_cov_neurons = int(fw_df["homolog_type"].isin(shared_types).sum())
    mc_brain_cov_neurons = int(mc_brain["homolog_type"].isin(shared_types).sum())
    print(
        f"[Comparative] Homologous types: {len(shared_types):,} shared "
        f"(Female coverage: {fw_cov_neurons:,}/{len(fw_df):,} = {fw_cov_neurons/len(fw_df)*100:.1f}%, "
        f"Male Brain coverage: {mc_brain_cov_neurons:,}/{len(mc_brain):,} = {mc_brain_cov_neurons/len(mc_brain)*100:.1f}%)"
    )

    # Canonical region & class lookup per homologous cell type (modal in FlyWire)
    type_to_region = (
        fw_df.groupby("homolog_type")["region_id"].agg(lambda s: s.value_counts().index[0]).to_dict()
    )
    type_to_class = (
        fw_df.groupby("homolog_type")["cell_class"]
        .agg(lambda s: s.dropna().value_counts().index[0] if s.dropna().size > 0 else "")
        .to_dict()
    )

    # -------------------------------------------------------------------------
    # Load & aggregate Female FlyWire v783 connectivity by homologous type-pair
    # -------------------------------------------------------------------------
    print(f"[Comparative] Aggregating Female FlyWire v783 connectome: {fw_conn_parquet}")
    fw_conn = pd.read_parquet(
        fw_conn_parquet, columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity"]
    )
    fw_roots = fw_df["root_id"].to_numpy(dtype=np.int64)
    fw_ord = np.argsort(fw_roots)
    fw_sorted = fw_roots[fw_ord]

    fw_pre_id = fw_conn["Presynaptic_ID"].to_numpy(dtype=np.int64)
    fw_post_id = fw_conn["Postsynaptic_ID"].to_numpy(dtype=np.int64)
    fw_w = fw_conn["Connectivity"].to_numpy(dtype=np.int64)

    p1 = np.searchsorted(fw_sorted, fw_pre_id)
    p2 = np.searchsorted(fw_sorted, fw_post_id)
    ok = (
        (p1 < len(fw_df))
        & (p2 < len(fw_df))
        & (fw_sorted[np.minimum(p1, len(fw_df) - 1)] == fw_pre_id)
        & (fw_sorted[np.minimum(p2, len(fw_df) - 1)] == fw_post_id)
    )
    fw_pre_idx = fw_ord[p1[ok]]
    fw_post_idx = fw_ord[p2[ok]]
    fw_w_ok = fw_w[ok]

    fw_t_arr = fw_df["homolog_type"].to_numpy()
    fw_s_arr = fw_df["side"].fillna("").astype(str).to_numpy()

    fw_pairs = _aggregate_type_pairs(fw_t_arr[fw_pre_idx], fw_t_arr[fw_post_idx], fw_w_ok)
    fw_pairs_L = _aggregate_type_pairs(
        fw_t_arr[fw_pre_idx], fw_t_arr[fw_post_idx], fw_w_ok, fw_s_arr[fw_pre_idx], fw_s_arr[fw_post_idx], "left"
    )
    fw_pairs_R = _aggregate_type_pairs(
        fw_t_arr[fw_pre_idx], fw_t_arr[fw_post_idx], fw_w_ok, fw_s_arr[fw_pre_idx], fw_s_arr[fw_post_idx], "right"
    )

    # Neuron-level out/in synapse totals for sexual dimorphism circuits
    fw_out_syn = np.bincount(fw_pre_idx, weights=fw_w_ok, minlength=len(fw_df)).astype(np.int64)
    fw_in_syn = np.bincount(fw_post_idx, weights=fw_w_ok, minlength=len(fw_df)).astype(np.int64)
    fw_df["out_synapses"] = fw_out_syn
    fw_df["in_synapses"] = fw_in_syn
    del fw_conn, fw_pre_id, fw_post_id, fw_w, fw_pre_idx, fw_post_idx, fw_w_ok

    # -------------------------------------------------------------------------
    # Load & aggregate Male CNS v1.0 connectivity by homologous type-pair
    # -------------------------------------------------------------------------
    mc_wt_path = male_raw_dir / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"
    print(f"[Comparative] Aggregating Male CNS v1.0 connectome: {mc_wt_path}")
    mc_wt = ipc.open_file(str(mc_wt_path)).read_all().select(["body_pre", "body_post", "weight"]).to_pandas()

    mc_bodies = mc_df["bodyId"].to_numpy(dtype=np.int64)
    mc_ord = np.argsort(mc_bodies)
    mc_sorted = mc_bodies[mc_ord]

    mc_pre_id = mc_wt["body_pre"].to_numpy(dtype=np.int64)
    mc_post_id = mc_wt["body_post"].to_numpy(dtype=np.int64)
    mc_w = mc_wt["weight"].to_numpy(dtype=np.int64)

    q1 = np.searchsorted(mc_sorted, mc_pre_id)
    q2 = np.searchsorted(mc_sorted, mc_post_id)
    ok_m = (
        (q1 < len(mc_df))
        & (q2 < len(mc_df))
        & (mc_sorted[np.minimum(q1, len(mc_df) - 1)] == mc_pre_id)
        & (mc_sorted[np.minimum(q2, len(mc_df) - 1)] == mc_post_id)
    )
    mc_pre_idx = mc_ord[q1[ok_m]]
    mc_post_idx = mc_ord[q2[ok_m]]
    mc_w_ok = mc_w[ok_m]

    mc_t_arr = mc_df["homolog_type"].to_numpy()
    mc_s_arr = mc_df["side"].fillna("").astype(str).to_numpy()

    mc_pairs = _aggregate_type_pairs(mc_t_arr[mc_pre_idx], mc_t_arr[mc_post_idx], mc_w_ok)
    mc_pairs_L = _aggregate_type_pairs(
        mc_t_arr[mc_pre_idx], mc_t_arr[mc_post_idx], mc_w_ok, mc_s_arr[mc_pre_idx], mc_s_arr[mc_post_idx], "left"
    )
    mc_pairs_R = _aggregate_type_pairs(
        mc_t_arr[mc_pre_idx], mc_t_arr[mc_post_idx], mc_w_ok, mc_s_arr[mc_pre_idx], mc_s_arr[mc_post_idx], "right"
    )
    del mc_wt, mc_pre_id, mc_post_id, mc_w, mc_pre_idx, mc_post_idx, mc_w_ok

    # -------------------------------------------------------------------------
    # 1. Cross-Individual Synaptic Plasticity (Female vs Male)
    # -------------------------------------------------------------------------
    print("[Comparative] Computing circuit-level plasticity & L/R baselines ...")
    # Restrict to pairs where BOTH pre_type and post_type exist in the shared homologous set
    fw_shared = fw_pairs[fw_pairs["pre_type"].isin(shared_types) & fw_pairs["post_type"].isin(shared_types)]
    mc_shared = mc_pairs[mc_pairs["pre_type"].isin(shared_types) & mc_pairs["post_type"].isin(shared_types)]

    merged = fw_shared.merge(mc_shared, on=["pre_type", "post_type"], how="outer", suffixes=("_f", "_m"))
    merged["weight_f"] = merged["weight_f"].fillna(0.0).astype(np.float64)
    merged["weight_m"] = merged["weight_m"].fillna(0.0).astype(np.float64)
    merged["circuit"] = _classify_circuit_pairs(merged, type_to_region, type_to_class)

    # Global scale factor normalizing Male brain matched synapse total to Female matched total
    tot_f_matched = float(merged["weight_f"].sum())
    tot_m_matched = float(merged["weight_m"].sum())
    scale_m_to_f = tot_f_matched / max(1.0, tot_m_matched)
    print(
        f"[Comparative] Matched homologous brain pairs: {len(merged):,} | "
        f"Female syn={tot_f_matched:,.0f}, Male syn={tot_m_matched:,.0f}, scale_M_to_F={scale_m_to_f:.4f}"
    )

    # Intra-individual L vs R merged tables
    fw_lr = fw_pairs_L.merge(fw_pairs_R, on=["pre_type", "post_type"], how="outer", suffixes=("_l", "_r"))
    fw_lr["weight_l"] = fw_lr["weight_l"].fillna(0.0).astype(np.float64)
    fw_lr["weight_r"] = fw_lr["weight_r"].fillna(0.0).astype(np.float64)
    fw_lr["circuit"] = _classify_circuit_pairs(fw_lr, type_to_region, type_to_class)
    fw_lr_scale = float(fw_lr["weight_l"].sum()) / max(1.0, float(fw_lr["weight_r"].sum()))

    mc_lr = mc_pairs_L.merge(mc_pairs_R, on=["pre_type", "post_type"], how="outer", suffixes=("_l", "_r"))
    mc_lr["weight_l"] = mc_lr["weight_l"].fillna(0.0).astype(np.float64)
    mc_lr["weight_r"] = mc_lr["weight_r"].fillna(0.0).astype(np.float64)
    mc_lr["circuit"] = _classify_circuit_pairs(mc_lr, type_to_region, type_to_class)
    mc_lr_scale = float(mc_lr["weight_l"].sum()) / max(1.0, float(mc_lr["weight_r"].sum()))

    circuit_defs = [
        ("KC_to_MBON", "plastic_associative", "Kenyon Cells → MBONs (Associative Memory Synapses)"),
        ("DAN_to_MBON", "plastic_associative", "Dopaminergic Neurons → MBONs (Reinforcement Teaching)"),
        ("MBON_to_SMP_SLP", "plastic_associative", "MBONs → Superior Protocerebrum (Learned Valence Readout)"),
        ("ORN_to_ALPN", "innate_hardwired", "Olfactory Receptors → Antennal Lobe PNs (Hardwired Glomeruli)"),
        ("ALPN_to_LH", "innate_hardwired", "Antennal Lobe PNs → Lateral Horn (Innate Odor Valence)"),
        ("LC_LPLC_to_DN", "innate_hardwired", "Visual Lobula Columnar → Descending Neurons (Escape/Steering)"),
        ("CX_compass", "innate_hardwired", "Central Complex Compass (EPG/PFN/PFL Ring Attractor)"),
    ]

    circuit_results: Dict[str, Any] = {}
    inter_div_shared_by_circuit: Dict[str, np.ndarray] = {}
    inter_div_union_by_circuit: Dict[str, np.ndarray] = {}
    fw_lr_div_shared_by_circuit: Dict[str, np.ndarray] = {}

    # Global whole-brain homologous summary
    global_inter = _evaluate_pair_conservation(
        merged["weight_f"].to_numpy(),
        merged["weight_m"].to_numpy(),
        merged["pre_type"].to_numpy(),
        merged["post_type"].to_numpy(),
        scale_b_to_a=scale_m_to_f,
        min_pair_weight=5.0,
    )
    global_fw_lr = _evaluate_pair_conservation(
        fw_lr["weight_l"].to_numpy(),
        fw_lr["weight_r"].to_numpy(),
        fw_lr["pre_type"].to_numpy(),
        fw_lr["post_type"].to_numpy(),
        scale_b_to_a=fw_lr_scale,
        min_pair_weight=5.0,
    )
    global_mc_lr = _evaluate_pair_conservation(
        mc_lr["weight_l"].to_numpy(),
        mc_lr["weight_r"].to_numpy(),
        mc_lr["pre_type"].to_numpy(),
        mc_lr["post_type"].to_numpy(),
        scale_b_to_a=mc_lr_scale,
        min_pair_weight=5.0,
    )

    for cid, category, label in circuit_defs:
        sub_fm = merged[merged["circuit"] == cid]
        res_fm = _evaluate_pair_conservation(
            sub_fm["weight_f"].to_numpy(),
            sub_fm["weight_m"].to_numpy(),
            sub_fm["pre_type"].to_numpy(),
            sub_fm["post_type"].to_numpy(),
            scale_b_to_a=scale_m_to_f,
            min_pair_weight=5.0,
        )
        sub_fw_lr = fw_lr[fw_lr["circuit"] == cid]
        res_fw_lr = _evaluate_pair_conservation(
            sub_fw_lr["weight_l"].to_numpy(),
            sub_fw_lr["weight_r"].to_numpy(),
            sub_fw_lr["pre_type"].to_numpy(),
            sub_fw_lr["post_type"].to_numpy(),
            scale_b_to_a=fw_lr_scale,
            min_pair_weight=5.0,
        )
        sub_mc_lr = mc_lr[mc_lr["circuit"] == cid]
        res_mc_lr = _evaluate_pair_conservation(
            sub_mc_lr["weight_l"].to_numpy(),
            sub_mc_lr["weight_r"].to_numpy(),
            sub_mc_lr["pre_type"].to_numpy(),
            sub_mc_lr["post_type"].to_numpy(),
            scale_b_to_a=mc_lr_scale,
            min_pair_weight=5.0,
        )

        inter_div_shared_by_circuit[cid] = res_fm.pop("rel_div_shared_array", np.array([]))
        inter_div_union_by_circuit[cid] = res_fm.pop("rel_div_union_array", np.array([]))
        fw_lr_div_shared_by_circuit[cid] = res_fw_lr.pop("rel_div_shared_array", np.array([]))
        res_fw_lr.pop("rel_div_union_array", None)
        res_mc_lr.pop("rel_div_shared_array", None)
        res_mc_lr.pop("rel_div_union_array", None)

        circuit_results[cid] = {
            "category": category,
            "label": label,
            "inter_individual_female_vs_male": res_fm,
            "intra_individual_female_L_vs_R": {
                k: v for k, v in res_fw_lr.items() if k != "top_divergent_pairs"
            },
            "intra_individual_male_L_vs_R": {
                k: v for k, v in res_mc_lr.items() if k != "top_divergent_pairs"
            },
        }

    # Hypothesis tests (Mann-Whitney U + 10,000-iteration permutation test)
    print("[Comparative] Running Mann-Whitney U & 10,000-iteration permutation tests ...")
    plastic_shared = np.concatenate(
        [inter_div_shared_by_circuit["KC_to_MBON"], inter_div_shared_by_circuit["DAN_to_MBON"]]
    )
    innate_shared = np.concatenate(
        [
            inter_div_shared_by_circuit["ORN_to_ALPN"],
            inter_div_shared_by_circuit["CX_compass"],
            inter_div_shared_by_circuit["ALPN_to_LH"],
        ]
    )
    plastic_union = np.concatenate(
        [inter_div_union_by_circuit["KC_to_MBON"], inter_div_union_by_circuit["DAN_to_MBON"]]
    )
    innate_union = np.concatenate(
        [
            inter_div_union_by_circuit["ORN_to_ALPN"],
            inter_div_union_by_circuit["CX_compass"],
            inter_div_union_by_circuit["ALPN_to_LH"],
        ]
    )

    hypothesis_tests = {
        "plastic_KC_DAN_MBON_vs_innate_ORN_CX_LH__shared_pairs": mann_whitney_u_test(
            plastic_shared, innate_shared, n_perm=10000, seed=42
        ),
        "plastic_KC_DAN_MBON_vs_innate_ORN_CX_LH__union_pairs": mann_whitney_u_test(
            plastic_union, innate_union, n_perm=10000, seed=43
        ),
        "KC_to_MBON_vs_CX_compass__shared_pairs": mann_whitney_u_test(
            inter_div_shared_by_circuit["KC_to_MBON"],
            inter_div_shared_by_circuit["CX_compass"],
            n_perm=10000,
            seed=44,
        ),
        "KC_to_MBON_vs_ORN_to_ALPN__shared_pairs": mann_whitney_u_test(
            inter_div_shared_by_circuit["KC_to_MBON"],
            inter_div_shared_by_circuit["ORN_to_ALPN"],
            n_perm=10000,
            seed=45,
        ),
        "KC_to_MBON_vs_ALPN_to_LH__shared_pairs": mann_whitney_u_test(
            inter_div_shared_by_circuit["KC_to_MBON"],
            inter_div_shared_by_circuit["ALPN_to_LH"],
            n_perm=10000,
            seed=46,
        ),
        "DAN_to_MBON_vs_CX_compass__shared_pairs": mann_whitney_u_test(
            inter_div_shared_by_circuit["DAN_to_MBON"],
            inter_div_shared_by_circuit["CX_compass"],
            n_perm=10000,
            seed=47,
        ),
        "KC_to_MBON_inter_individual_vs_intra_L_R_baseline": mann_whitney_u_test(
            inter_div_shared_by_circuit["KC_to_MBON"],
            fw_lr_div_shared_by_circuit["KC_to_MBON"],
            n_perm=10000,
            seed=48,
        ),
    }

    # -------------------------------------------------------------------------
    # 2. Sexual Dimorphism ("Male vs. Female Brain Architecture & Decision Circuits")
    # -------------------------------------------------------------------------
    print("[Comparative] Quantifying Sexual Dimorphism & Courtship vs. Oviposition circuits ...")
    dimorph_vc = mc_df["dimorphism"].dropna().value_counts().to_dict()
    frudsx_vc = mc_df["fruDsx"].dropna().value_counts().to_dict()

    dimorph_by_compartment = {
        "brain_dimorphic_neurons": int(mc_brain["dimorphism"].notna().sum()),
        "vnc_dimorphic_neurons": int(mc_df.loc[mc_df["macro_lobe"].isin(VNC_MACRO_IDS), "dimorphism"].notna().sum()),
        "brain_fru_dsx_neurons": int(mc_brain["fruDsx"].notna().sum()),
        "vnc_fru_dsx_neurons": int(mc_df.loc[mc_df["macro_lobe"].isin(VNC_MACRO_IDS), "fruDsx"].notna().sum()),
    }

    # Sex-specific cell types
    male_specific_types_df = (
        mc_df[mc_df["dimorphism"] == "male-specific"]
        .groupby("homolog_type")
        .agg(
            neuron_count=("bodyId", "count"),
            compartment=("macro_lobe", lambda s: "vnc" if s.isin(VNC_MACRO_IDS).mean() > 0.5 else "brain"),
            out_synapses=("out_synapses", "sum"),
        )
        .sort_values("neuron_count", ascending=False)
    )
    top_male_specific_types = [
        {
            "cell_type": str(ct),
            "neuron_count": int(row["neuron_count"]),
            "compartment": str(row["compartment"]),
            "out_synapses": int(row["out_synapses"]),
        }
        for ct, row in male_specific_types_df.head(25).iterrows()
    ]

    # Female-only brain types (present in Female >= 4 neurons, absent in Male CNS)
    fw_only_types = fw_types - mc_types_all
    fw_only_df = (
        fw_df[fw_df["homolog_type"].isin(fw_only_types)]
        .groupby("homolog_type")
        .agg(
            neuron_count=("root_id", "count"),
            region=("region_id", lambda s: s.value_counts().index[0]),
            out_synapses=("out_synapses", "sum"),
        )
        .sort_values("neuron_count", ascending=False)
    )
    top_female_only_types = [
        {
            "cell_type": str(ct),
            "neuron_count": int(row["neuron_count"]),
            "region": str(row["region"]),
            "out_synapses": int(row["out_synapses"]),
        }
        for ct, row in fw_only_df.head(25).iterrows()
    ]

    # 8 Shared Brain Macro-Lobes comparison (Female FlyWire vs Male CNS Brain)
    shared_brain_lobes = [
        "optic_lobe",
        "visual_pathways",
        "mushroom_body",
        "central_complex",
        "olfactory_chemosensory",
        "mechanosensory_multimodal",
        "central_protocerebrum",
        "motor_output_endocrine",
    ]
    fw_lobe_cnt = fw_df["macro_lobe"].value_counts().to_dict()
    mc_brain_lobe_cnt = mc_brain["macro_lobe"].value_counts().to_dict()
    n_fw_brain = len(fw_df)
    n_mc_brain = len(mc_brain)

    brain_lobe_comparison = []
    for lid in shared_brain_lobes:
        fc = int(fw_lobe_cnt.get(lid, 0))
        mc_c = int(mc_brain_lobe_cnt.get(lid, 0))
        f_pct = fc / n_fw_brain * 100.0
        m_pct = mc_c / n_mc_brain * 100.0
        brain_lobe_comparison.append(
            {
                "macro_lobe_id": lid,
                "female_neurons": fc,
                "female_brain_pct": round(f_pct, 3),
                "male_brain_neurons": mc_c,
                "male_brain_pct": round(m_pct, 3),
                "neuron_delta_male_minus_female": mc_c - fc,
                "pct_point_delta": round(m_pct - f_pct, 3),
            }
        )

    # Targeted Sexual Decision & Courtship / Oviposition Circuits
    sexual_circuit_patterns = [
        ("pC1_social_decision", r"^pC1[a-z]", "Sexually dimorphic social decision hub (pC1a–e: male courtship vs. female receptivity/aggression)"),
        ("pC1d_e_female_aggression", r"^pC1[de]", "Female persistent aggression & social state neurons (pC1d/e)"),
        ("aIPg_aggression_cluster", r"^aIPg", "Sexually dimorphic aggression/social neurons (aIPg family, including male-specific aIPg_m*)"),
        ("mAL_pheromone_inhibition", r"^mAL", "Sexually dimorphic GABAergic pheromone-gating interneurons (mAL, including male-specific mAL_m*)"),
        ("pIP10_song_descending", r"^pIP10", "Male-specific descending pulse-song command neuron (pIP10)"),
        ("vPR6_vPR_song_interneurons", r"^vPR", "Male courtship song VNC/brain interneurons (vPR6 / vPR family)"),
        ("vMS_dMS_TN_vnc_song_cpg", r"^(?:vMS|dMS|TN\d)", "VNC male courtship song pattern generator neurons (vMS / dMS / TN)"),
        ("LC10a_visual_tracking", r"^LC10a", "Visual female-tracking projection neurons gated by courtship arousal (LC10a)"),
        ("oviDN_oviposition_command", r"^(?:oviDN|oDN)", "Female-specific oviposition descending command neurons (oviDNa/b)"),
        ("vpoDN_vpo_receptivity", r"^vpo(?:DN|EN|IN)", "Vaginal plate opening / receptivity circuit (vpoDN/EN/IN)"),
        ("Tm26_male_specific_optic", r"^Tm26", "Male-specific transmedullary visual neurons (Tm26 — largest male-specific optic type)"),
    ]

    sexual_circuits_comparison = []
    fw_type_s = fw_df["homolog_type"].astype(str)
    mc_type_s = mc_df["homolog_type"].astype(str)
    mc_raw_type_s = mc_df["type"].fillna("").astype(str)

    for key, regex, desc in sexual_circuit_patterns:
        m_f = fw_type_s.str.contains(regex, regex=True, na=False)
        m_m = mc_type_s.str.contains(regex, regex=True, na=False) | mc_raw_type_s.str.contains(regex, regex=True, na=False)
        sub_f = fw_df.loc[m_f]
        sub_m = mc_df.loc[m_m]
        sexual_circuits_comparison.append(
            {
                "circuit_id": key,
                "description": desc,
                "pattern": regex,
                "female_neurons": int(len(sub_f)),
                "male_neurons": int(len(sub_m)),
                "neuron_ratio_male_to_female": round(len(sub_m) / max(1, len(sub_f)), 3) if len(sub_f) > 0 else None,
                "female_out_synapses": int(sub_f["out_synapses"].sum()) if len(sub_f) > 0 else 0,
                "male_out_synapses": int(sub_m["out_synapses"].sum()) if len(sub_m) > 0 else 0,
                "female_in_synapses": int(sub_f["in_synapses"].sum()) if len(sub_f) > 0 else 0,
                "male_in_synapses": int(sub_m["in_synapses"].sum()) if len(sub_m) > 0 else 0,
                "male_dimorphic_tagged": int(sub_m["dimorphism"].notna().sum()) if len(sub_m) > 0 else 0,
                "male_fru_dsx_tagged": int(sub_m["fruDsx"].notna().sum()) if len(sub_m) > 0 else 0,
            }
        )

    # Strip numpy arrays from global summaries
    for g in (global_inter, global_fw_lr, global_mc_lr):
        g.pop("rel_div_union_array", None)
        g.pop("rel_div_shared_array", None)

    report = {
        "study_title": "Comparative Connectomics: Female FlyWire v783 vs. Male CNS v1.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": {
            "female_flywire_v783": {
                "total_neurons": int(len(fw_df)),
                "unique_cell_types": int(len(fw_types)),
                "total_synapses_mapped": int(fw_df["out_synapses"].sum()),
            },
            "male_cns_v1": {
                "total_neurons": int(len(mc_df)),
                "brain_neurons": int(len(mc_brain)),
                "vnc_neurons": int(len(mc_df) - len(mc_brain)),
                "unique_homolog_types_all": int(len(mc_types_all)),
                "unique_homolog_types_brain": int(len(mc_types_brain)),
                "total_synapses_mapped": int(mc_df["out_synapses"].sum()),
            },
            "homologous_mapping": {
                "shared_homologous_cell_types": int(len(shared_types)),
                "female_neurons_in_shared_types": fw_cov_neurons,
                "female_neuron_coverage_pct": round(fw_cov_neurons / len(fw_df) * 100.0, 2),
                "male_brain_neurons_in_shared_types": mc_brain_cov_neurons,
                "male_brain_neuron_coverage_pct": round(mc_brain_cov_neurons / len(mc_brain) * 100.0, 2),
                "matched_type_pair_union_count": int(len(merged)),
                "global_scale_factor_male_to_female": round(scale_m_to_f, 5),
            },
        },
        "pillar_1_cross_individual_plasticity": {
            "global_whole_brain_homologous": {
                "inter_individual_female_vs_male": global_inter,
                "intra_individual_female_L_vs_R": {
                    k: v for k, v in global_fw_lr.items() if k != "top_divergent_pairs"
                },
                "intra_individual_male_L_vs_R": {
                    k: v for k, v in global_mc_lr.items() if k != "top_divergent_pairs"
                },
            },
            "circuits": circuit_results,
            "hypothesis_tests": hypothesis_tests,
        },
        "pillar_2_sexual_dimorphism": {
            "dimorphism_counts": {str(k): int(v) for k, v in dimorph_vc.items()},
            "total_dimorphic_annotated_neurons": int(sum(dimorph_vc.values())),
            "fru_dsx_counts": {str(k): int(v) for k, v in frudsx_vc.items()},
            "total_fru_dsx_annotated_neurons": int(sum(frudsx_vc.values())),
            "by_compartment": dimorph_by_compartment,
            "brain_macro_lobe_comparison": brain_lobe_comparison,
            "sexual_decision_circuits": sexual_circuits_comparison,
            "top_male_specific_cell_types": top_male_specific_types,
            "top_female_only_brain_cell_types": top_female_only_types,
        },
    }

    out_path = data_dir / "comparative_female_vs_male.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"[Comparative] Completed in {elapsed:.1f}s -> {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparative connectomics: Female FlyWire v783 vs Male CNS v1.0.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--male-raw-dir", type=Path, default=DEFAULT_MALE_RAW_DIR)
    parser.add_argument("--fw-conn-parquet", type=Path, default=DEFAULT_FW_CONN_PARQUET)
    args = parser.parse_args()
    run_comparative_analysis(
        data_dir=args.data_dir,
        male_raw_dir=args.male_raw_dir,
        fw_conn_parquet=args.fw_conn_parquet,
    )


if __name__ == "__main__":
    main()
