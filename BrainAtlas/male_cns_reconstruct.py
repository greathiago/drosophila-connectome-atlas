"""
3D Volumetric Mesh, Soma Point Cloud, Constellation Edges & Tract Reconstruction
for Janelia FlyEM Male CNS v1.0 (Brain + Cervical Connective + VNC).

Builds a lightweight (< 8 MB) WebGL-ready atlas bundle in:
  BrainAtlasViewer/data/atlases/male_cns_v1/
    manifest.json
    meshes.bin
    meshes_index.json
    neurons_sample.bin
    neurons_sample_meta.json
    constellation_edges.bin
    tracts.json

And safely registers `male_cns_v1` alongside `flywire_v783` in
`BrainAtlasViewer/data/atlases/index.json` while preserving
`default_atlas_id = "flywire_v783"`.

Usage:
  python -m BrainAtlas.male_cns_reconstruct --data-dir <dir> --raw-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc

from .atlas_schema import (
    AtlasIndex,
    AtlasIndexEntry,
    BrainAtlasManifest,
    SCHEMA_VERSION,
)
from .male_cns_parcellation import VNC_MACRO_IDS
from .reconstruct_3d import (
    NT_COLORS,
    NT_ORDER,
    SIDE_ORDER,
    UNIFIED_MIDLINE_REGIONS,
    build_tracts_export,
    compute_explode_direction,
    reconstruct_point_cloud_mesh,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = Path(os.environ.get("ATLAS_OUTPUT_DIR", str(REPO_ROOT / "data" / "brain_atlas")))
DEFAULT_RAW_DIR = Path(os.environ.get("MALE_CNS_RAW_DIR", str(REPO_ROOT / "data" / "male_cns")))
DEFAULT_VIEWER_ATLASES_DIR = REPO_ROOT / "BrainAtlasViewer" / "data" / "atlases"

MALE_CNS_UNIFIED_MIDLINE = frozenset(set(UNIFIED_MIDLINE_REGIONS) | {"vnc_abdominal_ganglion"})


def _sample_stratified_neurons(
    df: pd.DataFrame,
    region_ids: List[str],
    target_total: int = 21000,
    min_per_region: int = 160,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Stratified neuron sample across all 38 Brain + VNC regions so every region
    (including small VNC motor/song and brain MBON/endocrine circuits) is well
    represented, with slight hub-degree bias so real constellation edges are rich.
    """
    rng = np.random.default_rng(seed)
    counts = df["region_id"].value_counts().to_dict()

    quotas: Dict[str, int] = {}
    for rid in region_ids:
        c = int(counts.get(rid, 0))
        quotas[rid] = min(c, min_per_region)

    remaining = max(0, target_total - sum(quotas.values()))
    if remaining > 0:
        # Weight surplus slightly higher for VNC & central regions so the whole-body
        # VNC has crisp visual density alongside the massive Optic Lobe
        weights: Dict[str, float] = {}
        for rid in region_ids:
            surplus = max(0, int(counts.get(rid, 0)) - quotas[rid])
            boost = 1.6 if rid.startswith("vnc_") or rid == "out_descending" else 1.0
            weights[rid] = (surplus ** 0.85) * boost
        w_sum = sum(weights.values())
        if w_sum > 0:
            for rid in region_ids:
                add = int(round(remaining * (weights[rid] / w_sum)))
                quotas[rid] = min(int(counts.get(rid, 0)), quotas[rid] + add)

    frames: List[pd.DataFrame] = []
    for rid in region_ids:
        sub = df[df["region_id"] == rid]
        q = quotas[rid]
        if len(sub) <= q:
            frames.append(sub)
        else:
            # 35% top-degree hubs (maximizes real constellation connectivity) + 65% uniform spatial sample
            n_hub = min(q // 3, len(sub) // 2)
            n_rand = q - n_hub
            tot_deg = (sub["in_degree"] + sub["out_degree"]).to_numpy(dtype=np.int64)
            order = np.argsort(-tot_deg, kind="mergesort")
            hub_idx = order[:n_hub]
            rest_idx = order[n_hub:]
            rand_pick = rng.choice(rest_idx, size=n_rand, replace=False)
            pick = np.concatenate([hub_idx, rand_pick])
            frames.append(sub.iloc[pick])

    sample_df = pd.concat(frames, ignore_index=True)
    perm = rng.permutation(len(sample_df))
    return sample_df.iloc[perm].reset_index(drop=True)


def _build_constellation_edges_bin(
    sample_df: pd.DataFrame,
    weights_feather_path: Path,
    output_path: Path,
    target_edges: int = 32000,
) -> Dict[str, Any]:
    """
    Extract real traced neuron-to-neuron edges connecting endpoints inside
    `sample_df`, guaranteeing rich coverage across Brain, Cervical Connective
    (Brain <-> VNC), and VNC circuits, and pack strictly as `<HHBB` (6 bytes/edge).
    """
    n_sample = len(sample_df)
    assert n_sample <= 65535, f"Sample count {n_sample} exceeds uint16 limit!"

    sampled_body_ids = sample_df["bodyId"].to_numpy(dtype=np.int64)
    sort_ord = np.argsort(sampled_body_ids)
    sorted_bodies = sampled_body_ids[sort_ord]

    sample_reg = sample_df["region_idx"].to_numpy(dtype=np.int32)
    sample_is_vnc = sample_df["macro_lobe"].isin(VNC_MACRO_IDS).to_numpy()
    sample_nt_sign = sample_df["nt_sign"].to_numpy(dtype=np.int8)

    # Read only body_pre, body_post, weight from feather
    wt = ipc.open_file(str(weights_feather_path)).read_all().select(["body_pre", "body_post", "weight"]).to_pandas()
    pre_id = wt["body_pre"].to_numpy(dtype=np.int64)
    post_id = wt["body_post"].to_numpy(dtype=np.int64)
    w_all = wt["weight"].to_numpy(dtype=np.int64)

    p_pre = np.searchsorted(sorted_bodies, pre_id)
    p_post = np.searchsorted(sorted_bodies, post_id)
    ok_pre = (p_pre < n_sample) & (sorted_bodies[np.minimum(p_pre, n_sample - 1)] == pre_id)
    ok_post = (p_post < n_sample) & (sorted_bodies[np.minimum(p_post, n_sample - 1)] == post_id)
    both = ok_pre & ok_post

    src_u = sort_ord[p_pre[both]].astype(np.int32)
    dst_u = sort_ord[p_post[both]].astype(np.int32)
    w_u = w_all[both].astype(np.float64)

    # Remove self-loops
    non_self = src_u != dst_u
    src_u = src_u[non_self]
    dst_u = dst_u[non_self]
    w_u = w_u[non_self]

    total_candidate_edges = len(src_u)
    print(f"[MaleCNS-3D] Candidate real edges inside {n_sample:,} sampled neurons: {total_candidate_edges:,}")

    # Classify edges into 3 anatomical domains:
    #   1. Cervical Connective (Brain <-> VNC)
    #   2. VNC <-> VNC
    #   3. Brain <-> Brain
    src_vnc = sample_is_vnc[src_u]
    dst_vnc = sample_is_vnc[dst_u]
    is_cervical = src_vnc != dst_vnc
    is_vnc = src_vnc & dst_vnc
    is_brain = (~src_vnc) & (~dst_vnc)
    is_inter_reg = sample_reg[src_u] != sample_reg[dst_u]

    selected_mask = np.zeros(total_candidate_edges, dtype=bool)

    def _pick_top_stratified(domain_mask: np.ndarray, budget: int, inter_frac: float = 0.55) -> None:
        idx_all = np.nonzero(domain_mask)[0]
        if len(idx_all) == 0 or budget <= 0:
            return
        if len(idx_all) <= budget:
            selected_mask[idx_all] = True
            return

        # Split budget between inter-regional and intra-regional edges
        inter_i = idx_all[is_inter_reg[idx_all]]
        intra_i = idx_all[~is_inter_reg[idx_all]]
        b_inter = min(len(inter_i), int(round(budget * inter_frac)))
        b_intra = min(len(intra_i), budget - b_inter)
        if b_inter + b_intra < budget:
            extra = budget - (b_inter + b_intra)
            if len(inter_i) > b_inter:
                b_inter = min(len(inter_i), b_inter + extra)
            elif len(intra_i) > b_intra:
                b_intra = min(len(intra_i), b_intra + extra)

        # Stratified by source region within inter & intra
        for pool, sub_b in ((inter_i, b_inter), (intra_i, b_intra)):
            if sub_b <= 0 or len(pool) == 0:
                continue
            if len(pool) <= sub_b:
                selected_mask[pool] = True
                continue
            s_regs = sample_reg[src_u[pool]]
            uniq_r, r_cnt = np.unique(s_regs, return_counts=True)
            sqrt_c = np.sqrt(r_cnt.astype(np.float64))
            quotas = np.maximum(1, np.rint(sub_b * (sqrt_c / max(sqrt_c.sum(), 1.0))).astype(np.int64))
            picked_list: List[np.ndarray] = []
            for r, q in zip(uniq_r, quotas):
                r_pool = pool[s_regs == r]
                if len(r_pool) <= q:
                    picked_list.append(r_pool)
                else:
                    top_k = np.argpartition(-w_u[r_pool], q - 1)[:q]
                    picked_list.append(r_pool[top_k])
            picked = np.concatenate(picked_list) if picked_list else np.array([], dtype=np.int64)
            if len(picked) > sub_b:
                top_k = np.argpartition(-w_u[picked], sub_b - 1)[:sub_b]
                picked = picked[top_k]
            selected_mask[picked] = True

    # Allocate explicit budgets guaranteeing Cervical Connective, VNC, and Brain coverage
    _pick_top_stratified(is_cervical, budget=5000, inter_frac=1.0)
    _pick_top_stratified(is_vnc, budget=9500, inter_frac=0.55)
    _pick_top_stratified(is_brain, budget=target_edges - int(selected_mask.sum()), inter_frac=0.55)

    sel_idx = np.nonzero(selected_mask)[0]
    if len(sel_idx) > target_edges:
        top_k = np.argpartition(-w_u[sel_idx], target_edges - 1)[:target_edges]
        sel_idx = sel_idx[top_k]
    elif len(sel_idx) < target_edges:
        rem = np.nonzero(~selected_mask)[0]
        need = min(target_edges - len(sel_idx), len(rem))
        if need > 0:
            add = rem if len(rem) <= need else rem[np.argpartition(-w_u[rem], need - 1)[:need]]
            sel_idx = np.concatenate([sel_idx, add])

    # Sort final edges by weight descending
    sel_idx = sel_idx[np.argsort(-w_u[sel_idx], kind="mergesort")]
    s_f = src_u[sel_idx]
    d_f = dst_u[sel_idx]
    w_f = w_u[sel_idx]

    # Polarity encoding: 0 = inhibitory (-1), 1 = excitatory (+1), 2 = modulatory/other (0)
    sgn = sample_nt_sign[s_f]
    pol_f = np.where(sgn > 0, 1, np.where(sgn < 0, 0, 2)).astype(np.uint8)

    # Log-scaled weight_norm in [1..255]
    log_w = np.log1p(w_f)
    max_lw = float(log_w.max()) if len(log_w) > 0 else 1.0
    w_norm = np.clip(np.rint(1.0 + 254.0 * (log_w / max(max_lw, 1e-9))), 1.0, 255.0).astype(np.uint8)

    edge_dtype = np.dtype([("src_idx", "<u2"), ("dst_idx", "<u2"), ("weight_norm", "u1"), ("polarity", "u1")])
    assert edge_dtype.itemsize == 6
    packed = np.empty(len(s_f), dtype=edge_dtype)
    packed["src_idx"] = s_f.astype(np.uint16)
    packed["dst_idx"] = d_f.astype(np.uint16)
    packed["weight_norm"] = w_norm
    packed["polarity"] = pol_f

    output_path.write_bytes(packed.tobytes())

    final_cerv = int(np.sum(sample_is_vnc[s_f] != sample_is_vnc[d_f]))
    final_vnc = int(np.sum(sample_is_vnc[s_f] & sample_is_vnc[d_f]))
    final_brain = int(np.sum((~sample_is_vnc[s_f]) & (~sample_is_vnc[d_f])))

    return {
        "edge_count": int(len(packed)),
        "stride_bytes": 6,
        "byte_size": int(output_path.stat().st_size),
        "brain_edges": final_brain,
        "vnc_edges": final_vnc,
        "cervical_connective_edges": final_cerv,
        "polarity_counts": {
            "inhibitory": int(np.sum(pol_f == 0)),
            "excitatory": int(np.sum(pol_f == 1)),
            "modulatory": int(np.sum(pol_f == 2)),
        },
    }


def update_viewer_index_safely(
    atlases_root: Path,
    manifest: BrainAtlasManifest,
    atlas_subdir: str = "male_cns_v1",
) -> Path:
    """
    Register `male_cns_v1` in `BrainAtlasViewer/data/atlases/index.json` while
    preserving `flywire_v783` and keeping `default_atlas_id = "flywire_v783"`.
    """
    index_path = atlases_root / "index.json"
    entry = AtlasIndexEntry(
        atlas_id=manifest.atlas_id,
        title_en=manifest.title_en,
        title_pt=manifest.title_pt,
        species_or_model=manifest.species_or_model,
        neuron_count=int(manifest.global_stats.get("total_neurons", sum(r.neuron_count for r in manifest.regions))),
        edge_count=int(manifest.global_stats.get("total_edges", 0)),
        synapse_count=int(manifest.global_stats.get("total_synapses", 0)),
        region_count=len(manifest.regions),
        macro_lobe_count=len(manifest.macro_lobes),
        manifest_file=f"{atlas_subdir}/manifest.json",
        neurons_file=f"{atlas_subdir}/neurons_sample.bin",
        viewer_ready=True,
    )

    if index_path.exists():
        idx = AtlasIndex.load_json(index_path)
        idx.atlases = [a for a in idx.atlases if a.atlas_id != entry.atlas_id]
        idx.atlases.append(entry)
        # Keep default_atlas_id = "flywire_v783" if present
        if any(a.atlas_id == "flywire_v783" for a in idx.atlases):
            idx.default_atlas_id = "flywire_v783"
    else:
        idx = AtlasIndex(default_atlas_id="flywire_v783", atlases=[entry])

    return idx.save_json(index_path, indent=2)


def run_male_cns_reconstruction(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    viewer_atlases_dir: Path = DEFAULT_VIEWER_ATLASES_DIR,
    target_soma_sample: int = 21000,
    target_constellation_edges: int = 32000,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    parquet_path = data_dir / "male_cns_v1_neurons_parcellated.parquet"
    stats_path = data_dir / "male_cns_v1_connectome_stats.json"
    weights_path = raw_dir / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"
    output_dir = viewer_atlases_dir / "male_cns_v1"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[MaleCNS-3D] Loading parquet: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"[MaleCNS-3D] Loading manifest: {stats_path}")
    manifest = BrainAtlasManifest.load_json(stats_path)

    # Coordinates in male_cns_v1_neurons_parcellated.parquet are ALREADY in canonical
    # Three.js Dorsal/Head-Up space (+X Right, +Y Head/Dorsal, +Z Anterior, VNC along -Y/-Z).
    df["_vx"] = df["x_um"].astype(np.float64)
    df["_vy"] = df["y_um"].astype(np.float64)
    df["_vz"] = df["z_um"].astype(np.float64)

    left_x = df.loc[df["side"] == "left", "_vx"]
    right_x = df.loc[df["side"] == "right", "_vx"]
    x_mid = 0.5 * (float(left_x.mean()) + float(right_x.mean())) if (len(left_x) > 0 and len(right_x) > 0) else 0.0
    brain_center = np.array([x_mid, float(df["_vy"].mean()), float(df["_vz"].mean())], dtype=np.float64)

    region_spec_map = {r.id: r for r in manifest.regions}
    submeshes_meta: List[Dict[str, Any]] = []
    bin_chunks: List[bytes] = []
    byte_cursor = 0

    submesh_centroids: Dict[Tuple[str, str], np.ndarray] = {}
    region_centroids_3d: Dict[str, np.ndarray] = {}
    region_mesh_stats: Dict[str, Dict[str, Any]] = {}
    total_vertices = 0
    total_triangles = 0

    def _align4(buf_list: List[bytes], cursor: int) -> int:
        rem = cursor % 4
        if rem != 0:
            pad = 4 - rem
            buf_list.append(b"\x00" * pad)
            cursor += pad
        return cursor

    print(f"[MaleCNS-3D] Reconstructing 3D watertight volumetric meshes for {len(manifest.regions)} regions ...")
    for reg in manifest.regions:
        rid = reg.id
        sub_df = df[df["region_id"] == rid]
        all_pts = sub_df[["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)
        region_centroids_3d[rid] = all_pts.mean(axis=0)

        components: List[Tuple[str, np.ndarray]] = []
        if rid in MALE_CNS_UNIFIED_MIDLINE:
            components.append(("center", all_pts))
        else:
            side_s = sub_df["side"].fillna("center").astype(str)
            left_pts = sub_df.loc[side_s == "left", ["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)
            right_pts = sub_df.loc[side_s == "right", ["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)
            center_pts = sub_df.loc[side_s == "center", ["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)

            if 0 < len(center_pts) < 40:
                ex_l = center_pts[center_pts[:, 0] < x_mid]
                ex_r = center_pts[center_pts[:, 0] >= x_mid]
                if len(ex_l) > 0:
                    left_pts = np.concatenate([left_pts, ex_l], axis=0) if len(left_pts) else ex_l
                if len(ex_r) > 0:
                    right_pts = np.concatenate([right_pts, ex_r], axis=0) if len(right_pts) else ex_r
                center_pts = np.zeros((0, 3), dtype=np.float64)

            if len(left_pts) > 0:
                components.append(("left", left_pts))
            if len(right_pts) > 0:
                components.append(("right", right_pts))
            if len(center_pts) >= 40:
                components.append(("center", center_pts))
            if not components:
                components.append(("center", all_pts))

        reg_vol = 0.0
        reg_area = 0.0
        reg_verts = 0
        reg_tris = 0
        reg_submesh_ids: List[str] = []

        for side_label, comp_pts in components:
            # Tune voxel grid across 38 regions so total triangles stay cleanly in ~65k-85k
            tgt_vox = 11 if len(comp_pts) >= 2000 else (10 if len(comp_pts) >= 350 else 9)
            mesh_data = reconstruct_point_cloud_mesh(
                comp_pts,
                target_axis_voxels=tgt_vox,
                pitch_bounds_um=(13.5, 28.0),
            )
            verts = np.ascontiguousarray(mesh_data["vertices"], dtype=np.float32)
            norms = np.ascontiguousarray(mesh_data["normals"], dtype=np.float32)
            faces = np.ascontiguousarray(mesh_data["faces"], dtype=np.uint32)

            v_bytes = verts.tobytes()
            n_bytes = norms.tobytes()
            i_bytes = faces.tobytes()

            byte_cursor = _align4(bin_chunks, byte_cursor)
            pos_offset = byte_cursor
            bin_chunks.append(v_bytes)
            byte_cursor += len(v_bytes)

            norm_offset = byte_cursor
            bin_chunks.append(n_bytes)
            byte_cursor += len(n_bytes)

            idx_offset = byte_cursor
            bin_chunks.append(i_bytes)
            byte_cursor += len(i_bytes)

            sub_id = f"{rid}__{side_label}"
            c_arr = np.array(mesh_data["centroid_um"], dtype=np.float64)
            submesh_centroids[(rid, side_label)] = c_arr
            explode_dir = compute_explode_direction(c_arr, brain_center, rid, side_label)

            submeshes_meta.append(
                {
                    "id": sub_id,
                    "region_id": rid,
                    "macro_lobe_id": reg.macro_lobe_id,
                    "side": side_label,
                    "color_hex": reg.color_hex,
                    "neuron_count": int(len(comp_pts)),
                    "vertex_count": int(len(verts)),
                    "triangle_count": int(len(faces)),
                    "positions_byte_offset": pos_offset,
                    "normals_byte_offset": norm_offset,
                    "indices_byte_offset": idx_offset,
                    "index_type": "uint32",
                    "centroid_um": [round(float(x), 3) for x in mesh_data["centroid_um"]],
                    "bbox_min_um": [round(float(x), 3) for x in mesh_data["bbox_min_um"]],
                    "bbox_max_um": [round(float(x), 3) for x in mesh_data["bbox_max_um"]],
                    "explode_dir": explode_dir,
                    "volume_um3": round(float(mesh_data["volume_um3"]), 2),
                    "surface_area_um2": round(float(mesh_data["surface_area_um2"]), 2),
                    "pitch_um": mesh_data["pitch_um"],
                    "sigma_um": mesh_data["sigma_um"],
                }
            )
            reg_vol += mesh_data["volume_um3"]
            reg_area += mesh_data["surface_area_um2"]
            reg_verts += len(verts)
            reg_tris += len(faces)
            reg_submesh_ids.append(sub_id)
            total_vertices += len(verts)
            total_triangles += len(faces)

        region_mesh_stats[rid] = {
            "mesh_volume_um3": round(reg_vol, 2),
            "mesh_surface_area_um2": round(reg_area, 2),
            "vertex_count": reg_verts,
            "triangle_count": reg_tris,
            "submesh_ids": reg_submesh_ids,
            "explode_dir": compute_explode_direction(region_centroids_3d[rid], brain_center, rid, "center"),
        }

    # Write meshes.bin & meshes_index.json
    meshes_bin_path = output_dir / "meshes.bin"
    with meshes_bin_path.open("wb") as f:
        for chunk in bin_chunks:
            f.write(chunk)

    meshes_index_path = output_dir / "meshes_index.json"
    with meshes_index_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": SCHEMA_VERSION,
                "atlas_id": manifest.atlas_id,
                "binary_file": "meshes.bin",
                "coordinate_frame": "threejs_dorsal_up_um",
                "brain_center_um": [round(float(x), 3) for x in brain_center],
                "total_submeshes": len(submeshes_meta),
                "total_vertices": total_vertices,
                "total_triangles": total_triangles,
                "submeshes": submeshes_meta,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Stratified Soma Point Cloud (with degree byte channel at N * 15)
    region_ids = [r.id for r in manifest.regions]
    region_to_idx = {rid: i for i, rid in enumerate(region_ids)}
    nt_to_idx = {nt: i for i, nt in enumerate(NT_ORDER)}
    side_to_idx = {s: i for i, s in enumerate(SIDE_ORDER)}

    sample_df = _sample_stratified_neurons(
        df=df,
        region_ids=region_ids,
        target_total=target_soma_sample,
        min_per_region=160,
        seed=42,
    )
    n_sample = len(sample_df)

    soma_xyz = sample_df[["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float32)
    soma_reg = sample_df["region_id"].map(region_to_idx).fillna(0).to_numpy(dtype=np.uint8)
    soma_nt = sample_df["top_nt"].map(nt_to_idx).fillna(nt_to_idx["unknown"]).to_numpy(dtype=np.uint8)
    soma_side = sample_df["side"].map(side_to_idx).fillna(2).to_numpy(dtype=np.uint8)

    # Log-normalized total degree (in_degree + out_degree) in [0..255]
    tot_deg = (sample_df["in_degree"] + sample_df["out_degree"]).to_numpy(dtype=np.float64)
    log_deg = np.log1p(tot_deg)
    max_ld = float(log_deg.max()) if len(log_deg) > 0 else 1.0
    soma_deg = np.clip(np.rint(255.0 * (log_deg / max(max_ld, 1e-9))), 0.0, 255.0).astype(np.uint8)

    pos_bytes = np.ascontiguousarray(soma_xyz, dtype=np.float32).tobytes()
    reg_bytes = np.ascontiguousarray(soma_reg, dtype=np.uint8).tobytes()
    nt_bytes = np.ascontiguousarray(soma_nt, dtype=np.uint8).tobytes()
    side_bytes = np.ascontiguousarray(soma_side, dtype=np.uint8).tobytes()
    deg_bytes = np.ascontiguousarray(soma_deg, dtype=np.uint8).tobytes()

    soma_bin_path = output_dir / "neurons_sample.bin"
    with soma_bin_path.open("wb") as f:
        f.write(pos_bytes)
        f.write(reg_bytes)
        f.write(nt_bytes)
        f.write(side_bytes)
        f.write(deg_bytes)

    assert len(pos_bytes) == n_sample * 12
    assert soma_bin_path.stat().st_size == n_sample * 16

    # Real Traced Constellation Edges (<HHBB, 6 bytes/edge)
    constellation_path = output_dir / "constellation_edges.bin"
    edge_stats = _build_constellation_edges_bin(
        sample_df=sample_df,
        weights_feather_path=weights_path,
        output_path=constellation_path,
        target_edges=target_constellation_edges,
    )

    soma_meta_path = output_dir / "neurons_sample_meta.json"
    with soma_meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": SCHEMA_VERSION,
                "atlas_id": manifest.atlas_id,
                "binary_file": "neurons_sample.bin",
                "neuron_count": n_sample,
                "total_brain_neurons": int(len(df)),
                "positions_byte_offset": 0,
                "region_idx_byte_offset": n_sample * 12,
                "nt_idx_byte_offset": n_sample * 13,
                "side_idx_byte_offset": n_sample * 14,
                "degree_byte_offset": n_sample * 15,
                "constellation_edges_file": "constellation_edges.bin",
                "constellation_edge_count": edge_stats["edge_count"],
                "constellation_edge_stride_bytes": 6,
                "region_ids": region_ids,
                "region_colors": [region_spec_map[rid].color_hex for rid in region_ids],
                "nt_names": NT_ORDER,
                "nt_colors": [NT_COLORS[nt] for nt in NT_ORDER],
                "side_names": SIDE_ORDER,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Top 150 Curved Tracts
    tracts_export = build_tracts_export(
        manifest=manifest,
        submesh_centroids=submesh_centroids,
        region_centroids=region_centroids_3d,
        brain_center=brain_center,
    )
    tracts_path = output_dir / "tracts.json"
    with tracts_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": SCHEMA_VERSION,
                "atlas_id": manifest.atlas_id,
                "tract_count": len(tracts_export),
                "tracts": tracts_export,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Enrich manifest
    for r in manifest.regions:
        st = region_mesh_stats[r.id]
        r.mesh_file = "meshes.bin"
        r.extra = dict(r.extra or {})
        r.extra.update(
            {
                "mesh_volume_um3": st["mesh_volume_um3"],
                "mesh_surface_area_um2": st["mesh_surface_area_um2"],
                "vertex_count": st["vertex_count"],
                "triangle_count": st["triangle_count"],
                "submesh_ids": st["submesh_ids"],
                "explode_dir": st["explode_dir"],
            }
        )

    manifest.global_stats = dict(manifest.global_stats or {})
    manifest.global_stats.update(
        {
            "viewer_coordinate_transform": "canonical_threejs_head_up_pitch_45deg",
            "brain_center_um": [round(float(x), 3) for x in brain_center],
            "total_submeshes": len(submeshes_meta),
            "total_mesh_vertices": total_vertices,
            "total_mesh_triangles": total_triangles,
            "total_mesh_volume_um3": round(sum(s["volume_um3"] for s in submeshes_meta), 2),
            "soma_sample_count": n_sample,
            "constellation_edges": edge_stats,
        }
    )

    manifest.files = {
        "manifest": "manifest.json",
        "meshes_bin": "meshes.bin",
        "meshes_index": "meshes_index.json",
        "neurons_sample_bin": "neurons_sample.bin",
        "neurons_sample_meta": "neurons_sample_meta.json",
        "constellation_edges": "constellation_edges.bin",
        "tracts": "tracts.json",
    }

    errors = manifest.validate()
    if errors:
        raise ValueError(f"Male CNS viewer manifest validation failed: {errors}")

    manifest_path = manifest.save_json(output_dir / "manifest.json", indent=2)
    index_path = update_viewer_index_safely(viewer_atlases_dir, manifest, atlas_subdir="male_cns_v1")

    bundle_files = [
        manifest_path,
        meshes_bin_path,
        meshes_index_path,
        soma_bin_path,
        soma_meta_path,
        constellation_path,
        tracts_path,
    ]
    file_sizes = {p.name: p.stat().st_size for p in bundle_files}
    total_bytes = sum(file_sizes.values())
    elapsed = time.perf_counter() - t0

    summary = {
        "output_dir": str(output_dir),
        "index_path": str(index_path),
        "elapsed_sec": round(elapsed, 2),
        "total_submeshes": len(submeshes_meta),
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "soma_sample_count": n_sample,
        "constellation_edges": edge_stats,
        "tract_count": len(tracts_export),
        "file_sizes_bytes": file_sizes,
        "total_bundle_bytes": total_bytes,
        "total_bundle_mb": round(total_bytes / (1024 * 1024), 3),
    }
    print(f"[MaleCNS-3D] Reconstructed bundle in {elapsed:.1f}s | Total size: {summary['total_bundle_mb']:.3f} MB")
    print(json.dumps(summary, indent=2))
    assert total_bytes < 8 * 1024 * 1024, f"Bundle size {total_bytes} exceeds 8 MB budget!"
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct 3D WebGL bundle for Male CNS v1.0.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--viewer-atlases-dir", type=Path, default=DEFAULT_VIEWER_ATLASES_DIR)
    parser.add_argument("--target-soma-sample", type=int, default=21000)
    parser.add_argument("--target-constellation-edges", type=int, default=32000)
    args = parser.parse_args()
    run_male_cns_reconstruction(
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        viewer_atlases_dir=args.viewer_atlases_dir,
        target_soma_sample=args.target_soma_sample,
        target_constellation_edges=args.target_constellation_edges,
    )


if __name__ == "__main__":
    main()
