"""
3D Anatomical Geometry Validation Pipeline (`BrainAtlas/validate_geometry.py`).

Validates the reconstructed 58-submesh FlyWire v783 volumetric atlas against
official `navis-flybrains` reference templates:
  - FLYWIRE_whole_brain.ply  (FAFB14 whole brain, nm -> um)
  - FLYWIRE.ply              (FAFB14 central brain + optic neuropil, nm -> um)
  - JRC2018F.ply             (JRC2018 Female template, um)

Computes on an isotropic 8.0 um 3D voxel grid:
  - 3D Dice Similarity Coefficient (DSC) & IoU (Jaccard)
  - 95th percentile symmetric Hausdorff distance (HD95, um)
  - Mean symmetric surface distance (MSD, um)
  - Volume ratio (reconstructed / reference)
  - Per-region neuron enclosure rate (all 139,248 neurons, inside or <= 1 voxel)
  - Bilateral Left/Right volume symmetry & mirror-overlap Dice

Outputs:
  - <data_dir>/brain_atlas/flywire_v783_geometry_validation.json
  - BrainAtlasViewer/data/atlases/flywire_v783/validation.json

Usage:
  python -m BrainAtlas.validate_geometry [--data-dir <path>]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import trimesh

from .atlas_schema import SCHEMA_VERSION
from .reconstruct_3d import fafb_to_viewer_coords

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = Path(os.environ.get("FLYWIRE_ATLAS_DATA_DIR", str(REPO_ROOT / "data")))
DEFAULT_ATLAS_DIR = REPO_ROOT / "BrainAtlasViewer" / "data" / "atlases" / "flywire_v783"

REF_MESH_URLS = {
    "FLYWIRE_whole_brain.ply": "https://raw.githubusercontent.com/navis-org/navis-flybrains/master/flybrains/meshes/FLYWIRE_whole_brain.ply",
    "FLYWIRE.ply": "https://raw.githubusercontent.com/navis-org/navis-flybrains/master/flybrains/meshes/FLYWIRE.ply",
    "JRC2018F.ply": "https://raw.githubusercontent.com/navis-org/navis-flybrains/master/flybrains/meshes/JRC2018F.ply",
}


# ---------------------------------------------------------------------------
# Reference Mesh Download & Loading
# ---------------------------------------------------------------------------
def ensure_reference_meshes(ref_dir: Path) -> Dict[str, Path]:
    ref_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for fname, url in REF_MESH_URLS.items():
        p = ref_dir / fname
        if not p.exists():
            print(f"[validate_geometry] Downloading {fname} -> {p}")
            urllib.request.urlretrieve(url, p)
        paths[fname] = p
    return paths


def load_reconstructed_submeshes(atlas_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    manifest = json.loads((atlas_dir / "manifest.json").read_text(encoding="utf-8"))
    meshes_index = json.loads((atlas_dir / "meshes_index.json").read_text(encoding="utf-8"))
    raw = (atlas_dir / "meshes.bin").read_bytes()

    submeshes: List[Dict[str, Any]] = []
    for sm in meshes_index["submeshes"]:
        nv = int(sm["vertex_count"])
        nf = int(sm["triangle_count"])
        v_off = int(sm["positions_byte_offset"])
        i_off = int(sm["indices_byte_offset"])

        verts = np.frombuffer(raw, dtype=np.float32, count=nv * 3, offset=v_off).reshape(nv, 3).copy()
        faces = np.frombuffer(raw, dtype=np.uint32, count=nf * 3, offset=i_off).reshape(nf, 3).copy()
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        submeshes.append(
            {
                "meta": sm,
                "mesh": mesh,
                "vertices": verts,
                "faces": faces,
            }
        )
    return manifest, meshes_index, submeshes


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Voxelization & Surface Distance Metrics
# ---------------------------------------------------------------------------
def voxelize_mesh_on_grid(
    mesh: trimesh.Trimesh,
    origin: np.ndarray,
    shape: Tuple[int, int, int],
    pitch: float,
) -> np.ndarray:
    """
    Voxelize a triangle mesh onto a shared 3D grid `(origin, shape, pitch)` using
    trimesh's surface voxelizer + morphological 3D interior flood-fill (handles
    both watertight and slightly open reference meshes robustly).
    """
    nx, ny, nz = shape
    occ = np.zeros(shape, dtype=bool)
    if len(mesh.faces) == 0:
        return occ

    # Sample surface triangles densely enough that every intersected voxel is hit
    # Using trimesh.voxel.creation.voxelize on the mesh shifted so voxel centers align with `origin`
    # Actually, direct triangle rasterization by dense barycentric subdivision + 3D exterior flood-fill
    # is exact on the shared grid and avoids any half-voxel shift!
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    # Estimate max edge length in voxels to choose subdivision density
    e01 = np.linalg.norm(v1 - v0, axis=1)
    e12 = np.linalg.norm(v2 - v1, axis=1)
    e20 = np.linalg.norm(v0 - v2, axis=1)
    max_e = np.maximum(np.maximum(e01, e12), e20)

    # Rasterize vertices first
    all_pts_list = [verts]

    # Subdivide triangles with edges > 0.65 * pitch
    step_um = 0.55 * pitch
    # Bucket by required subdivision count (1..24)
    n_sub = np.clip(np.ceil(max_e / step_um).astype(np.int32), 1, 24)

    # Always include centroids for triangles with n_sub == 1
    m1 = n_sub == 1
    if np.any(m1):
        all_pts_list.append((v0[m1] + v1[m1] + v2[m1]) / 3.0)

    for k in np.unique(n_sub):
        if k <= 1:
            continue
        mk = n_sub == k
        a = v0[mk]
        b = v1[mk]
        c = v2[mk]
        # Barycentric grid of (i, j) with i + j <= k
        us, vs = [], []
        for i in range(k + 1):
            for j in range(k + 1 - i):
                us.append(i / k)
                vs.append(j / k)
        u = np.array(us, dtype=np.float64)[None, :, None]  # [1, M, 1]
        v = np.array(vs, dtype=np.float64)[None, :, None]
        w = 1.0 - u - v
        pts_k = w * a[:, None, :] + u * b[:, None, :] + v * c[:, None, :]
        all_pts_list.append(pts_k.reshape(-1, 3))

    surf_pts = np.concatenate(all_pts_list, axis=0)
    ijk = np.floor((surf_pts - origin[None, :]) / pitch + 0.5).astype(np.int32)
    in_bounds = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < nx)
        & (ijk[:, 1] >= 0) & (ijk[:, 1] < ny)
        & (ijk[:, 2] >= 0) & (ijk[:, 2] < nz)
    )
    ijk = ijk[in_bounds]
    surface_mask = np.zeros(shape, dtype=bool)
    surface_mask[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    # 3D exterior flood-fill on a 1-voxel padded grid to fill the enclosed interior
    padded = np.zeros((nx + 2, ny + 2, nz + 2), dtype=bool)
    padded[1:-1, 1:-1, 1:-1] = surface_mask

    # Fast iterative 6-connected exterior BFS using NumPy frontier expansion
    exterior = np.zeros_like(padded, dtype=bool)
    exterior[0, :, :] = True
    exterior[-1, :, :] = True
    exterior[:, 0, :] = True
    exterior[:, -1, :] = True
    exterior[:, :, 0] = True
    exterior[:, :, -1] = True
    exterior &= ~padded

    frontier = exterior.copy()
    while np.any(frontier):
        nbr = np.zeros_like(exterior)
        nbr[1:, :, :] |= frontier[:-1, :, :]
        nbr[:-1, :, :] |= frontier[1:, :, :]
        nbr[:, 1:, :] |= frontier[:, :-1, :]
        nbr[:, :-1, :] |= frontier[:, 1:, :]
        nbr[:, :, 1:] |= frontier[:, :, :-1]
        nbr[:, :, :-1] |= frontier[:, :, 1:]
        new_ext = nbr & (~padded) & (~exterior)
        exterior |= new_ext
        frontier = new_ext

    filled = ~exterior[1:-1, 1:-1, 1:-1]
    return filled


def extract_surface_voxels(occ: np.ndarray, origin: np.ndarray, pitch: float) -> np.ndarray:
    """Return 3D centers (um) of boundary voxels (occupied voxels with >=1 empty 6-neighbor)."""
    if not np.any(occ):
        return np.zeros((0, 3), dtype=np.float64)
    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    interior = (
        padded[2:, 1:-1, 1:-1]
        & padded[:-2, 1:-1, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 1:-1, 2:]
        & padded[1:-1, 1:-1, :-2]
    )
    boundary = occ & (~interior)
    ijk = np.argwhere(boundary)
    return origin[None, :] + ijk.astype(np.float64) * pitch


def directed_surface_distances(pts_a: np.ndarray, pts_b: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Compute exact Euclidean nearest-neighbor distance from every point in A to B in pure NumPy."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return np.zeros(0, dtype=np.float64)
    a32 = np.ascontiguousarray(pts_a, dtype=np.float32)
    b32 = np.ascontiguousarray(pts_b, dtype=np.float32)
    b_norm2 = np.sum(b32 * b32, axis=1)[None, :]  # [1, M]
    min_d2 = np.empty(len(a32), dtype=np.float32)
    for start in range(0, len(a32), chunk):
        end = min(start + chunk, len(a32))
        ac = a32[start:end]
        a_norm2 = np.sum(ac * ac, axis=1, keepdims=True)
        d2 = a_norm2 + b_norm2 - 2.0 * (ac @ b32.T)
        np.maximum(d2, 0.0, out=d2)
        min_d2[start:end] = np.min(d2, axis=1)
    return np.sqrt(min_d2.astype(np.float64))


def compute_volumetric_agreement(
    occ_rec: np.ndarray,
    occ_ref: np.ndarray,
    origin: np.ndarray,
    pitch: float,
) -> Dict[str, Any]:
    """Compute Dice, IoU, HD95 (um), Mean Symmetric Surface Distance (um), and Volume Ratio."""
    n_rec = int(np.sum(occ_rec))
    n_ref = int(np.sum(occ_ref))
    n_inter = int(np.sum(occ_rec & occ_ref))
    n_union = int(np.sum(occ_rec | occ_ref))

    dice = (2.0 * n_inter) / max(n_rec + n_ref, 1)
    iou = n_inter / max(n_union, 1)
    vol_voxel = float(pitch ** 3)
    vol_rec_um3 = n_rec * vol_voxel
    vol_ref_um3 = n_ref * vol_voxel
    vol_ratio = vol_rec_um3 / max(vol_ref_um3, 1.0)

    surf_rec = extract_surface_voxels(occ_rec, origin, pitch)
    surf_ref = extract_surface_voxels(occ_ref, origin, pitch)

    d_rec_to_ref = directed_surface_distances(surf_rec, surf_ref)
    d_ref_to_rec = directed_surface_distances(surf_ref, surf_rec)
    all_d = np.concatenate([d_rec_to_ref, d_ref_to_rec]) if (len(d_rec_to_ref) and len(d_ref_to_rec)) else np.zeros(1)

    hd95_um = float(np.percentile(all_d, 95))
    msd_um = float(np.mean(all_d))
    hd95_rec_to_ref = float(np.percentile(d_rec_to_ref, 95)) if len(d_rec_to_ref) else 0.0
    hd95_ref_to_rec = float(np.percentile(d_ref_to_rec, 95)) if len(d_ref_to_rec) else 0.0

    return {
        "voxel_pitch_um": float(pitch),
        "dice_dsc": round(float(dice), 4),
        "iou_jaccard": round(float(iou), 4),
        "hd95_um": round(hd95_um, 2),
        "hd95_rec_to_ref_um": round(hd95_rec_to_ref, 2),
        "hd95_ref_to_rec_um": round(hd95_ref_to_rec, 2),
        "mean_symmetric_surface_dist_um": round(msd_um, 2),
        "reconstructed_volume_um3": round(vol_rec_um3, 1),
        "reference_volume_um3": round(vol_ref_um3, 1),
        "volume_ratio": round(float(vol_ratio), 4),
        "reconstructed_voxels": n_rec,
        "reference_voxels": n_ref,
        "intersection_voxels": n_inter,
    }


def make_shared_grid(
    meshes: Sequence[trimesh.Trimesh],
    pitch: float = 8.0,
    pad_voxels: int = 3,
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    bmin = np.min([m.bounds[0] for m in meshes], axis=0) - pad_voxels * pitch
    bmax = np.max([m.bounds[1] for m in meshes], axis=0) + pad_voxels * pitch
    shape = tuple(int(np.ceil((bmax[a] - bmin[a]) / pitch)) + 1 for a in range(3))
    return bmin.astype(np.float64), shape


def dilate_3d_one_voxel(occ: np.ndarray) -> np.ndarray:
    """26-connected 1-voxel dilation in pure NumPy."""
    p = np.pad(occ, 1, mode="constant", constant_values=False)
    out = np.zeros_like(occ, dtype=bool)
    for dx in (0, 1, 2):
        sx = slice(dx, dx + occ.shape[0])
        for dy in (0, 1, 2):
            sy = slice(dy, dy + occ.shape[1])
            for dz in (0, 1, 2):
                sz = slice(dz, dz + occ.shape[2])
                out |= p[sx, sy, sz]
    return out


# ---------------------------------------------------------------------------
# Main Validation Routine
# ---------------------------------------------------------------------------
def run_geometry_validation(
    data_dir: Path,
    atlas_dir: Path,
    pitch_um: float = 8.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ref_dir = data_dir / "cache" / "ref_meshes"
    ref_paths = ensure_reference_meshes(ref_dir)

    print(f"[validate_geometry] Loading reconstructed bundle from {atlas_dir}")
    manifest, meshes_index, submeshes = load_reconstructed_submeshes(atlas_dir)
    origin_raw_um = np.array(manifest["coordinate_system"]["origin_raw_um"], dtype=np.float64)
    brain_center_um = np.array(meshes_index["brain_center_um"], dtype=np.float64)

    # Load and transform official reference meshes into Dorsal-Up viewer coordinates
    def load_fafb_ref(path: Path) -> trimesh.Trimesh:
        m = trimesh.load(path, force="mesh")
        verts_um = np.asarray(m.vertices, dtype=np.float64) / 1000.0  # nm -> um
        verts_centered = verts_um - origin_raw_um[None, :]
        verts_viewer = fafb_to_viewer_coords(verts_centered)
        return trimesh.Trimesh(vertices=verts_viewer, faces=m.faces, process=False)

    ref_whole = load_fafb_ref(ref_paths["FLYWIRE_whole_brain.ply"])
    ref_central = load_fafb_ref(ref_paths["FLYWIRE.ply"])

    # JRC2018F is already in micrometers (um) in image-like dorsal-down coords -> apply (x, -y, -z)
    raw_jrc = trimesh.load(ref_paths["JRC2018F.ply"], force="mesh")
    jrc_verts = fafb_to_viewer_coords(np.asarray(raw_jrc.vertices, dtype=np.float64))
    jrc_centroid = jrc_verts.mean(axis=0)

    # Separate whole-brain vs central-brain (excluding optic_lobe / ol_*) submeshes
    all_rec_meshes = [s["mesh"] for s in submeshes]
    central_rec_meshes = [
        s["mesh"]
        for s in submeshes
        if s["meta"]["macro_lobe_id"] != "optic_lobe" and not s["meta"]["region_id"].startswith("ol_")
    ]

    # Align JRC2018F rigidly to central brain centroid (and also compute isotropic-scale aligned version)
    central_concat = trimesh.util.concatenate(central_rec_meshes)
    whole_concat = trimesh.util.concatenate(all_rec_meshes)

    central_centroid = central_concat.vertices.mean(axis=0)
    ref_jrc_rigid = trimesh.Trimesh(
        vertices=(jrc_verts - jrc_centroid[None, :]) + central_centroid[None, :],
        faces=raw_jrc.faces,
        process=False,
    )

    # Also align JRC2018F rigidly to whole-brain centroid (since JRC2018F template includes optic lobes)
    whole_centroid = whole_concat.vertices.mean(axis=0)
    ref_jrc_whole_rigid = trimesh.Trimesh(
        vertices=(jrc_verts - jrc_centroid[None, :]) + whole_centroid[None, :],
        faces=raw_jrc.faces,
        process=False,
    )
    # Isotropic-scale similarity alignment of JRC2018F to FAFB whole brain
    whole_ext = whole_concat.bounds[1] - whole_concat.bounds[0]
    jrc_ext = ref_jrc_whole_rigid.bounds[1] - ref_jrc_whole_rigid.bounds[0]
    iso_scale = float(np.cbrt(np.prod(whole_ext) / max(np.prod(jrc_ext), 1.0)))
    ref_jrc_whole_scaled = trimesh.Trimesh(
        vertices=((jrc_verts - jrc_centroid[None, :]) * iso_scale) + whole_centroid[None, :],
        faces=raw_jrc.faces,
        process=False,
    )

    # Shared 8 um voxel grid covering all reconstructed and reference meshes
    grid_origin, grid_shape = make_shared_grid(
        [whole_concat, ref_whole, ref_central, ref_jrc_rigid, ref_jrc_whole_scaled],
        pitch=pitch_um,
        pad_voxels=3,
    )
    print(f"[validate_geometry] Shared {pitch_um} um voxel grid shape: {grid_shape} ({int(np.prod(grid_shape)):,} voxels)")

    # Voxelize each reconstructed submesh individually and union into whole-brain & central-brain masks
    occ_whole_rec = np.zeros(grid_shape, dtype=bool)
    occ_central_rec = np.zeros(grid_shape, dtype=bool)
    submesh_occ_by_region: Dict[str, np.ndarray] = {}
    submesh_occ_by_id: Dict[str, np.ndarray] = {}

    for sm in submeshes:
        rid = sm["meta"]["region_id"]
        sid = sm["meta"]["id"]
        occ_s = voxelize_mesh_on_grid(sm["mesh"], grid_origin, grid_shape, pitch_um)
        submesh_occ_by_id[sid] = occ_s
        occ_whole_rec |= occ_s
        if sm["meta"]["macro_lobe_id"] != "optic_lobe" and not rid.startswith("ol_"):
            occ_central_rec |= occ_s
        if rid not in submesh_occ_by_region:
            submesh_occ_by_region[rid] = occ_s.copy()
        else:
            submesh_occ_by_region[rid] |= occ_s

    print("[validate_geometry] Voxelizing official reference templates...")
    occ_ref_whole = voxelize_mesh_on_grid(ref_whole, grid_origin, grid_shape, pitch_um)
    occ_ref_central = voxelize_mesh_on_grid(ref_central, grid_origin, grid_shape, pitch_um)
    occ_ref_jrc_central = voxelize_mesh_on_grid(ref_jrc_rigid, grid_origin, grid_shape, pitch_um)
    occ_ref_jrc_whole_rigid = voxelize_mesh_on_grid(ref_jrc_whole_rigid, grid_origin, grid_shape, pitch_um)
    occ_ref_jrc_whole_scaled = voxelize_mesh_on_grid(ref_jrc_whole_scaled, grid_origin, grid_shape, pitch_um)

    print("[validate_geometry] Computing 3D Dice, IoU, HD95, and MSD...")
    whole_vs_flywire_whole = compute_volumetric_agreement(occ_whole_rec, occ_ref_whole, grid_origin, pitch_um)
    central_vs_flywire_central = compute_volumetric_agreement(occ_central_rec, occ_ref_central, grid_origin, pitch_um)
    central_vs_jrc2018f_rigid = compute_volumetric_agreement(occ_central_rec, occ_ref_jrc_central, grid_origin, pitch_um)
    whole_vs_jrc2018f_rigid = compute_volumetric_agreement(occ_whole_rec, occ_ref_jrc_whole_rigid, grid_origin, pitch_um)
    whole_vs_jrc2018f_scaled = compute_volumetric_agreement(occ_whole_rec, occ_ref_jrc_whole_scaled, grid_origin, pitch_um)
    whole_vs_jrc2018f_scaled["isotropic_scale_factor"] = round(iso_scale, 4)

    # -----------------------------------------------------------------------
    # Per-Region Neuron Enclosure Rate (all 139,248 neurons)
    # -----------------------------------------------------------------------
    parquet_path = data_dir / "brain_atlas" / "flywire_v783_neurons_parcellated.parquet"
    df = pd.read_parquet(parquet_path, columns=["x_um", "y_um", "z_um", "region_id", "side"])
    pts_viewer = fafb_to_viewer_coords(df[["x_um", "y_um", "z_um"]].to_numpy(dtype=np.float64))
    ijk_all = np.floor((pts_viewer - grid_origin[None, :]) / pitch_um + 0.5).astype(np.int32)
    nx, ny, nz = grid_shape
    ijk_all[:, 0] = np.clip(ijk_all[:, 0], 0, nx - 1)
    ijk_all[:, 1] = np.clip(ijk_all[:, 1], 0, ny - 1)
    ijk_all[:, 2] = np.clip(ijk_all[:, 2], 0, nz - 1)

    enclosure_by_region: Dict[str, Dict[str, Any]] = {}
    total_neurons = len(df)
    total_inside_strict = 0
    total_inside_1vox = 0

    for rid in sorted(submesh_occ_by_region.keys()):
        rmask = (df["region_id"] == rid).to_numpy()
        n_reg = int(np.sum(rmask))
        ijk_r = ijk_all[rmask]
        occ_r = submesh_occ_by_region[rid]
        occ_r_1v = dilate_3d_one_voxel(occ_r)

        in_strict = int(np.sum(occ_r[ijk_r[:, 0], ijk_r[:, 1], ijk_r[:, 2]]))
        in_1vox = int(np.sum(occ_r_1v[ijk_r[:, 0], ijk_r[:, 1], ijk_r[:, 2]]))
        total_inside_strict += in_strict
        total_inside_1vox += in_1vox

        enclosure_by_region[rid] = {
            "neuron_count": n_reg,
            "inside_strict_count": in_strict,
            "inside_strict_pct": round(100.0 * in_strict / max(n_reg, 1), 2),
            "inside_within_1vox_count": in_1vox,
            "inside_within_1vox_pct": round(100.0 * in_1vox / max(n_reg, 1), 2),
        }

    global_strict_pct = round(100.0 * total_inside_strict / max(total_neurons, 1), 2)
    global_1vox_pct = round(100.0 * total_inside_1vox / max(total_neurons, 1), 2)

    # -----------------------------------------------------------------------
    # Bilateral Left/Right Mirror Volume Symmetry
    # -----------------------------------------------------------------------
    x_mid = float(brain_center_um[0])
    bilateral_symmetry: Dict[str, Dict[str, Any]] = {}
    sym_indices: List[float] = []
    asym_pcts: List[float] = []
    mirror_dices: List[float] = []

    sub_by_reg_side = {(s["meta"]["region_id"], s["meta"]["side"]): s for s in submeshes}
    for rid in sorted(submesh_occ_by_region.keys()):
        if (rid, "left") not in sub_by_reg_side or (rid, "right") not in sub_by_reg_side:
            continue
        sm_l = sub_by_reg_side[(rid, "left")]
        sm_r = sub_by_reg_side[(rid, "right")]
        vl = float(sm_l["meta"]["volume_um3"])
        vr = float(sm_r["meta"]["volume_um3"])
        asym = 100.0 * abs(vl - vr) / max(0.5 * (vl + vr), 1.0)
        sym_idx = 1.0 - abs(vl - vr) / max(vl + vr, 1.0)

        # Mirror right mesh across anatomical midline X = x_mid and compute 3D Dice with left mesh
        r_verts_mir = sm_r["vertices"].astype(np.float64).copy()
        r_verts_mir[:, 0] = 2.0 * x_mid - r_verts_mir[:, 0]
        r_mir_mesh = trimesh.Trimesh(vertices=r_verts_mir, faces=sm_r["faces"], process=False)
        occ_r_mir = voxelize_mesh_on_grid(r_mir_mesh, grid_origin, grid_shape, pitch_um)
        occ_l = submesh_occ_by_id[sm_l["meta"]["id"]]
        inter_lr = int(np.sum(occ_l & occ_r_mir))
        mirror_dice = (2.0 * inter_lr) / max(int(np.sum(occ_l)) + int(np.sum(occ_r_mir)), 1)

        bilateral_symmetry[rid] = {
            "left_volume_um3": round(vl, 1),
            "right_volume_um3": round(vr, 1),
            "volume_asymmetry_pct": round(asym, 2),
            "volume_symmetry_index": round(sym_idx, 4),
            "mirror_overlap_dice": round(float(mirror_dice), 4),
        }
        sym_indices.append(sym_idx)
        asym_pcts.append(asym)
        mirror_dices.append(mirror_dice)

    elapsed = round(time.perf_counter() - t0, 2)
    now_utc = datetime.now(timezone.utc).isoformat()

    validation_report = {
        "schema_version": SCHEMA_VERSION,
        "atlas_id": "flywire_v783",
        "generated_at_utc": now_utc,
        "elapsed_sec": elapsed,
        "voxel_grid": {
            "pitch_um": pitch_um,
            "origin_um": [round(float(x), 3) for x in grid_origin],
            "shape": list(grid_shape),
            "origin_raw_fafb_um": [round(float(x), 3) for x in origin_raw_um],
            "brain_center_viewer_um": [round(float(x), 3) for x in brain_center_um],
        },
        "template_comparisons": {
            "whole_brain_vs_FLYWIRE_whole_brain": whole_vs_flywire_whole,
            "central_brain_vs_FLYWIRE_central": central_vs_flywire_central,
            "central_brain_vs_JRC2018F_rigid": central_vs_jrc2018f_rigid,
            "whole_brain_vs_JRC2018F_rigid": whole_vs_jrc2018f_rigid,
            "whole_brain_vs_JRC2018F_isotropic_scaled": whole_vs_jrc2018f_scaled,
        },
        "neuron_enclosure": {
            "total_neurons": total_neurons,
            "inside_strict_count": total_inside_strict,
            "inside_strict_pct": global_strict_pct,
            "inside_within_1vox_count": total_inside_1vox,
            "inside_within_1vox_pct": global_1vox_pct,
            "by_region": enclosure_by_region,
        },
        "bilateral_symmetry": {
            "bilateral_region_count": len(bilateral_symmetry),
            "mean_volume_symmetry_index": round(float(np.mean(sym_indices)), 4) if sym_indices else 0.0,
            "median_volume_asymmetry_pct": round(float(np.median(asym_pcts)), 2) if asym_pcts else 0.0,
            "mean_mirror_overlap_dice": round(float(np.mean(mirror_dices)), 4) if mirror_dices else 0.0,
            "by_region": bilateral_symmetry,
        },
    }

    full_out = data_dir / "brain_atlas" / "flywire_v783_geometry_validation.json"
    full_out.parent.mkdir(parents=True, exist_ok=True)
    with full_out.open("w", encoding="utf-8") as f:
        json.dump(validation_report, f, ensure_ascii=False, indent=2)

    viewer_out = atlas_dir / "validation.json"
    with viewer_out.open("w", encoding="utf-8") as f:
        json.dump(validation_report, f, ensure_ascii=False, indent=2)

    print(
        f"[validate_geometry] Done in {elapsed}s.\n"
        f"  Whole vs FLYWIRE_whole_brain: Dice={whole_vs_flywire_whole['dice_dsc']}, "
        f"IoU={whole_vs_flywire_whole['iou_jaccard']}, HD95={whole_vs_flywire_whole['hd95_um']} um, "
        f"MSD={whole_vs_flywire_whole['mean_symmetric_surface_dist_um']} um, "
        f"VolRatio={whole_vs_flywire_whole['volume_ratio']}\n"
        f"  Central vs FLYWIRE.ply:       Dice={central_vs_flywire_central['dice_dsc']}, "
        f"IoU={central_vs_flywire_central['iou_jaccard']}, HD95={central_vs_flywire_central['hd95_um']} um\n"
        f"  Whole vs JRC2018F (scaled):   Dice={whole_vs_jrc2018f_scaled['dice_dsc']}, "
        f"IoU={whole_vs_jrc2018f_scaled['iou_jaccard']}, HD95={whole_vs_jrc2018f_scaled['hd95_um']} um\n"
        f"  Neuron enclosure:             strict={global_strict_pct}%, <=1 vox={global_1vox_pct}%\n"
        f"  Bilateral symmetry ({len(bilateral_symmetry)} regs): mean_sym={validation_report['bilateral_symmetry']['mean_volume_symmetry_index']}, "
        f"mean_mirror_dice={validation_report['bilateral_symmetry']['mean_mirror_overlap_dice']}\n"
        f"  Saved: {full_out}\n"
        f"  Saved: {viewer_out}"
    )
    return validation_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FlyWire v783 3D reconstructed geometry.")
    parser.add_argument("--data-dir", type=str, default=None, help="Root data directory.")
    parser.add_argument("--atlas-dir", type=str, default=None, help="Viewer atlas bundle directory.")
    parser.add_argument("--pitch", type=float, default=8.0, help="Isotropic voxel grid pitch in um.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_ROOT
    atlas_dir = Path(args.atlas_dir) if args.atlas_dir else DEFAULT_ATLAS_DIR
    run_geometry_validation(data_dir=data_dir, atlas_dir=atlas_dir, pitch_um=args.pitch)


if __name__ == "__main__":
    main()
