"""
3D Volumetric Brain Mesh, Soma Point Cloud & Connectome Tract Reconstruction
(`BrainAtlas/reconstruct_3d.py`).

Pure-NumPy + Trimesh volumetric reconstruction pipeline (zero SciPy / scikit-image
dependencies) that converts any parcellated brain dataset conforming to
`BrainAtlas/atlas_schema.py` into a lightweight, studio-grade WebGL-ready bundle:

  <output_dir>/
    manifest.json             # Enriched BrainAtlasManifest (Dorsal-Up 3D um coords)
    meshes.bin                # Packed Float32 positions/normals + Uint32 indices
    meshes_index.json         # Sub-mesh index, byte offsets, explode vectors, volumes
    neurons_sample.bin        # Stratified soma point cloud (Float32 xyz + Uint8 ids & degree)
    neurons_sample_meta.json  # Point cloud metadata & lookup tables
    constellation_edges.bin   # Packed neuron-to-neuron directed edges (<HHBB, 6 bytes/edge)
    tracts.json               # Top inter-regional 3D cubic Bezier axonal tracts

Reusable for both biological connectomes (`flywire_v783`) and custom/hybrid
neural architectures.

Usage:
  python -m BrainAtlas.reconstruct_3d
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .atlas_schema import (
    AtlasIndex,
    AtlasIndexEntry,
    BrainAtlasManifest,
    SCHEMA_VERSION,
)

# ---------------------------------------------------------------------------
# Default paths (configurable via FLYWIRE_ATLAS_DATA_DIR)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("FLYWIRE_ATLAS_DATA_DIR", str(REPO_ROOT / "data")))
DEFAULT_PARQUET = DATA_ROOT / "brain_atlas" / "flywire_v783_neurons_parcellated.parquet"
DEFAULT_STATS_JSON = DATA_ROOT / "brain_atlas" / "flywire_v783_connectome_stats.json"
DEFAULT_VIEWER_ATLASES_DIR = (
    Path(__file__).resolve().parent.parent / "BrainAtlasViewer" / "data" / "atlases"
)

# Regions that are anatomically unified midline structures (do not split L/R)
UNIFIED_MIDLINE_REGIONS = frozenset({
    "cx_columnar_compass",
    "cx_ring_tangential",
})

# Neurotransmitter canonical ordering & color palette
NT_ORDER = [
    "acetylcholine",
    "glutamate",
    "gaba",
    "dopamine",
    "serotonin",
    "octopamine",
    "unknown",
]
NT_COLORS = {
    "acetylcholine": "#38BDF8",  # Cyan-blue (primary excitatory in insects)
    "glutamate": "#F97316",      # Orange (inhibitory/modulatory in insects)
    "gaba": "#EF4444",           # Red (primary inhibitory)
    "dopamine": "#FACC15",       # Gold (reward/reinforcement)
    "serotonin": "#C084FC",      # Lavender (neuromodulatory)
    "octopamine": "#34D399",     # Emerald (arousal/fight-or-flight)
    "unknown": "#94A3B8",        # Slate gray
}

SIDE_ORDER = ["left", "right", "center"]


# ---------------------------------------------------------------------------
# Coordinate Transform: FAFB Centered -> Three.js Dorsal-Up (+Y Dorsal, +Z Anterior, +X Right)
# ---------------------------------------------------------------------------
def fafb_to_viewer_coords(xyz: np.ndarray) -> np.ndarray:
    """
    Convert centered FAFB coordinates (um) to standard Three.js Y-up anatomical space:
      pos_3d = (x_um, -y_um, -z_um)
    - +X = Right, -X = Left
    - +Y = Dorsal, -Y = Ventral
    - +Z = Anterior (facing camera in front view), -Z = Posterior
    Note: det(diag(1, -1, -1)) = +1 (proper 180 deg rotation around X; preserves handedness & volume).
    """
    arr = np.asarray(xyz, dtype=np.float64)
    out = arr.copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


def fafb_vec_to_viewer(vec: Sequence[float]) -> List[float]:
    return [round(float(vec[0]), 3), round(float(-vec[1]), 3), round(float(-vec[2]), 3)]


def fafb_bbox_to_viewer(
    bmin: Sequence[float], bmax: Sequence[float]
) -> Tuple[List[float], List[float]]:
    vmin = [round(float(bmin[0]), 3), round(float(-bmax[1]), 3), round(float(-bmax[2]), 3)]
    vmax = [round(float(bmax[0]), 3), round(float(-bmin[1]), 3), round(float(-bmin[2]), 3)]
    return vmin, vmax


# ---------------------------------------------------------------------------
# Pure-NumPy Separable 3D Gaussian Blur
# ---------------------------------------------------------------------------
def _gaussian_kernel_1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    radius = max(1, int(math.ceil(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / max(sigma, 1e-6)) ** 2)
    k /= k.sum()
    return k


def _convolve1d_axis(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    r = len(kernel) // 2
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (r, r)
    padded = np.pad(arr, pad_width, mode="constant", constant_values=0.0)
    out = np.zeros_like(arr, dtype=np.float32)
    n = arr.shape[axis]
    for i, w in enumerate(kernel):
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(i, i + n)
        out += w * padded[tuple(sl)]
    return out


def gaussian_blur_3d(vol: np.ndarray, sigma_vox: float) -> np.ndarray:
    """Fast separable 3D Gaussian blur in pure NumPy."""
    if sigma_vox <= 0.05:
        return vol.astype(np.float32, copy=True)
    k = _gaussian_kernel_1d(sigma_vox)
    tmp = _convolve1d_axis(vol.astype(np.float32, copy=False), k, axis=0)
    tmp = _convolve1d_axis(tmp, k, axis=1)
    tmp = _convolve1d_axis(tmp, k, axis=2)
    return tmp


# ---------------------------------------------------------------------------
# Pure-NumPy Surface Nets Isosurface Extraction (Guaranteed Watertight & Manifold)
# ---------------------------------------------------------------------------
# 12 cube edges defined by pairs of 8 corner offsets in (dx, dy, dz) in {0, 1}
_CUBE_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.int32,
)
_CUBE_EDGES = np.array(
    [
        [0, 1], [2, 3], [4, 5], [6, 7],  # X-aligned
        [0, 2], [1, 3], [4, 6], [5, 7],  # Y-aligned
        [0, 4], [1, 5], [2, 6], [3, 7],  # Z-aligned
    ],
    dtype=np.int32,
)


def surface_nets_isosurface(
    vol: np.ndarray,
    iso: float,
    origin: np.ndarray,
    pitch: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract a watertight, outward-oriented triangle mesh from a 3D scalar density
    field using vectorized Surface Nets (Gibson 1998) in pure NumPy.

    The outer border of `vol` is forced to 0 so the extracted surface is always closed.
    """
    v = vol.astype(np.float32, copy=True)
    # Guarantee closed boundary
    v[0, :, :] = 0.0
    v[-1, :, :] = 0.0
    v[:, 0, :] = 0.0
    v[:, -1, :] = 0.0
    v[:, :, 0] = 0.0
    v[:, :, -1] = 0.0

    nx, ny, nz = v.shape
    inside = v >= iso

    # Evaluate the 8 corners of every cell (0..nx-2, 0..ny-2, 0..nz-2)
    c_inside = (
        inside[:-1, :-1, :-1].astype(np.uint8)
        + inside[1:, :-1, :-1].astype(np.uint8)
        + inside[:-1, 1:, :-1].astype(np.uint8)
        + inside[1:, 1:, :-1].astype(np.uint8)
        + inside[:-1, :-1, 1:].astype(np.uint8)
        + inside[1:, :-1, 1:].astype(np.uint8)
        + inside[:-1, 1:, 1:].astype(np.uint8)
        + inside[1:, 1:, 1:].astype(np.uint8)
    )
    active_mask = (c_inside > 0) & (c_inside < 8)
    ai, aj, ak = np.nonzero(active_mask)
    n_verts = len(ai)
    if n_verts == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    # Map active cube (i, j, k) -> vertex index
    cube_to_vert = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cube_to_vert[ai, aj, ak] = np.arange(n_verts, dtype=np.int32)

    # Compute each active cube's vertex as the average of linearly-interpolated edge crossings
    corner_vals = np.empty((n_verts, 8), dtype=np.float32)
    for c_idx, (dx, dy, dz) in enumerate(_CUBE_CORNERS):
        corner_vals[:, c_idx] = v[ai + dx, aj + dy, ak + dz]
    corner_in = corner_vals >= iso

    pos_sum = np.zeros((n_verts, 3), dtype=np.float32)
    cross_count = np.zeros(n_verts, dtype=np.float32)

    for e0, e1 in _CUBE_EDGES:
        cross = corner_in[:, e0] != corner_in[:, e1]
        if not np.any(cross):
            continue
        v0 = corner_vals[cross, e0]
        v1 = corner_vals[cross, e1]
        denom = v1 - v0
        t = np.where(np.abs(denom) > 1e-12, (iso - v0) / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.5)
        t = np.clip(t, 0.0, 1.0)
        p0 = _CUBE_CORNERS[e0].astype(np.float32)
        p1 = _CUBE_CORNERS[e1].astype(np.float32)
        pt = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
        pos_sum[cross] += pt
        cross_count[cross] += 1.0

    local_offsets = pos_sum / np.maximum(cross_count[:, None], 1.0)
    verts_grid = np.stack([ai, aj, ak], axis=1).astype(np.float32) + local_offsets
    vertices = origin[None, :].astype(np.float32) + verts_grid * np.float32(pitch)

    # Build quads for all sign-changing interior X, Y, Z edges
    quads_list: List[np.ndarray] = []

    # 1. X-edges: (i, j, k) -> (i+1, j, k), j in 1..ny-2, k in 1..nz-2
    in0 = inside[:-1, 1:-1, 1:-1]
    in1 = inside[1:, 1:-1, 1:-1]
    sign_x = in0 != in1
    if np.any(sign_x):
        ei, ej, ek = np.nonzero(sign_x)
        ej = ej + 1
        ek = ek + 1
        q0 = cube_to_vert[ei, ej - 1, ek - 1]
        q1 = cube_to_vert[ei, ej, ek - 1]
        q2 = cube_to_vert[ei, ej, ek]
        q3 = cube_to_vert[ei, ej - 1, ek]
        pos_out = in0[ei, ej - 1, ek - 1]  # True => outward +X
        quads_x = np.where(
            pos_out[:, None],
            np.stack([q0, q1, q2, q3], axis=1),
            np.stack([q0, q3, q2, q1], axis=1),
        )
        quads_list.append(quads_x)

    # 2. Y-edges: (i, j, k) -> (i, j+1, k), i in 1..nx-2, k in 1..nz-2
    in0 = inside[1:-1, :-1, 1:-1]
    in1 = inside[1:-1, 1:, 1:-1]
    sign_y = in0 != in1
    if np.any(sign_y):
        ei, ej, ek = np.nonzero(sign_y)
        ei = ei + 1
        ek = ek + 1
        q0 = cube_to_vert[ei - 1, ej, ek - 1]
        q1 = cube_to_vert[ei - 1, ej, ek]
        q2 = cube_to_vert[ei, ej, ek]
        q3 = cube_to_vert[ei, ej, ek - 1]
        pos_out = in0[ei - 1, ej, ek - 1]  # True => outward +Y
        quads_y = np.where(
            pos_out[:, None],
            np.stack([q0, q1, q2, q3], axis=1),
            np.stack([q0, q3, q2, q1], axis=1),
        )
        quads_list.append(quads_y)

    # 3. Z-edges: (i, j, k) -> (i, j, k+1), i in 1..nx-2, j in 1..ny-2
    in0 = inside[1:-1, 1:-1, :-1]
    in1 = inside[1:-1, 1:-1, 1:]
    sign_z = in0 != in1
    if np.any(sign_z):
        ei, ej, ek = np.nonzero(sign_z)
        ei = ei + 1
        ej = ej + 1
        q0 = cube_to_vert[ei - 1, ej - 1, ek]
        q1 = cube_to_vert[ei, ej - 1, ek]
        q2 = cube_to_vert[ei, ej, ek]
        q3 = cube_to_vert[ei - 1, ej, ek]
        pos_out = in0[ei - 1, ej - 1, ek]  # True => outward +Z
        quads_z = np.where(
            pos_out[:, None],
            np.stack([q0, q1, q2, q3], axis=1),
            np.stack([q0, q3, q2, q1], axis=1),
        )
        quads_list.append(quads_z)

    if not quads_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    quads = np.concatenate(quads_list, axis=0)
    # Split each quad along its shorter diagonal for higher-quality triangles
    d02 = np.sum((vertices[quads[:, 0]] - vertices[quads[:, 2]]) ** 2, axis=1)
    d13 = np.sum((vertices[quads[:, 1]] - vertices[quads[:, 3]]) ** 2, axis=1)
    use_02 = d02 <= d13

    t1 = np.where(
        use_02[:, None],
        quads[:, [0, 1, 2]],
        quads[:, [0, 1, 3]],
    )
    t2 = np.where(
        use_02[:, None],
        quads[:, [0, 2, 3]],
        quads[:, [1, 2, 3]],
    )
    faces = np.concatenate([t1, t2], axis=0).astype(np.uint32)
    return vertices.astype(np.float32), faces


# ---------------------------------------------------------------------------
# Pure-NumPy Taubin Smoothing (Volume-Preserving) & Normals / Metrics
# ---------------------------------------------------------------------------
def taubin_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 10,
    lam: float = 0.50,
    mu: float = -0.53,
) -> np.ndarray:
    """
    Volume-preserving Taubin (lambda/mu) Laplacian mesh smoothing in pure NumPy.
    Removes voxel staircasing while keeping anatomical lobes plump and organic.
    """
    if len(vertices) == 0 or len(faces) == 0 or iterations <= 0:
        return vertices.astype(np.float32, copy=True)

    # Extract unique undirected edges
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    all_edges = np.concatenate([e01, e12, e20], axis=0)
    lo = np.minimum(all_edges[:, 0], all_edges[:, 1])
    hi = np.maximum(all_edges[:, 0], all_edges[:, 1])
    # Deduplicate via 64-bit packed key
    keys = (lo.astype(np.uint64) << np.uint64(32)) | hi.astype(np.uint64)
    _, uniq_idx = np.unique(keys, return_index=True)
    u = lo[uniq_idx]
    v = hi[uniq_idx]

    n = len(vertices)
    deg = np.zeros(n, dtype=np.float32)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)[:, None]

    pos = vertices.astype(np.float32, copy=True)
    for _ in range(iterations):
        for factor in (lam, mu):
            nbr_sum = np.zeros_like(pos)
            np.add.at(nbr_sum, u, pos[v])
            np.add.at(nbr_sum, v, pos[u])
            lap = nbr_sum * inv_deg - pos
            pos = pos + np.float32(factor) * lap

    return pos.astype(np.float32)


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted outward vertex normals."""
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros_like(vertices, dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # magnitude = 2 * area
    vn = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(norms > 1e-12, vn / np.maximum(norms, 1e-12), np.array([0.0, 1.0, 0.0]))
    return vn.astype(np.float32)


def compute_mesh_metrics(vertices: np.ndarray, faces: np.ndarray) -> Tuple[float, float]:
    """Return (signed_volume_um3, surface_area_um2) for a closed triangle mesh."""
    if len(vertices) == 0 or len(faces) == 0:
        return 0.0, 0.0
    v0 = vertices[faces[:, 0]].astype(np.float64)
    v1 = vertices[faces[:, 1]].astype(np.float64)
    v2 = vertices[faces[:, 2]].astype(np.float64)
    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * float(np.sum(np.linalg.norm(cross, axis=1)))
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    return vol, area


def keep_significant_components(
    vertices: np.ndarray,
    faces: np.ndarray,
    min_face_fraction: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove tiny detached outlier dust specks while preserving genuine multi-lobe
    components (>= min_face_fraction of total faces).
    """
    if len(faces) == 0:
        return vertices, faces

    n_verts = len(vertices)
    # Union-Find over vertices connected by triangles
    parent = np.arange(n_verts, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]
    for a, b in zip(f0, f1):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    for a, b in zip(f1, f2):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra

    # Path compression
    roots = np.array([find(i) for i in range(n_verts)], dtype=np.int32)
    face_roots = roots[f0]
    uniq_roots, counts = np.unique(face_roots, return_counts=True)
    if len(uniq_roots) <= 1:
        return vertices, faces

    max_count = int(counts.max())
    min_keep = max(12, int(round(len(faces) * min_face_fraction)))
    keep_roots = set(uniq_roots[(counts >= min_keep) | (counts == max_count)].tolist())
    face_mask = np.isin(face_roots, list(keep_roots))
    kept_faces = faces[face_mask]

    # Compact unused vertices
    used_verts, inv = np.unique(kept_faces.ravel(), return_inverse=True)
    new_verts = vertices[used_verts]
    new_faces = inv.reshape(-1, 3).astype(np.uint32)
    return new_verts, new_faces


# ---------------------------------------------------------------------------
# Volumetric Point-Cloud-to-Mesh Reconstructor (Reusable for any Brain!)
# ---------------------------------------------------------------------------
def reconstruct_point_cloud_mesh(
    pts: np.ndarray,
    target_axis_voxels: Optional[int] = None,
    pitch_bounds_um: Tuple[float, float] = (6.5, 16.0),
    smooth_iterations: int = 10,
) -> Dict[str, Any]:
    """
    Reconstruct a smooth, watertight, organic 3D volumetric shell from a 3D neuron
    point cloud (in um) using trilinear voxel splatting -> 3D Gaussian density ->
    Surface Nets -> Taubin smoothing.
    """
    pts = np.asarray(pts, dtype=np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        raise ValueError("Cannot reconstruct mesh from empty point cloud.")

    # Filter extreme spatial outliers (e.g. contralateral projections) on dense clouds
    work_pts = pts
    if n_pts >= 250:
        q_lo = np.quantile(pts, 0.005, axis=0)
        q_hi = np.quantile(pts, 0.995, axis=0)
        inlier_mask = np.all((pts >= q_lo) & (pts <= q_hi), axis=1)
        if np.sum(inlier_mask) >= max(50, int(0.90 * n_pts)):
            work_pts = pts[inlier_mask]

    pmin = work_pts.min(axis=0)
    pmax = work_pts.max(axis=0)
    extent = np.maximum(pmax - pmin, 15.0)
    max_dim = float(extent.max())

    # Adaptive pitch and Gaussian sigma based on point count & physical extent
    # Tuned so total triangles across a 29-region whole brain lands in ~60k-85k tris
    if n_pts >= 2500:
        tgt_vox = target_axis_voxels or 18
        pitch = float(np.clip(max_dim / tgt_vox, max(10.5, pitch_bounds_um[0]), pitch_bounds_um[1]))
        sigma_um = 1.25 * pitch
        iso_quantile = 0.12
    elif n_pts >= 400:
        tgt_vox = target_axis_voxels or 15
        pitch = float(np.clip(max_dim / tgt_vox, max(8.8, pitch_bounds_um[0]), 14.5))
        sigma_um = 1.35 * pitch
        iso_quantile = 0.10
    else:
        # Small/sparse regions (e.g. out_endocrine 40/side, mb_output_neurons 48/side)
        tgt_vox = target_axis_voxels or 13
        pitch = float(np.clip(max_dim / tgt_vox, 7.0, 12.0))
        sigma_um = max(13.0, 1.60 * pitch)
        iso_quantile = 0.08

    # Ensure grid stays compact (max ~32 voxels on any axis)
    if max_dim / pitch > 30:
        pitch = max_dim / 30.0
        sigma_um = max(sigma_um, 1.25 * pitch)

    sigma_vox = sigma_um / pitch
    pad_um = 3.2 * sigma_um + 2.0 * pitch
    origin = pmin - pad_um
    grid_shape = np.ceil((pmax + pad_um - origin) / pitch).astype(int) + 2
    grid_shape = np.maximum(grid_shape, 9)

    # Trilinear splatting of neuron points onto the 3D grid
    coords = (work_pts - origin[None, :]) / pitch
    idx0 = np.floor(coords).astype(np.int32)
    idx0 = np.clip(idx0, 1, grid_shape - 3)
    frac = np.clip(coords - idx0, 0.0, 1.0)

    vol = np.zeros(tuple(grid_shape), dtype=np.float32)
    fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]
    ix, iy, iz = idx0[:, 0], idx0[:, 1], idx0[:, 2]
    for dx in (0, 1):
        wx = fx if dx else (1.0 - fx)
        for dy in (0, 1):
            wy = fy if dy else (1.0 - fy)
            for dz in (0, 1):
                wz = fz if dz else (1.0 - fz)
                np.add.at(vol, (ix + dx, iy + dy, iz + dz), (wx * wy * wz).astype(np.float32))

    # Separable 3D Gaussian smoothing to form organic anatomical density field
    density = gaussian_blur_3d(vol, sigma_vox)
    d_max = float(density.max())
    if d_max <= 0.0:
        raise RuntimeError("Density field is identically zero.")

    # Scale-invariant isosurface threshold based on density at the neuron positions
    sample_idx = np.clip(np.round(coords).astype(np.int32), 0, grid_shape - 1)
    d_pts = density[sample_idx[:, 0], sample_idx[:, 1], sample_idx[:, 2]]
    iso = float(np.quantile(d_pts, iso_quantile))
    iso = float(np.clip(iso, 0.05 * d_max, 0.35 * d_max))

    vertices, faces = surface_nets_isosurface(density, iso, origin, pitch)

    # Fallback: if threshold was too high and produced empty/tiny mesh, lower iso
    if len(faces) < 12:
        iso = 0.05 * d_max
        vertices, faces = surface_nets_isosurface(density, iso, origin, pitch)

    # Remove detached tiny dust specks
    vertices, faces = keep_significant_components(vertices, faces, min_face_fraction=0.025)

    # Volume-preserving Taubin smoothing
    vertices = taubin_smooth(vertices, faces, iterations=smooth_iterations, lam=0.50, mu=-0.53)

    # Verify outward orientation via signed volume
    vol_um3, area_um2 = compute_mesh_metrics(vertices, faces)
    if vol_um3 < 0.0:
        faces = faces[:, [0, 2, 1]]
        vol_um3 = -vol_um3

    normals = compute_vertex_normals(vertices, faces)

    return {
        "vertices": vertices.astype(np.float32),
        "normals": normals.astype(np.float32),
        "faces": faces.astype(np.uint32),
        "volume_um3": float(vol_um3),
        "surface_area_um2": float(area_um2),
        "centroid_um": vertices.mean(axis=0).astype(np.float64).tolist(),
        "bbox_min_um": vertices.min(axis=0).astype(np.float64).tolist(),
        "bbox_max_um": vertices.max(axis=0).astype(np.float64).tolist(),
        "pitch_um": round(pitch, 2),
        "sigma_um": round(sigma_um, 2),
    }


# ---------------------------------------------------------------------------
# Explode Vector Calculation
# ---------------------------------------------------------------------------
def compute_explode_direction(
    centroid: Sequence[float],
    brain_center: Sequence[float],
    region_id: str,
    side: str,
) -> List[float]:
    """
    Compute a clean anatomical unit explode vector pointing radially outward from
    the brain center, with intentional vertical/anterior separation for deep midline
    structures so no two parts collide when the Explode slider is dragged.
    """
    v = np.array(centroid, dtype=np.float64) - np.array(brain_center, dtype=np.float64)

    # Enforce clean lateral separation for left/right sub-meshes
    if side == "left" and v[0] > -20.0:
        v[0] = min(v[0] - 35.0, -35.0)
    elif side == "right" and v[0] < 20.0:
        v[0] = max(v[0] + 35.0, 35.0)

    # Anatomical separation nudges for deep midline structures
    if region_id == "cx_columnar_compass":
        v = np.array([0.0, 0.85, -0.52], dtype=np.float64)
    elif region_id == "cx_ring_tangential":
        v = np.array([0.0, 0.55, 0.83], dtype=np.float64)
    elif region_id == "cb_gnathal_sez" and side == "center":
        v = np.array([0.0, -0.92, 0.39], dtype=np.float64)
    elif region_id == "ol_visual_sensory" and side == "center":
        # Dorsal ocelli -> explode straight up
        v = np.array([0.0, 0.98, 0.20], dtype=np.float64)
    elif region_id.startswith("mb_"):
        v[1] += 35.0  # Mushroom body pops slightly dorsal
    elif region_id.startswith("olf_antennal") or region_id == "olf_sensory_receptors":
        v[2] += 45.0  # Antennal lobes pop anterior
    elif region_id in ("out_descending", "sens_ascending_body", "out_motor"):
        v[1] -= 40.0  # Descending/ascending tracts pop ventral
        v[2] -= 20.0

    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        v = v / norm
    return [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]


# ---------------------------------------------------------------------------
# 3D Curved Connectome Tracts (Cubic Bezier)
# ---------------------------------------------------------------------------
def _make_bezier_arch(
    p0: np.ndarray,
    p3: np.ndarray,
    brain_center: np.ndarray,
    arch_scale: float = 0.22,
) -> List[List[float]]:
    """Create a smooth 3D cubic Bezier curve arching naturally through the brain."""
    chord = p3 - p0
    dist = float(np.linalg.norm(chord))
    mid = 0.5 * (p0 + p3)

    # Arch slightly away from brain center (or dorsal if near center)
    radial = mid - brain_center
    r_norm = float(np.linalg.norm(radial))
    if r_norm > 5.0:
        up_dir = radial / r_norm
    else:
        up_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # Project out component along chord so arch is perpendicular to chord
    if dist > 1e-3:
        chord_u = chord / dist
        perp = up_dir - np.dot(up_dir, chord_u) * chord_u
        p_norm = float(np.linalg.norm(perp))
        if p_norm > 1e-3:
            perp = perp / p_norm
        else:
            perp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        perp = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    arch_h = max(12.0, min(65.0, dist * arch_scale))
    p1 = p0 + 0.33 * chord + arch_h * perp
    p2 = p0 + 0.67 * chord + arch_h * perp
    return [
        [round(float(p0[0]), 2), round(float(p0[1]), 2), round(float(p0[2]), 2)],
        [round(float(p1[0]), 2), round(float(p1[1]), 2), round(float(p1[2]), 2)],
        [round(float(p2[0]), 2), round(float(p2[1]), 2), round(float(p2[2]), 2)],
        [round(float(p3[0]), 2), round(float(p3[1]), 2), round(float(p3[2]), 2)],
    ]


def build_tracts_export(
    manifest: BrainAtlasManifest,
    submesh_centroids: Dict[Tuple[str, str], np.ndarray],
    region_centroids: Dict[str, np.ndarray],
    brain_center: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Build rich 3D curved connectome tracts with cubic Bezier control points.
    For bilateral region pairs (both having L & R sub-meshes), generates symmetric
    ipsilateral L->L and R->R arches so tracts sit inside the actual lobes instead
    of collapsing to the midline.
    """
    tracts_out: List[Dict[str, Any]] = []
    for idx, t in enumerate(manifest.top_tracts):
        src = t.source_region_id
        tgt = t.target_region_id

        exc = int(t.excitatory_synapses)
        inh = int(t.inhibitory_synapses)
        total_ei = exc + inh
        if total_ei == 0:
            polarity = "mixed"
        elif exc >= 0.60 * total_ei:
            polarity = "excitatory"
        elif inh >= 0.60 * total_ei:
            polarity = "inhibitory"
        else:
            polarity = "mixed"

        curves: List[List[List[float]]] = []
        has_src_lr = (src, "left") in submesh_centroids and (src, "right") in submesh_centroids
        has_tgt_lr = (tgt, "left") in submesh_centroids and (tgt, "right") in submesh_centroids

        if has_src_lr and has_tgt_lr:
            # Bilateral ipsilateral pathways (Left->Left and Right->Right)
            curves.append(
                _make_bezier_arch(submesh_centroids[(src, "left")], submesh_centroids[(tgt, "left")], brain_center)
            )
            curves.append(
                _make_bezier_arch(submesh_centroids[(src, "right")], submesh_centroids[(tgt, "right")], brain_center)
            )
        elif has_src_lr and (tgt, "center") in submesh_centroids:
            curves.append(
                _make_bezier_arch(submesh_centroids[(src, "left")], submesh_centroids[(tgt, "center")], brain_center)
            )
            curves.append(
                _make_bezier_arch(submesh_centroids[(src, "right")], submesh_centroids[(tgt, "center")], brain_center)
            )
        elif (src, "center") in submesh_centroids and has_tgt_lr:
            curves.append(
                _make_bezier_arch(submesh_centroids[(src, "center")], submesh_centroids[(tgt, "left")], brain_center)
            )
            curves.append(
                _make_bezier_arch(submesh_centroids[(src, "center")], submesh_centroids[(tgt, "right")], brain_center)
            )
        else:
            p0 = region_centroids[src]
            p3 = region_centroids[tgt]
            curves.append(_make_bezier_arch(p0, p3, brain_center))

        # Primary control_points = first curve (or right-hemisphere curve)
        primary = curves[0]
        p0_arr = np.array(primary[0], dtype=np.float64)
        p3_arr = np.array(primary[3], dtype=np.float64)
        length_um = float(np.linalg.norm(p3_arr - p0_arr))

        tracts_out.append(
            {
                "id": f"tract_{idx:03d}",
                "source_region_id": src,
                "target_region_id": tgt,
                "synapse_count": int(t.synapse_count),
                "edge_count": int(t.edge_count),
                "excitatory_synapses": exc,
                "inhibitory_synapses": inh,
                "net_signed_weight": int(t.net_signed_weight),
                "polarity": polarity,
                "length_um": round(length_um, 2),
                "color_hex": t.color_hex,
                "control_points": primary,
                "curves": curves,
            }
        )
    return tracts_out


# ---------------------------------------------------------------------------
# Stratified Soma Point Cloud Sampler & Constellation Edges Builder
# ---------------------------------------------------------------------------
def _detect_id_column(df: pd.DataFrame) -> Optional[str]:
    for col in ("root_id", "neuron_id", "body_id", "bodyId", "id"):
        if col in df.columns:
            return col
    return None


def _detect_connectivity_columns(
    connectivity_df: pd.DataFrame,
) -> Tuple[str, str, Optional[str], Optional[str]]:
    cols = set(connectivity_df.columns)
    src_col = next(
        (c for c in ("src_id", "Presynaptic_ID", "pre_id", "bodyId_pre", "src") if c in cols),
        None,
    )
    dst_col = next(
        (c for c in ("dst_id", "Postsynaptic_ID", "post_id", "bodyId_post", "dst") if c in cols),
        None,
    )
    if src_col is None or dst_col is None:
        raise ValueError(
            f"Connectivity dataframe must contain source/target ID columns; got {list(connectivity_df.columns)}"
        )
    weight_col = next(
        (c for c in ("weight", "Connectivity", "synapse_count", "syn_count", "count") if c in cols),
        None,
    )
    polarity_col = next(
        (c for c in ("polarity", "Excitatory", "sign") if c in cols),
        None,
    )
    return src_col, dst_col, weight_col, polarity_col


def compute_degree_norm(
    sampled_ids: Optional[np.ndarray],
    sampled_xyz: np.ndarray,
    connectivity_df: Optional[pd.DataFrame] = None,
    neuron_degrees: Optional[Dict[int, float]] = None,
) -> np.ndarray:
    """
    Compute log-normalized uint8 degree in [0, 255] for each sampled neuron:
      degree_norm = round(255 * log1p(deg) / max_log_deg)
    Uses total directed connection degree (in_degree + out_degree) from
    `connectivity_df` or `neuron_degrees` if provided, or falls back to a
    3D spatial density proxy on a 20 um voxel grid.
    """
    n = len(sampled_xyz)
    if n == 0:
        return np.zeros(0, dtype=np.uint8)

    deg = None
    if neuron_degrees is not None and sampled_ids is not None:
        deg = np.array([float(neuron_degrees.get(int(nid), 0.0)) for nid in sampled_ids], dtype=np.float64)
    elif connectivity_df is not None and len(connectivity_df) > 0 and sampled_ids is not None:
        src_col, dst_col, _, _ = _detect_connectivity_columns(connectivity_df)
        src_arr = connectivity_df[src_col].to_numpy(dtype=np.int64, copy=False)
        dst_arr = connectivity_df[dst_col].to_numpy(dtype=np.int64, copy=False)

        ids_i64 = np.asarray(sampled_ids, dtype=np.int64)
        order = np.argsort(ids_i64)
        sorted_ids = ids_i64[order]

        deg_sorted = np.zeros(n, dtype=np.float64)
        for arr in (src_arr, dst_arr):
            pos = np.searchsorted(sorted_ids, arr)
            in_bounds = pos < n
            pos_safe = np.where(in_bounds, pos, 0)
            matched = in_bounds & (sorted_ids[pos_safe] == arr)
            if np.any(matched):
                counts = np.bincount(pos_safe[matched], minlength=n)
                deg_sorted += counts.astype(np.float64)

        deg = np.zeros(n, dtype=np.float64)
        deg[order] = deg_sorted

    if deg is None or float(deg.max()) <= 0.0:
        # Spatial density proxy fallback (20 um isotropic voxel grid)
        pts = np.asarray(sampled_xyz, dtype=np.float64)
        pmin = pts.min(axis=0)
        vox = np.floor((pts - pmin) / 20.0).astype(np.int64)
        dims = vox.max(axis=0) + 1
        keys = (vox[:, 0] * dims[1] + vox[:, 1]) * dims[2] + vox[:, 2]
        _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
        deg = counts[inv].astype(np.float64)

    log_deg = np.log1p(np.maximum(deg, 0.0))
    max_log = float(log_deg.max())
    if max_log <= 1e-9:
        return np.zeros(n, dtype=np.uint8)
    norm = np.rint(255.0 * (log_deg / max_log))
    return np.clip(norm, 0.0, 255.0).astype(np.uint8)


def build_stratified_soma_sample_with_ids(
    df: pd.DataFrame,
    region_ids: List[str],
    target_total: int = 18000,
    min_per_region: int = 120,
    seed: int = 42,
    apply_fafb_dorsal_up_transform: bool = True,
    connectivity_df: Optional[pd.DataFrame] = None,
    neuron_degrees: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """
    Produce a stratified sample of neurons across all regions while preserving
    neuron IDs and computing log-normalized synaptic/connection `degree_norm`.
    Returns a dict with:
      positions_f32 [N, 3], region_idx_u8 [N], nt_idx_u8 [N], side_idx_u8 [N],
      degree_norm_u8 [N], sampled_ids [N] (int64 or None).
    """
    rng = np.random.default_rng(seed)
    region_to_idx = {rid: i for i, rid in enumerate(region_ids)}
    nt_to_idx = {nt: i for i, nt in enumerate(NT_ORDER)}
    side_to_idx = {s: i for i, s in enumerate(SIDE_ORDER)}

    counts = df["region_id"].value_counts().to_dict()

    # First pass: guarantee min_per_region (or all neurons if region is smaller)
    quotas: Dict[str, int] = {}
    for rid in region_ids:
        c = int(counts.get(rid, 0))
        quotas[rid] = min(c, min_per_region)

    remaining = max(0, target_total - sum(quotas.values()))
    if remaining > 0:
        surplus_total = sum(max(0, int(counts.get(rid, 0)) - quotas[rid]) for rid in region_ids)
        if surplus_total > 0:
            for rid in region_ids:
                surplus = max(0, int(counts.get(rid, 0)) - quotas[rid])
                add = int(round(remaining * (surplus / surplus_total)))
                quotas[rid] = min(int(counts.get(rid, 0)), quotas[rid] + add)

    sampled_frames: List[pd.DataFrame] = []
    for rid in region_ids:
        sub = df[df["region_id"] == rid]
        q = quotas[rid]
        if len(sub) <= q:
            sampled_frames.append(sub)
        else:
            idx = rng.choice(len(sub), size=q, replace=False)
            sampled_frames.append(sub.iloc[idx])

    sample_df = pd.concat(sampled_frames, ignore_index=True)
    # Shuffle for clean rendering order
    perm = rng.permutation(len(sample_df))
    sample_df = sample_df.iloc[perm].reset_index(drop=True)

    xyz_raw = sample_df[["x_um", "y_um", "z_um"]].to_numpy(dtype=np.float64)
    if apply_fafb_dorsal_up_transform:
        xyz_viewer = fafb_to_viewer_coords(xyz_raw).astype(np.float32)
    else:
        xyz_viewer = xyz_raw.astype(np.float32)

    reg_idx = sample_df["region_id"].map(region_to_idx).fillna(0).to_numpy(dtype=np.uint8)
    nt_idx = sample_df["top_nt"].map(nt_to_idx).fillna(nt_to_idx["unknown"]).to_numpy(dtype=np.uint8)
    side_idx = sample_df["side"].map(side_to_idx).fillna(2).to_numpy(dtype=np.uint8)

    id_col = _detect_id_column(sample_df)
    sampled_ids: Optional[np.ndarray] = None
    if id_col is not None:
        try:
            sampled_ids = sample_df[id_col].to_numpy(dtype=np.int64)
        except (ValueError, TypeError):
            sampled_ids = None

    degree_norm = compute_degree_norm(
        sampled_ids=sampled_ids,
        sampled_xyz=xyz_viewer,
        connectivity_df=connectivity_df,
        neuron_degrees=neuron_degrees,
    )

    return {
        "positions": xyz_viewer,
        "region_idx": reg_idx,
        "nt_idx": nt_idx,
        "side_idx": side_idx,
        "degree_norm": degree_norm,
        "sampled_ids": sampled_ids,
        "sample_df": sample_df,
    }


def build_stratified_soma_sample(
    df: pd.DataFrame,
    region_ids: List[str],
    target_total: int = 18000,
    min_per_region: int = 120,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Backward-compatible stratified soma sampler.
    Returns (positions_f32 [N,3], region_idx_u8 [N], nt_idx_u8 [N], side_idx_u8 [N]).
    """
    res = build_stratified_soma_sample_with_ids(
        df=df,
        region_ids=region_ids,
        target_total=target_total,
        min_per_region=min_per_region,
        seed=seed,
        apply_fafb_dorsal_up_transform=True,
    )
    return res["positions"], res["region_idx"], res["nt_idx"], res["side_idx"]


def build_constellation_edges(
    sampled_ids: Optional[np.ndarray],
    sampled_region_idx: np.ndarray,
    sampled_nt_idx: np.ndarray,
    connectivity_df: Optional[pd.DataFrame] = None,
    target_edges: int = 32000,
    region_to_macro_idx: Optional[np.ndarray] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Extract real neuron-to-neuron directed edges where BOTH endpoints belong to
    `sampled_ids` (N <= 65535), select up to `target_edges` strongest & most
    informative edges (balanced across inter-regional & intra-regional pathways
    and all macro-lobes), deduplicate `(src_idx, dst_idx)` pairs, and pack in
    strict little-endian `<HHBB` (6 bytes per edge, zero padding):
      - src_idx:     uint16 (< N)
      - dst_idx:     uint16 (< N)
      - weight_norm: uint8  (1..255, log-scaled synapse weight)
      - polarity:    uint8  (0=inhibitory, 1=excitatory, 2=modulatory)
    """
    edge_dtype = np.dtype(
        [
            ("src_idx", "<u2"),
            ("dst_idx", "<u2"),
            ("weight_norm", "u1"),
            ("polarity", "u1"),
        ]
    )
    assert edge_dtype.itemsize == 6

    if (
        sampled_ids is None
        or len(sampled_ids) == 0
        or connectivity_df is None
        or len(connectivity_df) == 0
    ):
        empty = np.zeros(0, dtype=edge_dtype)
        if output_path is not None:
            Path(output_path).write_bytes(empty.tobytes())
        return {
            "edge_count": 0,
            "inter_regional_count": 0,
            "intra_regional_count": 0,
            "polarity_counts": {"inhibitory": 0, "excitatory": 0, "modulatory": 0},
            "packed": empty,
        }

    n_sampled = len(sampled_ids)
    if n_sampled > 65535:
        raise ValueError(f"sampled_ids length ({n_sampled}) exceeds uint16 max (65535).")

    src_col, dst_col, weight_col, polarity_col = _detect_connectivity_columns(connectivity_df)
    src_raw = connectivity_df[src_col].to_numpy(dtype=np.int64, copy=False)
    dst_raw = connectivity_df[dst_col].to_numpy(dtype=np.int64, copy=False)

    ids_i64 = np.asarray(sampled_ids, dtype=np.int64)
    order = np.argsort(ids_i64)
    sorted_ids = ids_i64[order]

    # Fast vectorized membership check + local index mapping
    pos_s = np.searchsorted(sorted_ids, src_raw)
    in_s = pos_s < n_sampled
    pos_s_safe = np.where(in_s, pos_s, 0)
    mask_s = in_s & (sorted_ids[pos_s_safe] == src_raw)

    if not np.any(mask_s):
        empty = np.zeros(0, dtype=edge_dtype)
        if output_path is not None:
            Path(output_path).write_bytes(empty.tobytes())
        return {
            "edge_count": 0,
            "inter_regional_count": 0,
            "intra_regional_count": 0,
            "polarity_counts": {"inhibitory": 0, "excitatory": 0, "modulatory": 0},
            "packed": empty,
        }

    cand_idx = np.nonzero(mask_s)[0]
    dst_sub = dst_raw[cand_idx]
    pos_d = np.searchsorted(sorted_ids, dst_sub)
    in_d = pos_d < n_sampled
    pos_d_safe = np.where(in_d, pos_d, 0)
    mask_d = in_d & (sorted_ids[pos_d_safe] == dst_sub)

    keep_rows = cand_idx[mask_d]
    src_local = order[pos_s_safe[keep_rows]].astype(np.uint32)
    dst_local = order[pos_d_safe[mask_d]].astype(np.uint32)

    # Exclude self-loops
    non_self = src_local != dst_local
    keep_rows = keep_rows[non_self]
    src_local = src_local[non_self]
    dst_local = dst_local[non_self]

    if len(keep_rows) == 0:
        empty = np.zeros(0, dtype=edge_dtype)
        if output_path is not None:
            Path(output_path).write_bytes(empty.tobytes())
        return {
            "edge_count": 0,
            "inter_regional_count": 0,
            "intra_regional_count": 0,
            "polarity_counts": {"inhibitory": 0, "excitatory": 0, "modulatory": 0},
            "packed": empty,
        }

    if weight_col is not None:
        weights = np.abs(connectivity_df[weight_col].to_numpy(dtype=np.float64, copy=False)[keep_rows])
        weights = np.maximum(weights, 1.0)
    else:
        weights = np.ones(len(keep_rows), dtype=np.float64)

    # Determine polarity: 0=inhibitory, 1=excitatory, 2=modulatory
    # Modulatory NTs in NT_ORDER: dopamine(3), serotonin(4), octopamine(5)
    pre_nt = sampled_nt_idx[src_local]
    is_mod = (pre_nt == 3) | (pre_nt == 4) | (pre_nt == 5)
    if polarity_col is not None:
        pol_raw = connectivity_df[polarity_col].to_numpy(copy=False)[keep_rows]
        if np.issubdtype(pol_raw.dtype, np.number):
            # Handles {-1, +1} (Excitatory/sign) OR {0, 1, 2} (explicit polarity)
            if int(np.min(pol_raw)) < 0:
                pol = np.where(pol_raw > 0, 1, 0).astype(np.uint8)
                pol = np.where(is_mod, 2, pol).astype(np.uint8)
            else:
                pol = np.clip(pol_raw, 0, 2).astype(np.uint8)
        else:
            pol = np.where(is_mod, 2, np.where(pre_nt == 0, 1, 0)).astype(np.uint8)
    else:
        # Infer from presynaptic NT: ACh(0)/unknown(6) -> excitatory(1); Glu(1)/GABA(2) -> inhibitory(0); DA/5HT/OA -> modulatory(2)
        pol = np.where(is_mod, 2, np.where((pre_nt == 1) | (pre_nt == 2), 0, 1)).astype(np.uint8)

    # Deduplicate (src_idx, dst_idx) pairs (keeping strongest weight if duplicates exist)
    pair_keys = (src_local.astype(np.uint64) << np.uint64(16)) | dst_local.astype(np.uint64)
    # Sort descending by weight so np.unique keeps the strongest entry per pair
    w_order = np.argsort(-weights, kind="mergesort")
    pair_keys_sorted = pair_keys[w_order]
    _, uniq_first = np.unique(pair_keys_sorted, return_index=True)
    uniq_idx = w_order[uniq_first]

    src_u = src_local[uniq_idx]
    dst_u = dst_local[uniq_idx]
    w_u = weights[uniq_idx]
    pol_u = pol[uniq_idx]

    n_total = len(src_u)
    if n_total > target_edges:
        src_reg = sampled_region_idx[src_u]
        dst_reg = sampled_region_idx[dst_u]
        if region_to_macro_idx is not None:
            src_grp = region_to_macro_idx[src_reg]
            dst_grp = region_to_macro_idx[dst_reg]
        else:
            src_grp = src_reg
            dst_grp = dst_reg

        is_inter = src_reg != dst_reg
        inter_budget = int(round(target_edges * 0.55))
        intra_budget = target_edges - inter_budget

        selected_mask = np.zeros(n_total, dtype=bool)

        # 1. Stratified intra-regional edges across all macro-lobes/groups
        intra_idx = np.nonzero(~is_inter)[0]
        if len(intra_idx) > 0:
            grp_vals = src_grp[intra_idx]
            uniq_grps, grp_counts = np.unique(grp_vals, return_counts=True)
            # Allocate proportional to sqrt(count) so small & large lobes are all well wired
            sqrt_c = np.sqrt(grp_counts.astype(np.float64))
            grp_quotas = np.maximum(
                np.minimum(grp_counts, 120),
                np.rint(intra_budget * (sqrt_c / np.maximum(sqrt_c.sum(), 1.0))).astype(np.int64),
            )
            for g, q in zip(uniq_grps, grp_quotas):
                g_edges = intra_idx[grp_vals == g]
                if len(g_edges) <= q:
                    selected_mask[g_edges] = True
                else:
                    top_k = np.argpartition(-w_u[g_edges], q - 1)[:q]
                    selected_mask[g_edges[top_k]] = True

        # 2. Stratified inter-regional edges across macro-lobe pairs
        inter_idx = np.nonzero(is_inter)[0]
        if len(inter_idx) > 0:
            pair_grp = src_grp[inter_idx].astype(np.int32) * 256 + dst_grp[inter_idx].astype(np.int32)
            uniq_pg, pg_counts = np.unique(pair_grp, return_counts=True)
            sqrt_pg = np.sqrt(pg_counts.astype(np.float64))
            pg_quotas = np.maximum(
                np.minimum(pg_counts, 40),
                np.rint(inter_budget * (sqrt_pg / np.maximum(sqrt_pg.sum(), 1.0))).astype(np.int64),
            )
            for pg, q in zip(uniq_pg, pg_quotas):
                pg_edges = inter_idx[pair_grp == pg]
                if len(pg_edges) <= q:
                    selected_mask[pg_edges] = True
                else:
                    top_k = np.argpartition(-w_u[pg_edges], q - 1)[:q]
                    selected_mask[pg_edges[top_k]] = True

        sel_indices = np.nonzero(selected_mask)[0]
        if len(sel_indices) > target_edges:
            # Trim excess by keeping highest weights
            keep_top = np.argpartition(-w_u[sel_indices], target_edges - 1)[:target_edges]
            sel_indices = sel_indices[keep_top]
        elif len(sel_indices) < target_edges:
            # Top up with globally strongest unselected edges
            rem_indices = np.nonzero(~selected_mask)[0]
            need = min(target_edges - len(sel_indices), len(rem_indices))
            if need > 0:
                if len(rem_indices) <= need:
                    add_idx = rem_indices
                else:
                    top_rem = np.argpartition(-w_u[rem_indices], need - 1)[:need]
                    add_idx = rem_indices[top_rem]
                sel_indices = np.concatenate([sel_indices, add_idx])

        # Sort final edges by weight descending for deterministic rendering priority
        sel_indices = sel_indices[np.argsort(-w_u[sel_indices], kind="mergesort")]
        src_u = src_u[sel_indices]
        dst_u = dst_u[sel_indices]
        w_u = w_u[sel_indices]
        pol_u = pol_u[sel_indices]
    else:
        ord_final = np.argsort(-w_u, kind="mergesort")
        src_u = src_u[ord_final]
        dst_u = dst_u[ord_final]
        w_u = w_u[ord_final]
        pol_u = pol_u[ord_final]

    # Log-scaled weight_norm in [1, 255]
    log_w = np.log1p(w_u)
    max_log_w = float(log_w.max()) if len(log_w) > 0 else 1.0
    if max_log_w <= 1e-9:
        w_norm = np.ones(len(w_u), dtype=np.uint8)
    else:
        w_norm = np.clip(np.rint(1.0 + 254.0 * (log_w / max_log_w)), 1.0, 255.0).astype(np.uint8)

    packed = np.empty(len(src_u), dtype=edge_dtype)
    packed["src_idx"] = src_u.astype(np.uint16)
    packed["dst_idx"] = dst_u.astype(np.uint16)
    packed["weight_norm"] = w_norm
    packed["polarity"] = pol_u.astype(np.uint8)

    if output_path is not None:
        Path(output_path).write_bytes(packed.tobytes())

    is_inter_final = sampled_region_idx[src_u] != sampled_region_idx[dst_u]
    return {
        "edge_count": int(len(packed)),
        "inter_regional_count": int(np.sum(is_inter_final)),
        "intra_regional_count": int(np.sum(~is_inter_final)),
        "polarity_counts": {
            "inhibitory": int(np.sum(pol_u == 0)),
            "excitatory": int(np.sum(pol_u == 1)),
            "modulatory": int(np.sum(pol_u == 2)),
        },
        "packed": packed,
    }


# ---------------------------------------------------------------------------
# Reusable Whole-Atlas Bundle Builder (FlyWire v783 or any parcellated Brain)
# ---------------------------------------------------------------------------
def build_atlas_bundle(
    neurons_df: pd.DataFrame,
    manifest: BrainAtlasManifest,
    output_dir: Path,
    apply_fafb_dorsal_up_transform: bool = True,
    unified_midline_regions: Sequence[str] = tuple(UNIFIED_MIDLINE_REGIONS),
    target_soma_sample: int = 18000,
    min_center_component: int = 25,
    connectivity_df: Optional[pd.DataFrame] = None,
    neuron_degrees: Optional[Dict[int, float]] = None,
    target_constellation_edges: int = 32000,
) -> Dict[str, Any]:
    """
    Generic, reusable 3D atlas bundle builder.
    Takes any parcellated neuron DataFrame (`x_um, y_um, z_um, region_id, side, top_nt`)
    and a `BrainAtlasManifest`, reconstructs volumetric 3D meshes, packs compact binary
    buffers, exports stratified soma point clouds + curved tracts, and writes the
    enriched `manifest.json`.
    """
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = neurons_df.copy()
    xyz_raw = df[["x_um", "y_um", "z_um"]].to_numpy(dtype=np.float64)
    if apply_fafb_dorsal_up_transform:
        xyz_3d = fafb_to_viewer_coords(xyz_raw)
    else:
        xyz_3d = xyz_raw.copy()

    df["_vx"] = xyz_3d[:, 0]
    df["_vy"] = xyz_3d[:, 1]
    df["_vz"] = xyz_3d[:, 2]

    # Compute anatomical L/R midline X
    left_x = df.loc[df["side"] == "left", "_vx"]
    right_x = df.loc[df["side"] == "right", "_vx"]
    if len(left_x) > 0 and len(right_x) > 0:
        x_mid = 0.5 * (float(left_x.mean()) + float(right_x.mean()))
    else:
        x_mid = float(df["_vx"].mean())
    brain_center = np.array([x_mid, float(df["_vy"].mean()), float(df["_vz"].mean())], dtype=np.float64)

    region_spec_map = {r.id: r for r in manifest.regions}
    unified_set = set(unified_midline_regions)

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

    for reg in manifest.regions:
        rid = reg.id
        sub_df = df[df["region_id"] == rid]
        if len(sub_df) == 0:
            raise ValueError(f"Region '{rid}' has 0 neurons in parquet!")

        all_pts = sub_df[["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)
        region_centroids_3d[rid] = all_pts.mean(axis=0)

        # Split into anatomical components (no fake midline bridges!)
        components: List[Tuple[str, np.ndarray]] = []
        if rid in unified_set:
            components.append(("center", all_pts))
        else:
            side_series = sub_df["side"].fillna("na").astype(str)
            left_pts = sub_df.loc[side_series == "left", ["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)
            right_pts = sub_df.loc[side_series == "right", ["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)
            center_pts = sub_df.loc[side_series == "center", ["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)
            other_pts = sub_df.loc[~side_series.isin(["left", "right", "center"]), ["_vx", "_vy", "_vz"]].to_numpy(dtype=np.float64)

            # Assign tiny center/na counts to nearest hemisphere by X
            extra_to_split: List[np.ndarray] = []
            if len(other_pts) > 0:
                extra_to_split.append(other_pts)
            if 0 < len(center_pts) < min_center_component:
                extra_to_split.append(center_pts)
                center_pts = np.zeros((0, 3), dtype=np.float64)

            if extra_to_split:
                extra = np.concatenate(extra_to_split, axis=0)
                ex_l = extra[extra[:, 0] < x_mid]
                ex_r = extra[extra[:, 0] >= x_mid]
                if len(ex_l) > 0:
                    left_pts = np.concatenate([left_pts, ex_l], axis=0) if len(left_pts) else ex_l
                if len(ex_r) > 0:
                    right_pts = np.concatenate([right_pts, ex_r], axis=0) if len(right_pts) else ex_r

            if len(left_pts) > 0:
                components.append(("left", left_pts))
            if len(right_pts) > 0:
                components.append(("right", right_pts))
            if len(center_pts) >= min_center_component:
                components.append(("center", center_pts))

            if not components:
                components.append(("center", all_pts))

        reg_vol = 0.0
        reg_area = 0.0
        reg_verts = 0
        reg_tris = 0
        reg_submesh_ids: List[str] = []

        for side_label, comp_pts in components:
            mesh_data = reconstruct_point_cloud_mesh(comp_pts)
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

    # Write meshes.bin
    meshes_bin_path = output_dir / "meshes.bin"
    with meshes_bin_path.open("wb") as f:
        for chunk in bin_chunks:
            f.write(chunk)

    # Write meshes_index.json
    meshes_index = {
        "schema_version": SCHEMA_VERSION,
        "atlas_id": manifest.atlas_id,
        "binary_file": "meshes.bin",
        "coordinate_frame": "threejs_dorsal_up_um",
        "brain_center_um": [round(float(x), 3) for x in brain_center],
        "total_submeshes": len(submeshes_meta),
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "submeshes": submeshes_meta,
    }
    meshes_index_path = output_dir / "meshes_index.json"
    with meshes_index_path.open("w", encoding="utf-8") as f:
        json.dump(meshes_index, f, ensure_ascii=False, indent=2)

    # Stratified Soma Point Cloud (with degree_norm + constellation edges)
    region_ids = [r.id for r in manifest.regions]
    macro_ids_order = [m.id for m in manifest.macro_lobes]
    macro_to_idx = {mid: i for i, mid in enumerate(macro_ids_order)}
    region_to_macro_idx = np.array(
        [macro_to_idx.get(region_spec_map[rid].macro_lobe_id, 0) for rid in region_ids],
        dtype=np.uint8,
    )

    soma_res = build_stratified_soma_sample_with_ids(
        df=df,
        region_ids=region_ids,
        target_total=target_soma_sample,
        apply_fafb_dorsal_up_transform=apply_fafb_dorsal_up_transform,
        connectivity_df=connectivity_df,
        neuron_degrees=neuron_degrees,
    )
    soma_xyz = soma_res["positions"]
    soma_reg = soma_res["region_idx"]
    soma_nt = soma_res["nt_idx"]
    soma_side = soma_res["side_idx"]
    soma_deg = soma_res["degree_norm"]
    sampled_ids = soma_res["sampled_ids"]

    soma_pos_bytes = np.ascontiguousarray(soma_xyz, dtype=np.float32).tobytes()
    soma_reg_bytes = np.ascontiguousarray(soma_reg, dtype=np.uint8).tobytes()
    soma_nt_bytes = np.ascontiguousarray(soma_nt, dtype=np.uint8).tobytes()
    soma_side_bytes = np.ascontiguousarray(soma_side, dtype=np.uint8).tobytes()
    soma_deg_bytes = np.ascontiguousarray(soma_deg, dtype=np.uint8).tobytes()

    soma_bin_path = output_dir / "neurons_sample.bin"
    pos_off = 0
    reg_off = len(soma_pos_bytes)
    nt_off = reg_off + len(soma_reg_bytes)
    side_off = nt_off + len(soma_nt_bytes)
    deg_off = side_off + len(soma_side_bytes)
    with soma_bin_path.open("wb") as f:
        f.write(soma_pos_bytes)
        f.write(soma_reg_bytes)
        f.write(soma_nt_bytes)
        f.write(soma_side_bytes)
        f.write(soma_deg_bytes)

    # Constellation Edges (real neuron-to-neuron directed edges in <HHBB format)
    constellation_bin_path = output_dir / "constellation_edges.bin"
    constellation_res = build_constellation_edges(
        sampled_ids=sampled_ids,
        sampled_region_idx=soma_reg,
        sampled_nt_idx=soma_nt,
        connectivity_df=connectivity_df,
        target_edges=target_constellation_edges,
        region_to_macro_idx=region_to_macro_idx,
        output_path=constellation_bin_path,
    )

    soma_meta = {
        "schema_version": SCHEMA_VERSION,
        "atlas_id": manifest.atlas_id,
        "binary_file": "neurons_sample.bin",
        "neuron_count": int(len(soma_xyz)),
        "total_brain_neurons": int(len(df)),
        "positions_byte_offset": pos_off,
        "region_idx_byte_offset": reg_off,
        "nt_idx_byte_offset": nt_off,
        "side_idx_byte_offset": side_off,
        "degree_byte_offset": deg_off,
        "constellation_edges_file": "constellation_edges.bin",
        "constellation_edge_count": int(constellation_res["edge_count"]),
        "constellation_edge_stride_bytes": 6,
        "constellation_edge_layout": "uint16 src_idx, uint16 dst_idx, uint8 weight_norm, uint8 polarity",
        "constellation_inter_regional_count": int(constellation_res["inter_regional_count"]),
        "constellation_intra_regional_count": int(constellation_res["intra_regional_count"]),
        "constellation_polarity_counts": constellation_res["polarity_counts"],
        "region_ids": region_ids,
        "region_colors": [region_spec_map[rid].color_hex for rid in region_ids],
        "nt_names": NT_ORDER,
        "nt_colors": [NT_COLORS[nt] for nt in NT_ORDER],
        "side_names": SIDE_ORDER,
    }
    soma_meta_path = output_dir / "neurons_sample_meta.json"
    with soma_meta_path.open("w", encoding="utf-8") as f:
        json.dump(soma_meta, f, ensure_ascii=False, indent=2)

    # Curved Connectome Tracts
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

    # Enrich manifest with Dorsal-Up 3D coordinates, mesh metadata & file pointers
    if apply_fafb_dorsal_up_transform:
        cs = manifest.coordinate_system
        vmin, vmax = fafb_bbox_to_viewer(cs.centered_bounds_min_um, cs.centered_bounds_max_um)
        cs.centered_bounds_min_um = vmin
        cs.centered_bounds_max_um = vmax
        cs.axes = {
            "x": "left (-X) to right (+X)",
            "y": "ventral (-Y) to dorsal (+Y) [Dorsal-Up Three.js Y-up, transformed via (x, -y, -z) from FAFB]",
            "z": "posterior (-Z) to anterior (+Z) [Anterior faces camera at +Z, transformed via (x, -y, -z) from FAFB]",
        }
        cs.coordinate_source_note = (
            cs.coordinate_source_note
            + " Viewer 3D transform: pos_3d = (x_um, -y_um, -z_um) [180 deg rigid rotation around X]."
        ).strip()

        for ml in manifest.macro_lobes:
            ml.centroid_um = fafb_vec_to_viewer(ml.centroid_um)

        for r in manifest.regions:
            r.centroid_um = fafb_vec_to_viewer(r.centroid_um)
            rmin, rmax = fafb_bbox_to_viewer(r.bbox_min_um, r.bbox_max_um)
            r.bbox_min_um = rmin
            r.bbox_max_um = rmax

        for t in manifest.top_tracts:
            t.source_centroid_um = fafb_vec_to_viewer(t.source_centroid_um)
            t.target_centroid_um = fafb_vec_to_viewer(t.target_centroid_um)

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
            "viewer_coordinate_transform": "pos_3d = (x_um, -y_um, -z_um)" if apply_fafb_dorsal_up_transform else "identity",
            "brain_center_um": [round(float(x), 3) for x in brain_center],
            "total_submeshes": len(submeshes_meta),
            "total_mesh_vertices": total_vertices,
            "total_mesh_triangles": total_triangles,
            "total_mesh_volume_um3": round(sum(s["volume_um3"] for s in submeshes_meta), 2),
            "soma_sample_count": int(len(soma_xyz)),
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
        raise ValueError(f"Manifest validation failed: {errors}")

    manifest_path = manifest.save_json(output_dir / "manifest.json", indent=2)

    elapsed = time.perf_counter() - t0
    bundle_files = [
        manifest_path,
        meshes_bin_path,
        meshes_index_path,
        soma_bin_path,
        soma_meta_path,
        constellation_bin_path,
        tracts_path,
    ]
    file_sizes = {p.name: p.stat().st_size for p in bundle_files}
    total_bytes = sum(file_sizes.values())

    return {
        "output_dir": str(output_dir),
        "elapsed_sec": round(elapsed, 2),
        "total_submeshes": len(submeshes_meta),
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "total_volume_um3": round(sum(s["volume_um3"] for s in submeshes_meta), 2),
        "soma_sample_count": int(len(soma_xyz)),
        "constellation_edge_count": int(constellation_res["edge_count"]),
        "constellation_inter_regional_count": int(constellation_res["inter_regional_count"]),
        "constellation_intra_regional_count": int(constellation_res["intra_regional_count"]),
        "constellation_polarity_counts": constellation_res["polarity_counts"],
        "tract_count": len(tracts_export),
        "file_sizes_bytes": file_sizes,
        "total_bundle_bytes": total_bytes,
    }


def write_viewer_atlas_index(
    atlases_root: Path,
    manifest: BrainAtlasManifest,
    atlas_subdir: str = "flywire_v783",
) -> Path:
    """Create or update `BrainAtlasViewer/data/atlases/index.json`."""
    index_path = atlases_root / "index.json"
    entry = AtlasIndexEntry(
        atlas_id=manifest.atlas_id,
        title_en=manifest.title_en,
        title_pt=manifest.title_pt,
        species_or_model=manifest.species_or_model,
        neuron_count=int(manifest.global_stats.get("total_neurons", sum(r.neuron_count for r in manifest.regions))),
        edge_count=int(
            manifest.global_stats.get("total_edges")
            or manifest.global_stats.get("total_edges_raw")
            or manifest.global_stats.get("mapped_edges")
            or 0
        ),
        synapse_count=int(
            manifest.global_stats.get("total_synapses")
            or manifest.global_stats.get("total_synapses_raw")
            or manifest.global_stats.get("mapped_synapses")
            or 0
        ),
        region_count=len(manifest.regions),
        macro_lobe_count=len(manifest.macro_lobes),
        manifest_file=f"{atlas_subdir}/manifest.json",
        neurons_file=f"{atlas_subdir}/neurons_sample.bin",
        viewer_ready=True,
    )

    if index_path.exists():
        idx = AtlasIndex.load_json(index_path)
        idx.atlases = [a for a in idx.atlases if a.atlas_id != entry.atlas_id]
        idx.atlases.insert(0, entry)
    else:
        idx = AtlasIndex(default_atlas_id=entry.atlas_id, atlases=[entry])

    return idx.save_json(index_path, indent=2)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Reconstruct 3D BrainAtlas WebGL bundle.")
    parser.add_argument("--data-dir", type=str, default=None, help="Root data directory containing brain_atlas/.")
    parser.add_argument("--connectivity", type=str, default=None, help="Optional connectivity parquet path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output bundle directory.")
    parser.add_argument("--target-edges", type=int, default=32000, help="Target constellation edge count.")
    args = parser.parse_args()

    data_root = Path(args.data_dir) if args.data_dir else DATA_ROOT
    parquet_path = data_root / "brain_atlas" / "flywire_v783_neurons_parcellated.parquet"
    stats_path = data_root / "brain_atlas" / "flywire_v783_connectome_stats.json"

    default_conn = Path(
        os.environ.get(
            "FLYWIRE_CONNECTIVITY_PARQUET",
            str(data_root / "flywire" / "Connectivity_783.parquet"),
        )
    )
    conn_path = Path(args.connectivity) if args.connectivity else default_conn

    print(f"[reconstruct_3d] Loading parquet: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"[reconstruct_3d] Loading manifest: {stats_path}")
    manifest = BrainAtlasManifest.load_json(stats_path)

    connectivity_df: Optional[pd.DataFrame] = None
    if conn_path.exists():
        print(f"[reconstruct_3d] Loading connectivity: {conn_path}")
        connectivity_df = pd.read_parquet(
            conn_path,
            columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory"],
        )
        print(f"[reconstruct_3d] Loaded {len(connectivity_df):,} directed edges.")
    else:
        print(f"[reconstruct_3d] Connectivity file not found at {conn_path}; using density proxy.")

    out_dir = Path(args.output_dir) if args.output_dir else (DEFAULT_VIEWER_ATLASES_DIR / "flywire_v783")
    print(f"[reconstruct_3d] Reconstructing 3D volumetric atlas -> {out_dir}")
    summary = build_atlas_bundle(
        neurons_df=df,
        manifest=manifest,
        output_dir=out_dir,
        apply_fafb_dorsal_up_transform=True,
        target_soma_sample=18000,
        connectivity_df=connectivity_df,
        target_constellation_edges=args.target_edges,
    )
    index_path = write_viewer_atlas_index(DEFAULT_VIEWER_ATLASES_DIR, manifest, atlas_subdir="flywire_v783")
    print(f"[reconstruct_3d] Updated atlas index: {index_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
