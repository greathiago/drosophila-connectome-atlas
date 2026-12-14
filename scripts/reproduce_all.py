#!/usr/bin/env python3
"""
End-to-End Reproduction Runner for the Drosophila Connectome Atlas Suite.

Executes the complete reproducible pipelines for:
  1. Female FlyWire FAFB v783 whole-brain parcellation, 3D reconstruction,
     volumetric template validation, and n=10 LIF virtual neurophysiology.
  2. Male CNS v1.0 whole-CNS (Brain + Cervical Connective + VNC) parcellation,
     3D reconstruction, and n=10 calibrated LIF virtual neurophysiology.
  3. Cross-individual comparative statistics (Female FlyWire v783 vs. Male CNS v1.0).
  4. 300-DPI publication figures for both manuscripts.
  5. Offline publication-grade PDF export for both manuscripts.

Usage:
  python scripts/reproduce_all.py --stage all --data-dir ./data --skip-missing-raw
  python scripts/reproduce_all.py --stage flywire --data-dir ./data
  python scripts/reproduce_all.py --stage male_cns --data-dir ./data
  python scripts/reproduce_all.py --stage comparative --data-dir ./data
  python scripts/reproduce_all.py --stage figures --data-dir ./data
  python scripts/reproduce_all.py --stage pdfs
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent

DOWNLOAD_GUIDANCE = """
================================================================================
RAW CONNECTOME DATA NOT FOUND
================================================================================
To reproduce the full connectome parcellation, 3D reconstruction, comparative
statistics, and LIF simulations from scratch, download the official public
datasets and place them under your --data-dir (default: ./data):

1. Female FlyWire FAFB v783 (Princeton / Cambridge FlyWire Consortium)
   Portal: https://codex.flywire.ai/api/download  (and Zenodo v783 release)
   Expected files under <data-dir>/flywire/:
     - flywire_neuron_annotations.tsv
     - Connectivity_783.parquet
     - Completeness_783.csv

2. Male CNS v1.0 (Janelia FlyEM)
   Portal: https://neuprint.janelia.org/  (dataset: male-cns:v1.0)
           https://flyem-cns.janelia.org/
   Expected files under <data-dir>/male_cns/:
     - body-annotations-male-cns-v1.0.feather (or .csv.gz)
     - connectome-weights-male-cns-v1.0-minconf-0.5.feather (or .csv.gz)

Note: The pre-built interactive 3D WebGL Constellation Explorer
(BrainAtlasViewer/) and both complete manuscripts + 300-DPI figures (papers/)
work 100% offline out of the box without downloading raw EM tables.
Launch the 3D Explorer immediately with:
  python BrainAtlasViewer/serve.py
================================================================================
"""


def _check_flywire_raw(data_dir: Path) -> List[Path]:
    fw_dir = data_dir / "flywire"
    required = [
        fw_dir / "flywire_neuron_annotations.tsv",
        fw_dir / "Connectivity_783.parquet",
        fw_dir / "Completeness_783.csv",
    ]
    return [p for p in required if not p.exists()]


def _check_male_cns_raw(data_dir: Path) -> List[str]:
    mc_dir = data_dir / "male_cns"
    missing: List[str] = []
    if not mc_dir.exists():
        return [
            str(mc_dir / "body-annotations-male-cns-v1.0.feather"),
            str(mc_dir / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"),
        ]
    files = [p.name.lower() for p in mc_dir.iterdir() if p.is_file()]
    if not any("annotation" in n and (n.endswith(".feather") or n.endswith(".csv.gz") or n.endswith(".tsv")) for n in files):
        missing.append(str(mc_dir / "body-annotations-male-cns-v1.0.feather"))
    if not any(("weight" in n or "connectome" in n) and (n.endswith(".feather") or n.endswith(".csv.gz") or n.endswith(".parquet")) for n in files):
        missing.append(str(mc_dir / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"))
    return missing


def _build_env(data_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    resolved = str(data_dir.resolve())
    env["FLYWIRE_ATLAS_DATA_DIR"] = resolved
    env["MALE_CNS_ATLAS_DATA_DIR"] = resolved
    env["ATLAS_OUTPUT_DIR"] = str((data_dir / "brain_atlas").resolve())
    env["MALE_CNS_RAW_DIR"] = str((data_dir / "male_cns").resolve())
    env["FLYWIRE_ANNOTATIONS_TSV"] = str((data_dir / "flywire" / "flywire_neuron_annotations.tsv").resolve())
    env["FLYWIRE_CONNECTIVITY_PARQUET"] = str((data_dir / "flywire" / "Connectivity_783.parquet").resolve())
    env["FLYWIRE_COMPLETENESS_CSV"] = str((data_dir / "flywire" / "Completeness_783.csv").resolve())
    return env


def _run(cmd: List[str], env: Dict[str, str], label: str) -> None:
    print(f"\n[reproduce_all] >>> {label}")
    print(f"[reproduce_all]     $ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def run_flywire(data_dir: Path, env: Dict[str, str], skip_missing: bool) -> None:
    missing = _check_flywire_raw(data_dir)
    if missing:
        print("[reproduce_all] Missing FlyWire FAFB v783 raw files:")
        for p in missing:
            print(f"  - {p}")
        print(DOWNLOAD_GUIDANCE)
        if skip_missing:
            print("[reproduce_all] Skipping stage 'flywire' (--skip-missing-raw).")
            return
        sys.exit(1)

    py = sys.executable
    _run([py, "-m", "BrainAtlas.parcellation"], env, "FlyWire v783: Hierarchical Parcellation & Graph Metrics")
    _run([py, "-m", "BrainAtlas.reconstruct_3d", "--data-dir", str(data_dir)], env, "FlyWire v783: 3D Volumetric Reconstruction")
    _run([py, "-m", "BrainAtlas.validate_geometry", "--data-dir", str(data_dir)], env, "FlyWire v783: 3D Volumetric Template Validation")
    _run([py, "-m", "BrainAtlas.run_experiments", "--data-dir", str(data_dir)], env, "FlyWire v783: Whole-Brain LIF Experiments & Lesions (n=10)")


def run_male_cns(data_dir: Path, env: Dict[str, str], skip_missing: bool) -> None:
    missing = _check_male_cns_raw(data_dir)
    if missing:
        print("[reproduce_all] Missing Male CNS v1.0 raw files:")
        for p in missing:
            print(f"  - {p}")
        print(DOWNLOAD_GUIDANCE)
        if skip_missing:
            print("[reproduce_all] Skipping stage 'male_cns' (--skip-missing-raw).")
            return
        sys.exit(1)

    py = sys.executable
    raw_dir = str((data_dir / "male_cns").resolve())
    out_dir = str((data_dir / "brain_atlas").resolve())
    _run([py, "-m", "BrainAtlas.male_cns_parcellation", "--raw-dir", raw_dir, "--output-dir", out_dir], env, "Male CNS v1.0: Whole-CNS Parcellation & Cervical Connective Budget")
    _run([py, "-m", "BrainAtlas.male_cns_reconstruct", "--data-dir", out_dir, "--raw-dir", raw_dir], env, "Male CNS v1.0: Whole-CNS 3D Volumetric Reconstruction")
    _run([py, "-m", "BrainAtlas.run_male_cns_experiments", "--data-dir", str(data_dir)], env, "Male CNS v1.0: Whole-CNS LIF Experiments & Lesions (n=10)")


def run_comparative(data_dir: Path, env: Dict[str, str], skip_missing: bool) -> None:
    missing = _check_flywire_raw(data_dir) + [Path(p) for p in _check_male_cns_raw(data_dir)]
    if missing:
        print("[reproduce_all] Missing raw files required for comparative analysis:")
        for p in missing:
            print(f"  - {p}")
        print(DOWNLOAD_GUIDANCE)
        if skip_missing:
            print("[reproduce_all] Skipping stage 'comparative' (--skip-missing-raw).")
            return
        sys.exit(1)

    py = sys.executable
    _run(
        [
            py,
            "-m",
            "BrainAtlas.comparative_female_vs_male",
            "--data-dir",
            str((data_dir / "brain_atlas").resolve()),
            "--male-raw-dir",
            str((data_dir / "male_cns").resolve()),
            "--fw-conn-parquet",
            str((data_dir / "flywire" / "Connectivity_783.parquet").resolve()),
        ],
        env,
        "Comparative Connectomics: Female FlyWire v783 vs. Male CNS v1.0",
    )


def run_figures(data_dir: Path, env: Dict[str, str], skip_missing: bool) -> None:
    stats_dir = data_dir / "brain_atlas"
    fw_needed = [
        stats_dir / "flywire_v783_connectome_stats.json",
        stats_dir / "flywire_v783_experiments.json",
        stats_dir / "flywire_v783_geometry_validation.json",
    ]
    mc_needed = [
        stats_dir / "male_cns_v1_connectome_stats.json",
        stats_dir / "comparative_female_vs_male.json",
        stats_dir / "male_cns_v1_experiments.json",
    ]
    py = sys.executable
    if all(p.exists() for p in fw_needed):
        _run([py, str(REPO_ROOT / "BrainAtlas" / "generate_paper_figures.py")], env, "Paper 1: Generate 300-DPI Figures (Fig 1–5)")
    elif skip_missing:
        print("[reproduce_all] Skipping Paper 1 figures (intermediate JSON stats not in --data-dir).")
    else:
        print("[reproduce_all] Missing Paper 1 intermediate JSON stats:", [str(p) for p in fw_needed if not p.exists()])
        sys.exit(1)

    if all(p.exists() for p in mc_needed):
        _run([py, str(REPO_ROOT / "BrainAtlas" / "generate_paper2_figures.py")], env, "Paper 2: Generate 300-DPI Figures (Fig 1–4)")
    elif skip_missing:
        print("[reproduce_all] Skipping Paper 2 figures (intermediate JSON stats not in --data-dir).")
    else:
        print("[reproduce_all] Missing Paper 2 intermediate JSON stats:", [str(p) for p in mc_needed if not p.exists()])
        sys.exit(1)


def run_pdfs(env: Dict[str, str]) -> None:
    py = sys.executable
    exporter = str(REPO_ROOT / "BrainAtlas" / "export_paper_pdf.py")
    _run(
        [
            py,
            exporter,
            "--md",
            str(REPO_ROOT / "papers" / "FlyWire_Drosophila_Whole_Brain_Functional_Atlas.md"),
            "--pdf",
            str(REPO_ROOT / "papers" / "FlyWire_Drosophila_Whole_Brain_Functional_Atlas.pdf"),
            "--lang",
            "en",
        ],
        env,
        "Paper 1: Export Offline Publication PDF",
    )
    _run(
        [
            py,
            exporter,
            "--md",
            str(REPO_ROOT / "papers" / "Male_CNS_Whole_Body_Connectome_and_Sex_Individual_Comparison.md"),
            "--pdf",
            str(REPO_ROOT / "papers" / "Male_CNS_Whole_Body_Connectome_and_Sex_Individual_Comparison.pdf"),
            "--lang",
            "en",
            "--title",
            "Whole-CNS Connectome Architecture, Cross-Individual Plasticity, Sexual Dimorphism, and Virtual Neurophysiology in Drosophila melanogaster",
            "--footer",
            "Male CNS v1.0 vs. Female FlyWire v783 — Whole-CNS Connectome & Comparative Neurophysiology",
        ],
        env,
        "Paper 2: Export Offline Publication PDF",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the Drosophila Connectome Atlas pipelines, figures, and PDFs."
    )
    parser.add_argument(
        "--stage",
        choices=["all", "flywire", "male_cns", "comparative", "figures", "pdfs"],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Root directory for raw datasets and intermediate outputs (default: ./data).",
    )
    parser.add_argument(
        "--skip-missing-raw",
        action="store_true",
        help="Print download guidance and skip stages whose raw files are not present.",
    )
    args = parser.parse_args()

    env = _build_env(args.data_dir)
    stage = args.stage

    if stage in ("all", "flywire"):
        run_flywire(args.data_dir, env, args.skip_missing_raw)
    if stage in ("all", "male_cns"):
        run_male_cns(args.data_dir, env, args.skip_missing_raw)
    if stage in ("all", "comparative"):
        run_comparative(args.data_dir, env, args.skip_missing_raw)
    if stage in ("all", "figures"):
        run_figures(args.data_dir, env, args.skip_missing_raw)
    if stage in ("all", "pdfs"):
        run_pdfs(env)

    print("\n[reproduce_all] Done.")


if __name__ == "__main__":
    main()
