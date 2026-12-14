# Drosophila Connectome Atlas

### Whole-Brain (FlyWire FAFB v783) & Whole-CNS (Male CNS v1.0) Functional Parcellation, Cross-Individual Comparative Connectomics, and Causal Virtual Neurophysiology

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dataset: FlyWire v783](https://img.shields.io/badge/FlyWire_FAFB_v783-139%2C248_neurons_%7C_54.49M_synapses-0ea5e9.svg)](https://codex.flywire.ai/)
[![Dataset: Male CNS v1.0](https://img.shields.io/badge/Male_CNS_v1.0-164%2C587_neurons_%7C_124.03M_synapses-f97316.svg)](https://neuprint.janelia.org/)
[![3D Explorer: WebGL Offline](https://img.shields.io/badge/3D_Explorer-Offline_WebGL_Constellation-10b981.svg)](#quickstart-interactive-3d-constellation-explorer)
[![Zenodo: v1.0.0 Ready](https://img.shields.io/badge/Zenodo-v1.0.0_Metadata_Ready-6366f1.svg)](.zenodo.json)

---

**Drosophila Connectome Atlas** is a self-contained, open-source computational neuroanatomy and virtual neurophysiology suite covering **100% of two complete adult *Drosophila melanogaster* connectomes**:

1. **Adult Female Whole-Brain Connectome — FlyWire FAFB v783** (`139,248` neurons, `15.09M` directed edges, `54.49M` chemical synapses).
2. **Adult Male Whole-CNS Connectome — Janelia FlyEM Male CNS v1.0** (`164,587` traced connected neurons spanning Brain, Cervical Connective, and Ventral Nerve Cord [VNC], `25.56M` directed edges, `124.03M` synapses).

This repository bundles the complete reproducible Python analysis and simulation codebase (`BrainAtlas/`), an **offline zero-dependency 3D WebGL Constellation Explorer** (`BrainAtlasViewer/`), and **two full-length research manuscripts** with 300-DPI figures and publication-grade PDFs (`papers/`).

---

## Interactive 3D WebGL Constellation Explorer

| Female Whole-Brain (`flywire_v783` — Constellation) | Male Whole-CNS (`male_cns_v1` — Constellation) |
| :---: | :---: |
| ![Female FlyWire v783 Constellation](docs/screenshots/constellation_flywire_v783.png) | ![Male CNS v1.0 Constellation](docs/screenshots/constellation_male_cns_v1.png) |

| Male Whole-CNS Brain + Cervical Connective + VNC (`male_cns_v1` — Hybrid Volumetric + Constellation View) |
| :---: |
| ![Male CNS v1.0 Hybrid View](docs/screenshots/hybrid_male_cns_v1.png) |

---

## Key Scientific Findings

### Study 1 — Adult Female Whole-Brain Functional Atlas & Causal Virtual Neurophysiology (`FlyWire FAFB v783`)
📄 **[Read Markdown](papers/FlyWire_Drosophila_Whole_Brain_Functional_Atlas.md)** | 📑 **[Download PDF](papers/FlyWire_Drosophila_Whole_Brain_Functional_Atlas.pdf)**

- **Lossless Hierarchical Parcellation:** Partitions **100% of 139,248 neurons** (`0` unassigned) and **54,492,922 synapses** into **8 Macro-Lobes** and **29 Functional Sub-Regions**, revealing that the Optic Lobe accounts for **63.87%** of all neurons (`88,938`), **66.62%** of synapses are inter-regional, and Descending Neurons (`out_descending`) form the sharpest convergence bottleneck (**0.94%** of neurons capturing **6.76%** of total PageRank mass, **7.2× enrichment**).
- **Validated 3D Volumetric Reconstruction:** Pure-NumPy Surface Nets with Taubin smoothing reconstructs **58 closed bilateral sub-meshes** (`77.60 M µm³`) from intra-neuropil coordinates (`pos_xyz`), achieving a **Dice Similarity Coefficient (DSC) of 0.8875** (`IoU = 0.7977`, `HD95 = 32.0 µm`) against `FLYWIRE_whole_brain.ply`, **92.03%** strict neuron enclosure (**96.0%** within 1 voxel), and **0.9317** bilateral volume symmetry across 27 paired regions.
- **Replicated Whole-Brain LIF Virtual Neurophysiology (`n = 10`):** Reproduces canonical ethological cascades across `138,639` simulated neurons (Shiu et al. 2024 ODEs, `dt = 0.2 ms`, Student-*t* 95% CIs):
  - *Sugar Proboscis Extension Reflex (PER):* `MN9` fires at **99.2 ± 3.6 Hz**, suppressed by **-87.10% ± 6.23%** (to `12.8 ± 6.0 Hz`) under bitter co-stimulation.
  - *Visual Looming Escape:* recruits `LPLC2` (`59.0 ± 2.3` active) and Giant Fiber `DNp01` (`42.0 ± 4.6 Hz` max) within **6 ms**.
  - *Olfactory Attraction:* bifurcates from Antennal Lobe (`4 ms`, `153.9 Hz`) to Lateral Horn (`6 ms`, `73.5 Hz`) and Mushroom Body (`12–16 ms`, `MBON 153.8 Hz`).
  - *Robustness & Convergence:* synaptic weight sweeps (`w_syn ±20%`) yield `r = 0.993` (`-20%`) and `r = 0.981` (`+20%`); timestep halving (`dt = 0.1` vs. `0.2 ms`) confirms numerical convergence (`mean r = 0.9998`, `MAE = 0.0585 Hz`).
- **Causal In Silico Synaptic Ablations:** Silencing `vp_lobula_columnar` abolishes `DNp01` (**-100.0%**) and suppresses VLP (**-77.28%**); silencing `olf_antennal_lobe` abolishes Kenyon cells and MBONs (**-100.0%**) and Lateral Horn (**-99.98%**); silencing `cb_gnathal_sez` abolishes `out_motor` and `MN9` (**-100.0%**).

---

### Study 2 — Male Whole-CNS Architecture, Cross-Individual Plasticity, Sexual Dimorphism & Whole-Body Simulation (`Male CNS v1.0 vs. Female FlyWire v783`)
📄 **[Read Markdown](papers/Male_CNS_Whole_Body_Connectome_and_Sex_Individual_Comparison.md)** | 📑 **[Download PDF](papers/Male_CNS_Whole_Body_Connectome_and_Sex_Individual_Comparison.pdf)**

- **Unified Brain + Cervical Connective + VNC Parcellation:** Processes **164,587 traced connected neurons** (`142,397` Brain + `22,190` VNC), **25,563,197 directed edges**, and **124,025,046 synapses** (`minconf ≥ 0.5`) into **12 Macro-Lobes** and **38 Functional Sub-Regions**, reconstructed into **75 watertight 3D sub-meshes** (`149.92 M µm³`).
- **Bidirectional Cervical Connective Bottleneck:** Quantifies a tightly balanced Brain↔VNC information highway: **2.99M** Brain→VNC vs. **2.88M** VNC→Brain synapses, driven by **1,318 descending neurons (DNs)** (`2.45M` synapses) and **1,854 ascending neurons (ANs)** (`2.66M` synapses; **DN/AN ratio = 0.921**).
- **Cross-Individual Plasticity ("Nurture") vs. Innate Stereotypy ("Nature"):** Aligning **7,332 homologous cell types** (`94.30%` female, `94.65%` male brain neurons) normalized for inter-dataset EM capture (`scale_{M→F} = 0.55561`) shows that associative reinforcement (`DAN→MBON`, median divergence `0.3309`) and learned-valence readout (`MBON→SMP/SLP`, `0.3512`) circuits diverge significantly above both intra-individual L/R baselines (`0.2541`/`0.1851` and `0.2806`/`0.2694`) and the innate Central Complex compass (`CX_compass`, `0.2845`; `p_perm = 0.0452` for `DAN→MBON`).
- **Structural & Dynamical Sexual Dimorphism:** Maps **5,012** `fru`/`dsx`-annotated and **2,368** dimorphic-tagged neurons (male-specific `pIP10`, `Tm26`, and 99 VNC song CPG `vMS`/`dMS`/`TN` neurons vs. female-specific `oviDNa/b` and `pC1d/e`). Under identical multimodal courtship stimulation, whole-CNS LIF simulations (`24.89M` signed edges, calibrated `w_syn = 0.1528 mV`, excitatory NMJ glutamate polarity for 306 motor neurons, `n = 10` seeds) trigger a sustained male song cascade (`pC1 3.55 Hz → pIP10 55.8 Hz → dPR1 96.0 Hz → wing song MNs 37.3 Hz`) while remaining silent in the female brain (`pC1 0.00 Hz`, `pIP10` absent).
- **Whole-Body Causal Lesions:**
  - *Lesion A (Virtual Cervical Transection):* abolishes VNC escape motor output (**-100.0%**) while preserving upstream Brain visual processing (`+0.12%`).
  - *Lesion B (`pC1 + pIP10` Silencing):* reduces VNC song CPG `TN1` by **-56.60%** and wing song MNs by **-32.56%**.
  - *Lesion C (`vnc_ascending_tracts` Silencing):* suppresses Brain VLP (**-30.11%**) and SEZ (**-17.49%**) during locomotion, demonstrating causal body-to-brain feedback.

---

## Quickstart: Interactive 3D Constellation Explorer

The 3D WebGL Explorer (`BrainAtlasViewer/`) is **100% offline and self-contained** (pre-built binary meshes, 3D neuron constellations, synaptic tracts, and simulation heatmaps for both `flywire_v783` and `male_cns_v1` are included—no raw dataset download required).

### Option A — Python Command (Windows, macOS, Linux)
```bash
python BrainAtlasViewer/serve.py
```
This launches a zero-dependency local HTTP server at **`http://127.0.0.1:8765/`** and automatically opens your default browser.

### Option B — 1-Click Launchers
- **Windows:** Double-click `scripts/open_viewer.bat`
- **macOS / Linux:** Run `./scripts/open_viewer.sh`

**Useful URL parameters:**
- Female Brain Constellation: `http://127.0.0.1:8765/?atlas=flywire_v783&mode=constellation&preset=frontal`
- Male Whole-CNS Constellation: `http://127.0.0.1:8765/?atlas=male_cns_v1&mode=constellation&preset=frontal`
- Male Whole-CNS Hybrid Dorsal: `http://127.0.0.1:8765/?atlas=male_cns_v1&mode=hybrid&preset=dorsal`

---

## Full Reproduction Guide

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Official Public Connectome Datasets
Raw EM connectivity tables (> 1 GB) are excluded from this repository to keep it lightweight. Download them from their official public portals and place them under `./data/` (or pass `--data-dir <path>`):

| Dataset | Official Public Source | Expected Location under `./data/` |
| :--- | :--- | :--- |
| **FlyWire FAFB v783** (Female Brain) | [FlyWire Codex Downloads](https://codex.flywire.ai/api/download) & [Zenodo FAFB v783](https://zenodo.org/) (Dorkenwald et al. 2024; Schlegel et al. 2024) | `data/flywire/flywire_neuron_annotations.tsv`<br>`data/flywire/Connectivity_783.parquet`<br>`data/flywire/Completeness_783.csv` |
| **Janelia FlyEM Male CNS v1.0** (Male Whole-CNS) | [Janelia neuPrint (`male-cns:v1.0`)](https://neuprint.janelia.org/) & [FlyEM CNS Portal](https://flyem-cns.janelia.org/) (Berg et al. 2025) | `data/male_cns/body-annotations-male-cns-v1.0.feather`<br>`data/male_cns/connectome-weights-male-cns-v1.0-minconf-0.5.feather` |

### 3. Run the Reproduction Pipeline
```bash
# Run all stages (parcellation, 3D meshes, validation, comparative stats, LIF simulations, figures, PDFs)
python scripts/reproduce_all.py --stage all --data-dir ./data

# Or run individual stages:
python scripts/reproduce_all.py --stage flywire --data-dir ./data
python scripts/reproduce_all.py --stage male_cns --data-dir ./data
python scripts/reproduce_all.py --stage comparative --data-dir ./data
python scripts/reproduce_all.py --stage figures --data-dir ./data
python scripts/reproduce_all.py --stage pdfs

# Dry-check / skip stages whose raw EM files are not yet downloaded:
python scripts/reproduce_all.py --stage all --data-dir ./data --skip-missing-raw
```

Environment overrides (`FLYWIRE_ATLAS_DATA_DIR`, `MALE_CNS_ATLAS_DATA_DIR`, `ATLAS_OUTPUT_DIR`, `MALE_CNS_RAW_DIR`) are also respected by all individual `BrainAtlas` modules.

---

## Repository Structure

```text
DrosophilaConnectomeAtlas/
├── BrainAtlas/                 # Core parcellation, 3D reconstruction, LIF engine, comparative stats, figure & PDF scripts
├── BrainAtlasViewer/           # Offline 3D WebGL Constellation Explorer + pre-built flywire_v783 & male_cns_v1 bundles
├── papers/                     # Both full-length manuscripts (Markdown + PDF) and 300-DPI figures
│   ├── figures/                # Paper 1 figures (fig1–fig5)
│   └── figures_male_cns/       # Paper 2 figures (fig1–fig4)
├── docs/screenshots/           # High-resolution WebGL Explorer screenshots
├── scripts/                    # CLI reproduction runner (reproduce_all.py) & 1-click viewer launchers
├── CITATION.cff                # Machine-readable citation metadata (CFF 1.2.0)
├── .zenodo.json                # Zenodo archival metadata (v1.0.0)
├── requirements.txt            # Minimal Python scientific stack
└── LICENSE                     # MIT License
```

---

## Citation

If you use this software, 3D atlas bundles, or either manuscript in your research, please cite this repository via [`CITATION.cff`](CITATION.cff) or the BibTeX entry below (alongside the primary FlyWire FAFB v783 and Janelia FlyEM Male CNS v1.0 dataset publications):

```bibtex
@software{drosophila_connectome_atlas_2026,
  author       = {Thiago},
  title        = {{Drosophila Connectome Atlas: Whole-Brain (FlyWire FAFB v783) and Whole-CNS (Male CNS v1.0) Functional Parcellation, Comparative Connectomics, and Causal Virtual Neurophysiology}},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {GitHub / Zenodo},
  url          = {https://github.com/greathiago/drosophila-connectome-atlas}
}
```

---

## AI Assistance Transparency

AI-assisted software engineering tools were used during development to accelerate code refactoring, visualization layout verification, and manuscript drafting. All connectome parcellations, graph-theoretic computations, non-parametric statistical tests, multi-seed LIF spiking simulations, volumetric benchmarks, and biological interpretations were executed deterministically in pure Python/NumPy with fixed random seeds and programmatically audited directly against ground-truth empirical artifacts.

---

## License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for full terms. Empirical connectome datasets remain subject to the original licenses and citation requirements of the **FlyWire Consortium** (FAFB v783) and **HHMI Janelia Research Campus / FlyEM** (Male CNS v1.0).
