# Whole-Brain Functional Atlas, 3D Volumetric Validation, and Causal Virtual Neurophysiology of *Drosophila melanogaster* (FlyWire FAFB v783)

**Authors:** Independent Computational Neuroanatomy Research  
**Date:** December 2026  
**Repository & Empirical Data:** Whole-Brain Connectome Atlas & Virtual Neurophysiology Suite (`flywire_v783`)  
**Correspondence:** Analysis and visualization modules (`BrainAtlas/` and `BrainAtlasViewer/`)

---

## Abstract

**Background:** Classical mammalian functional neuroanatomy—from gross lobar subdivisions (occipital, temporal, parietal, frontal, cerebellum, and brainstem) to Brodmann cytoarchitectonic areas—established that specialized perception, associative memory, and motor control emerge from modular neural architectures. In humans (~86 billion neurons), complete single-synapse connectomics remains out of reach. The release of the complete adult *Drosophila melanogaster* connectome (FlyWire FAFB v783) makes it possible to unify 3D volumetric parcellation, directed graph theory, parameter-validated spiking neurophysiology, and causal in silico perturbations across an entire adult brain.

**Methods:** We analyzed 100% of the FlyWire FAFB v783 connectome (**139,248 neurons**, **15,091,983 directed edges**, and **54,492,922 chemical synapses**, of which 54,490,417 map between annotated neurons). We defined a lossless two-level hierarchical parcellation (**8 Macro-Lobes**, **29 Sub-Regions**, zero unassigned neurons), reconstructed **58 closed 3D volumetric sub-meshes** via pure-NumPy Surface Nets with Taubin smoothing (**77.60 M µm³**) from intra-neuropil coordinates (`pos_xyz`), and quantitatively validated our 3D geometry on an 8 µm voxel grid against standard anatomical templates (`FLYWIRE_whole_brain.ply`, `FLYWIRE.ply`, and `JRC2018F.ply`). We quantified directed graph metrics (PageRank mass, Hub Score, *Drosophila*-specific excitatory/inhibitory [E/I] polarity, and neurotransmitter architecture) and executed **8 whole-brain Leaky Integrate-and-Fire (LIF) neurophysiology experiments** (`138,639` simulated neurons, Shiu et al. 2024 *Nature* ODEs, `dt = 0.2 ms`, `500 ms`/trial, **`n = 10` independent trials** per scenario with two-tailed Student-*t* 95% confidence intervals [CIs]), complemented by synaptic weight sensitivity (`w_syn ±20%`), numerical timestep convergence (`dt = 0.1` vs. `0.2 ms`), and **3 causal in silico synaptic ablations**.

**Results:** The Optic Lobe comprises **63.87%** of all neurons (**88,938**; **24.75 M µm³**), followed by the Central Protocerebrum & Subesophageal Zone (SEZ) (**15.07%**, **20,989**; **17.85 M µm³**) and Visual Projection Pathways (**6.15%**, **8,562**; **13.34 M µm³**). Across the brain, **66.62%** of synapses are inter-regional, with a global E/I ratio of **1.48** (synapses) and **1.96** (neurons), dominated by acetylcholine (**61.90%**), inhibitory glutamate via GluClα (**17.86%**), and GABA (**13.77%**). Descending Neurons (`out_descending`) form the sharpest convergence bottleneck (**0.94%** of neurons capturing **6.76%** of total PageRank mass, **7.2×** enrichment). Against `FLYWIRE_whole_brain.ply`, our 3D reconstruction achieved a **Dice coefficient (DSC) of 0.8875**, **IoU of 0.7977**, and **HD95 of 32.0 µm**, enclosing **92.03%** of neurons strictly (**96.0%** within 1 voxel) with a **0.9317** bilateral volume symmetry index across 27 paired regions. Whole-brain LIF simulations (`n = 10`) reproduced canonical ethological cascades: sugar proboscis extension reflex (PER) drove `MN9` at **99.2 ± 3.6 Hz**, suppressed by **-87.10% ± 6.23%** (to **12.8 ± 6.0 Hz**) under bitter co-stimulation; visual looming recruited `LPLC2` (**59.0 ± 2.3** active; **4.86 ± 0.13 Hz**) and Giant Fiber `DNp01` (**42.0 ± 4.6 Hz** max) within **6 ms**; olfactory attraction bifurcated from Antennal Lobe (**4 ms**, **153.9 ± 0.1 Hz**) to Lateral Horn (**6 ms**, **73.5 ± 0.05 Hz**) and Mushroom Body (**12–16 ms**, `MBON` **153.8 ± 0.1 Hz**); and mechanosensory/auditory stimulation recruited `aBN1` (**51.0–63.0 Hz**) and `aDN1`/`aDN2` (**21.8–28.0 Hz**). Regional dynamics were highly robust to synaptic weight perturbations (`r = 0.993` at `-20%`; `r = 0.981` at `+20%`) and numerically converged under timestep halving (**mean `r = 0.9998`**, **MAE = `0.0585 Hz`**). Targeted in silico ablations proved causal necessity: silencing `vp_lobula_columnar` abolished `DNp01` (**-100.0%**) and reduced Ventrolateral Protocerebrum activity by **-77.28% ± 2.13%**; silencing `olf_antennal_lobe` abolished `mb_kenyon_cells` and `mb_output_neurons` (**-100.0%**) and reduced `olf_lateral_horn` by **-99.98%**; and silencing `cb_gnathal_sez` abolished `out_motor` and `MN9` (**-100.0%**).

**Conclusions:** This open, reproducible functional atlas bridges single-synapse connectomics, validated 3D volumetric anatomy, and causal whole-brain dynamics, revealing conserved computational motifs between insect and mammalian brains via convergent evolution and offering concrete architectural principles for embodied spiking neural networks.

**Keywords:** *Drosophila melanogaster*; Connectome; FlyWire FAFB v783; 3D Brain Parcellation; Volumetric Validation; Virtual Neurophysiology; Leaky Integrate-and-Fire; Parameter Sensitivity; In Silico Ablation; Comparative Neuroanatomy.

---

## 1. Introduction

Since the foundational localization studies of Paul Broca, Carl Wernicke, and Korbinian Brodmann in the late nineteenth and early twentieth centuries (Brodmann, 1909), systems neuroscience has organized brain function around modular regional maps. In humans, partitioning the encephalon into macro-anatomical territories—the **Occipital Lobe** (primary and associative visual cortex, areas V1–V5/MT), **Temporal Lobe** (audition, object recognition, hippocampal memory, and amygdalar valence), **Parietal Lobe** (somatosensation, spatial attention, and navigation), **Frontal Lobe** (executive control and motor planning), **Basal Ganglia and Cerebellum** (action selection, reinforcement learning, and motor coordination), and **Brainstem / Spinal Cord** (orofacial reflexes and descending motor tracts)—transformed tens of billions of neurons into a tractable system of cooperating modules.

In vertebrates, however, the multi-order-of-magnitude gap between millimeter-scale functional neuroimaging (fMRI) and nanometer-scale synaptic microcircuitry still precludes whole-brain causal simulation from an empirical wiring diagram. That barrier was broken in invertebrates by the Full Adult Fly Brain (FAFB) transmission electron microscopy volume and the collaborative **FlyWire** consortium (Zheng et al., 2018; Dorkenwald et al., 2024; Schlegel et al., 2024), which delivered the complete adult female *Drosophila melanogaster* connectome (**v783**) comprising **139,248 neurons** and **54.49 million chemical synapses**, alongside synapse-level neurotransmitter predictions (Eckstein et al., 2024), whole-brain network statistics (Lin et al., 2024), and an experimentally validated whole-brain computational spiking model (Shiu et al., 2024).

Despite the extraordinary richness of these primary datasets, practical exploration and comparative synthesis face three persistent challenges: (i) the more than 8,400 annotated cell types in FlyWire v783 are too fine-grained to provide an immediate, lobe-level functional overview analogous to human neuroanatomy; (ii) there has been no unified, quantitatively validated 3D volumetric surface parcellation covering **100% of all 139,248 neurons**—including the 15.2% of peripheral sensory afferents lacking a soma inside the EM volume—while preserving inter-hemispheric separation; and (iii) few open frameworks unite structural connectomics (synaptic matrices, PageRank bottlenecks, E/I polarity), statistically replicated whole-brain virtual neurophysiology (`n = 10` with confidence intervals and parameter/timestep sensitivity), and causal in silico ablations under a single anatomical taxonomy.

Here, we present the **Whole-Brain Functional Atlas and Causal Virtual Neurophysiology Suite for FlyWire FAFB v783**. We organize 100% of the *Drosophila* brain into **8 Macro-Lobes** and **29 Functional Sub-Regions**, reconstruct and quantitatively benchmark its 3D volumetric geometry against standard anatomical templates, characterize its directed graph topology and neurotransmitter architecture, and validate its ethological sensorimotor circuits through `n = 10` whole-brain LIF simulations, parameter sensitivity sweeps, and targeted in silico synaptic ablations—culminating in a comparative functional analogy framework with the human brain and a complete region-by-region reference atlas of all 29 sub-regions.

---

## 2. Materials and Methods

### 2.1 FlyWire FAFB v783 Empirical Dataset

All anatomical, topological, and physiological analyses are derived directly from the public **FlyWire FAFB v783** release (`flywire_neuron_annotations.tsv`, `Connectivity_783.parquet`, and `Completeness_783.csv`; Dorkenwald et al., 2024; Schlegel et al., 2024). The complete dataset comprises:

- **Annotated neurons:** `139,248` (`0` unassigned neurons in our parcellation; `138,625` matched in `Completeness_783.csv`).
- **Hemispheric laterality:** `69,956` left (`50.24%`), `69,088` right (`49.62%`), `174` center/midline (`0.12%`), and `30` unassigned laterality (`0.02%`).
- **Raw synaptic graph:** `15,091,983` directed neuron-to-neuron edges and `54,492,922` chemical synapses.
- **Region-mapped synaptic graph:** `15,090,883` edges (`99.993%`) and `54,490,417` synapses (`99.995%`) map between the 139,248 annotated neurons, leaving only `1,100` edges (`2,505` synapses, `0.005%`) referencing unannotated identifiers.
- **Global degree distribution:** Mean in-degree and out-degree of `108.374` synaptic partners per neuron (median in-degree = `69.0`; median out-degree = `79.0`; maximum in-degree = `10,356`; maximum out-degree = `9,783`; mean `3.6108` synapses per directed edge).

### 2.2 Spatial Coordinate System (`pos_xyz` vs. `soma_xyz`) and Dorsal-Up Transform

Raw FAFB v783 EM coordinates have anisotropic voxel dimensions of **`4 × 4 × 40 nm`** (`[0.004, 0.004, 0.04] µm/voxel`). Converted to micrometers, the full brain spans **`815.256 µm`** mediolaterally (X), **`391.528 µm`** dorsoventrally (Y), and **`278.080 µm`** anteroposteriorly (Z), centered on raw origin `[495.252, 247.124, 139.680] µm`.

A critical methodological choice was adopting intra-neuropil representative points (**`pos_xyz`**) rather than cell-body coordinates (`soma_xyz`):

1. **Complete coverage:** `pos_xyz` is available for **100% of all 139,248 neurons**, whereas `soma_xyz` is absent for **`21,144` neurons (`15.2%`)**—predominantly peripheral sensory afferents whose somata reside in the compound eyes, antennae, proboscis, or ventral nerve cord outside the EM block.
2. **Neuropil fidelity:** In insects, neuronal somata occupy an outer cortical rind (*cell-body rind*) displaced from the synaptic neuropil where computation occurs. Empirically, the median Euclidean offset between `pos_xyz` and `soma_xyz` in FlyWire v783 is **`25.33 µm`**. Using `pos_xyz` preserves the true geometry of synaptic compartments.

For canonical anatomical visualization (**Dorsal-Up**, with +Y pointing dorsally and anterior facing +Z), we applied a rigid 180° rotation about the X-axis:

$$\mathbf{p}_{\text{3D}} = (x_{\mu\text{m}}, -y_{\mu\text{m}}, -z_{\mu\text{m}})$$

yielding a global brain centroid of `[27.309, -11.068, -25.769] µm` in viewer space.

### 2.3 Two-Level Hierarchical Parcellation (8 Macro-Lobes and 29 Sub-Regions)

We implemented a deterministic hierarchical classifier operating over official FlyWire ontological annotations (`super_class`, `cell_class`, `cell_sub_class`, `cell_type`, and `top_nt`; Schlegel et al., 2024; Ito et al., 2014) to partition the brain into two nested levels:

- **Level 1 (8 Macro-Lobes):** `optic_lobe`, `visual_pathways`, `mushroom_body`, `central_complex`, `olfactory_chemosensory`, `mechanosensory_multimodal`, `central_protocerebrum`, and `motor_output_endocrine`.
- **Level 2 (29 Sub-Regions):** Functional subdivisions within each macro-lobe (e.g., separating the Optic Lobe into 6 retinotopic/motion layers, the Mushroom Body into Kenyon Cells, MBONs, and DAN/MBINs, the Central Complex into Columnar/Compass, Ring/Tangential, and Anterior Visual TuBu pathways, and the Central Protocerebrum into Superior, Ventrolateral, Inferior/Posterior, and Subesophageal Zone).

The parcellation is strictly disjoint and exhaustive (**139,248 / 139,248 neurons assigned**, `0` orphans).

### 2.4 3D Volumetric Reconstruction and Quantitative Template Validation Protocol

To generate anatomically faithful 3D envelopes without spurious inter-hemispheric bridges (a common artifact of global convex hulls), each sub-region was split by laterality (`left`, `right`, `center`) prior to spatial density voxelization. We extracted closed surfaces using a pure-NumPy **3D Surface Nets** algorithm followed by non-shrinking **Taubin** ($\lambda/\mu$) mesh smoothing, producing **`58` closed sub-meshes** totaling **`39,263` vertices**, **`78,268` triangles**, and a combined volume of **`77,604,241 µm³`** (**77.60 M µm³** = `0.0776 mm³`).

To benchmark volumetric accuracy objectively, we implemented a quantitative 3D validation protocol (`flywire_v783_geometry_validation.json`) on an isotropic **`8.0 µm` voxel grid** (shape `[128 × 60 × 48]`, origin `[-469.408, -234.672, -179.681] µm`) comparing our reconstructed brain against three reference anatomical templates:

1. **`FLYWIRE_whole_brain.ply`** (full FAFB/FlyWire brain neuropil envelope, including optic lobes),
2. **`FLYWIRE.ply`** (FlyWire central brain template excluding optic lobes), and
3. **`JRC2018F.ply`** (Janelia Research Campus 2018 female adult template; Bogovic et al., 2020), evaluated under both rigid alignment and isotropic scaling (`1.6619×`) to account for known EM-vs.-confocal tissue shrinkage differences.

For each comparison we computed the 3D **Dice Similarity Coefficient (DSC)**, **Intersection-over-Union (IoU / Jaccard index)**, **95th-percentile Hausdorff Distance (HD95, µm)**, **Mean Symmetric Surface Distance (MSSD, µm)**, and **volume ratio**. In addition, we quantified **neuron enclosure** (percentage of all 139,248 `pos_xyz` coordinates falling strictly inside or within 1 voxel = 8 µm of our meshes) and **bilateral volume symmetry** across all 27 paired left/right sub-regions.

### 2.5 Graph-Theoretic Metrics and *Drosophila* Neurotransmitter Polarity

On the synapse-weighted directed connectome graph, we computed:

- **Aggregated neuronal PageRank (`pagerank_neuron_sum`):** Sum of individual neuron PageRank centralities within each sub-region, quantifying **convergence enrichment** ($\text{PR\%} / \text{N\%}$).
- **Hub Score (`hub_score`):** Normalized diffusion/authority centrality (maximum = `1.000` in `ol_medulla_lobula`).
- **Inter-regional tracts (`top_tracts`):** The 120 largest directed synaptic bundles between sub-region pairs, recording synapse counts, edge counts, centroid-to-centroid Euclidean distance, and net signed weight.
- ***Drosophila*-specific E/I polarity:** Unlike mammalian cortex, in the *Drosophila* central brain **acetylcholine (ACh)** is the primary fast excitatory neurotransmitter (`+1`), whereas both **GABA** and **glutamate** (acting via glutamate-gated chloride channels, **GluClα**) are predominantly inhibitory (`-1`); **dopamine (DA)**, **serotonin (5-HT)**, and **octopamine (OA)** act as neuromodulators.

> **Methodological Note on EM CNN Neurotransmitter Predictions:** The 6-class electron microscopy convolutional neural network classifier in FlyWire v783 (Eckstein et al., 2024) has two well-established biological caveats when interpreting raw metadata: (1) retinal photoreceptors (`ol_visual_sensory`, R1–R8) are biologically **histaminergic**, but because histamine is not among the 6 trained classes, they are labeled predominantly as ACh/Glutamate in raw tables; (2) Mushroom Body Kenyon Cells (`mb_kenyon_cells`) are biologically **cholinergic (ACh)**, yet their densely intertwined terminals with dopaminergic boutons in the Mushroom Body lobes cause the raw EM CNN to classify `99.9%` of Kenyon Cells as `dopamine`. Accordingly, the physiological LIF simulation (Shiu et al., 2024) applies a curated biological override assigning excitatory (`+1`) polarity to Kenyon Cells.

### 2.6 Whole-Brain LIF Neurophysiology, Parameter Sensitivity, and Causal Ablation Protocol

Whole-brain dynamical simulations implemented the exact Leaky Integrate-and-Fire (LIF) ordinary differential equations of Shiu et al. (2024, *Nature*) across **`138,639` simulated neurons** and **`15,091,983` directed synaptic edges**:

$$\tau_{\text{mbr}} \frac{dV_i}{dt} = (V_{\text{rest}} - V_i) + g_i(t)$$

$$\tau_{\text{syn}} \frac{dg_i}{dt} = -g_i(t) + \sum_{j} W_{ij}\, \delta\!\left(t - t_j^{\text{spike}} - t_{\text{dly}}\right)$$

Biophysical parameters matched Shiu et al. (2024): resting potential $V_{\text{rest}} = -52.0\text{ mV}$, reset potential $V_{\text{reset}} = -52.0\text{ mV}$, firing threshold $V_{\text{thresh}} = -45.0\text{ mV}$, membrane time constant $\tau_{\text{mbr}} = 20.0\text{ ms}$, synaptic decay constant $\tau_{\text{syn}} = 5.0\text{ ms}$, absolute refractory period $t_{\text{rfc}} = 2.2\text{ ms}$, synaptic/axonal delay $t_{\text{dly}} = 1.8\text{ ms}$, nominal unit synaptic weight $w_{\text{syn}} = 0.275\text{ mV/synapse}$ (signed by E/I polarity), and Poisson input gain $f_{\text{poi}} = 250.0$.

- **Statistical replication (`n = 10`):** Every ethological scenario and virtual lesion was integrated at **`dt = 0.2 ms`** for **`500.0 ms`** (binned at `2.0 ms`) across **`n = 10` independent stochastic seeds** (`[101, 102, ..., 110]`). Regional firing rates, canonical marker rates, and causal reductions are reported as **mean ± two-tailed Student-*t* 95% CI** ($\text{df} = n - 1 = 9$, $\alpha = 0.05$). Total wall-clock execution time for the full suite (including sensitivity sweeps) was **`805.65 s`**.
- **Parameter sensitivity & numerical convergence (`n = 5`):** Across five core scenarios (`sugar_feeding_per`, `bitter_co_stimulation`, `visual_looming_escape`, `olfactory_food_attraction`, `antennal_grooming`; seeds `[101–105]`), we evaluated (i) **synaptic weight sensitivity** at `w_syn = 0.220 mV (-20%)`, `0.275 mV (nominal)`, and `0.330 mV (+20%)`, and (ii) **numerical timestep convergence** comparing `dt = 0.1 ms` against `dt = 0.2 ms` via 29-region Pearson $r$, Mean Absolute Error (MAE, Hz), and canonical marker agreement.
- **Causal in silico ablation (`virtual_lesions_ablation`):** To test causal necessity rather than correlation, we simulated targeted optogenetic silencing by zeroing all efferent synaptic weights ($W_{\text{out}} = 0\text{ mV}$) exiting a specific sub-region while re-applying the exact sensory stimulation protocol of the intact scenario across all `n = 10` seeds.

### 2.7 Software Reproducibility and AI-Assisted Engineering Transparency Statement

All connectome parcellation, Surface Nets reconstruction, template validation, LIF simulation, figure generation, and PDF compilation pipelines are implemented as deterministic, self-contained Python scripts (`BrainAtlas/`) operating exclusively on pure NumPy and Pillow with zero proprietary dependencies, paired with an interactive WebGL explorer (`BrainAtlasViewer/`). In the interest of open scientific transparency, we disclose that portions of software engineering, code refactoring, and manuscript formatting were assisted by large language model tooling under the direct supervision of the lead researcher, who independently designed the scientific methodology, executed all simulations and template benchmarks, and programmatically verified every numerical table, figure, and statistical claim against the empirical JSON outputs.

---

## 3. Results

### 3.1 Whole-Brain Volumetric Architecture and Hierarchical Parcellation

The 3D reconstruction and lossless parcellation reveal a stark dissociation between neuronal count density and neuropil volume across the eight macro-lobes (**Figure 1** and **Table 1**). Numerically, the *Drosophila* brain is overwhelmingly visual: the **Optic Lobe** contains **88,938 neurons (`63.87%` of the entire brain)** packed into **`24.75 M µm³`** (`31.89%` of reconstructed volume). By contrast, the **Central Protocerebrum & SEZ** houses only **15.07%** of neurons (**20,989** cells) yet occupies **`17.85 M µm³`** (`23.00%` of brain volume), reflecting expansive dendritic and axonal arbors dedicated to multimodal integration. Most dramatically, **Motor, Descending & Endocrine Output** comprises just **`1.07%` of neurons (`1,493` cells)** while spanning **`7.65 M µm³`** (`9.86%` of total volume), driven by the wide-field integrative arbors of descending command neurons (`out_descending`).

![Figure 1 — 3D Anatomical Atlas and Hierarchical Parcellation of the FlyWire v783 Connectome](figures/fig1_whole_brain_anatomical_atlas.png)

**Figure 1.** *3D Anatomical Atlas and Hierarchical Parcellation of the FlyWire FAFB v783 Connectome.* Orthogonal projections of 17,999 sampled neurons in Dorsal-Up coordinates (**A**: Anterior–Posterior coronal plane X–Y; **B**: Dorsal–Ventral horizontal plane X–Z; **C**: Lateral sagittal plane Z–Y; scale bars = 100 µm; L = Left, R = Right, D = Dorsal, V = Ventral, A = Anterior, P = Posterior) colored by Macro-Lobe. **D**: Neuron counts (% of whole brain), reconstructed 3D mesh volumes (M µm³), and human functional analogies across all 8 Macro-Lobes.

**Table 1. Quantitative Summary of the 8 Macro-Lobes of the Adult *Drosophila melanogaster* Brain (FlyWire FAFB v783).**

| Macro-Lobe (`id`) | Sub-Regions | Neurons | % Brain | 3D Volume (M µm³) | Internal Synapses | Incoming Synapses | Outgoing Synapses | E/I Ratio (Neurons) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Optic Lobe** (`optic_lobe`) | 6 | 88,938 | 63.87% | 24.75 | 20,593,266 | 1,789,647 | 4,521,328 | 1.95 |
| **Central Protocerebrum & SEZ** (`central_protocerebrum`) | 4 | 20,989 | 15.07% | 17.85 | 11,898,219 | 4,718,604 | 3,300,263 | 1.22 |
| **Visual Projection Pathways** (`visual_pathways`) | 3 | 8,562 | 6.15% | 13.34 | 1,266,071 | 5,254,020 | 4,051,339 | 4.60 |
| **Mushroom Body** (`mushroom_body`) | 3 | 5,608 | 4.03% | 4.07 | 1,216,234 | 559,150 | 201,394 | 1.17\* |
| **Olfactory & Chemosensory** (`olfactory_chemosensory`) | 4 | 5,554 | 3.99% | 6.11 | 2,186,739 | 553,470 | 1,412,267 | 2.32 |
| **Mechanosensory & Ascending** (`mechanosensory_multimodal`) | 3 | 5,079 | 3.65% | 1.09 | 135,553 | 229,261 | 1,474,006 | 5.36 |
| **Central Complex** (`central_complex`) | 3 | 3,025 | 2.17% | 2.75 | 1,381,890 | 225,970 | 105,637 | 1.90 |
| **Motor & Endocrine Output** (`motor_output_endocrine`) | 3 | 1,493 | 1.07% | 7.65 | 302,325 | 2,179,998 | 443,886 | 2.76 |
| **GLOBAL TOTAL** | **29** | **139,248** | **100.00%** | **77.60** | **38,980,297†** | — | — | **1.96** |

*\*Raw neuronal E/I ratio in the Mushroom Body reflects 56 ACh vs. 48 (Glu+GABA) MBON/MBIN neurons because the 5,177 biologically cholinergic Kenyon Cells are labeled as DA by the raw EM CNN (Section 2.5). †Sum of internal synapses at the 8-Macro-Lobe level (`38,980,297`); at the finer 29-Sub-Region level, `18,187,710` (`33.38%`) are intra-regional and `36,302,707` (`66.62%`) are inter-regional.*

---

### 3.2 Connectome Topology, Hubs, and Neurotransmitter Architecture

The **29 × 29** region-to-region synaptic connectivity matrix (**Figure 2A**) demonstrates a simultaneously **modular** architecture—dense diagonal blocks corresponding to the Optic Lobe, Mushroom Body, Central Complex, Olfactory System, and Central Protocerebrum—and **extensive long-range integration**, with **`36,302,707` inter-regional synapses (`66.62%`)** versus **`18,187,710` intra-regional synapses (`33.38%`)**.

Global neurotransmitter composition (**Figure 2B**) spans:
- **Acetylcholine (ACh, excitatory `+1`):** `86,193` neurons (**61.90%**)
- **Glutamate (Glu, inhibitory `-1` via GluClα):** `24,875` neurons (**17.86%**)
- **GABA (inhibitory `-1`):** `19,171` neurons (**13.77%**)
- **Dopamine (DA, modulatory):** `5,909` neurons (**4.24%**)
- **Serotonin (5-HT, modulatory):** `2,282` neurons (**1.64%**)
- **Octopamine (OA, modulatory):** `216` neurons (**0.16%**)
- **Unknown:** `602` neurons (**0.43%**)

Across mapped synapses, **`32,493,759` excitatory synapses** balance **`21,996,658` inhibitory synapses**, yielding a global synaptic **E/I ratio = 1.4772** (net signed weight = `+10,497,101` synapses). E/I balance varies sharply by computational role: feedforward sensory projection streams are overwhelmingly excitatory—e.g., `vp_lobula_columnar` (**E/I = 8.48**, `91.2%` ACh), `cx_columnar_compass` (**E/I = 54.59**), and `olf_sensory_receptors` (**E/I = 2,584.44**)—whereas contrast-filtering, gain-control, top-down feedback, and competitive decision circuits are inhibition-dominated, including `ol_medulla_intrinsic` (**E/I = 0.44**, `37.2%` GABA + `35.3%` Glu), `cx_ring_tangential` (**E/I = 0.47**), `vc_visual_centrifugal` (**E/I = 0.79**, `56.7%` GABA), and `cb_gnathal_sez` (**E/I = 0.87**).

Neuronal **PageRank** analysis (**Figure 2C**) highlights three structural hubs:
1. **`ol_medulla_lobula`:** Largest absolute PageRank mass (**13.46%**) and highest Hub Score (**1.000**), reflecting its massive retinotopic population (`28,815` neurons; `20.69%` of brain; PR/N = `0.7×`).
2. **`cb_ventrolateral_protocerebrum` (VLP/AVLP/PVLP/WED/LAL):** Second-largest PageRank mass (**13.10%**) with only `4.77%` of neurons (`6,641` cells; **2.7×** enrichment), serving as the central brain's premier multimodal association hub.
3. **`out_descending` (Descending Neurons — executive bottleneck):** Just **`1,303` neurons (`0.94%` of the brain)** capture **`6.76%` of total PageRank mass**, a **`7.2×` convergence enrichment**—the sharpest information bottleneck in the connectome, receiving `1,960,159` incoming synapses to compress whole-brain state into motor commands to the ventral nerve cord (VNC).

![Figure 2 — 29×29 Synaptic Connectivity Matrix, Neurotransmitter Architecture & Topological Hubs](figures/fig2_connectome_matrix_and_nt.png)

**Figure 2.** *Whole-Brain Synaptic Connectivity, Neurotransmitter Architecture, and Topological Hubs.* **A**: `29 × 29` region-to-region synaptic matrix ($\log_{10}(\text{synapses} + 1)$) grouped by Macro-Lobe. **B**: Neurotransmitter distributions by Macro-Lobe (asterisk denotes biologically cholinergic Kenyon Cells despite raw EM CNN DA labeling). **C**: Top 10 sub-regions by PageRank mass vs. neuron fraction, highlighting the **7.2×** executive bottleneck in `out_descending`.

**Table 2. Top 10 Inter-Regional Synaptic Tracts in the FlyWire FAFB v783 Connectome.**

| # | Source Sub-Region | Target Sub-Region | Synapses | Edges | Excitatory | Inhibitory | Net Signed Weight | Distance (µm) |
| :-: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `ol_medulla_intrinsic` | `ol_medulla_lobula` | 2,808,132 | 970,168 | 524,198 | 2,283,934 | -1,759,736 | 10.37 |
| 2 | `ol_medulla_lobula` | `ol_medulla_intrinsic` | 2,169,411 | 659,019 | 1,762,210 | 407,201 | +1,355,009 | 10.37 |
| 3 | `ol_medulla_lobula` | `ol_lobula_complex` | 1,799,844 | 533,468 | 1,395,744 | 404,100 | +991,644 | 35.55 |
| 4 | `ol_medulla_lobula` | `vp_lobula_columnar` | 1,778,466 | 604,724 | 1,395,146 | 383,320 | +1,011,826 | 40.28 |
| 5 | `vp_lobula_columnar` | `cb_ventrolateral_protocerebrum` | 1,124,024 | 197,993 | 1,054,183 | 69,841 | +984,342 | 60.38 |
| 6 | `ol_lamina` | `ol_medulla_lobula` | 1,037,521 | 168,305 | 788,835 | 248,686 | +540,149 | 16.68 |
| 7 | `ol_lamina` | `ol_medulla_intrinsic` | 933,107 | 166,269 | 675,616 | 257,491 | +418,125 | 10.94 |
| 8 | `ol_lobula_complex` | `vp_lobula_columnar` | 809,935 | 241,872 | 262,758 | 547,177 | -284,419 | 47.78 |
| 9 | `cb_gnathal_sez` | `cb_ventrolateral_protocerebrum` | 787,418 | 160,855 | 516,997 | 270,421 | +246,576 | 101.84 |
| 10 | `ol_lobula_complex` | `ol_medulla_lobula` | 673,780 | 313,040 | 224,304 | 449,476 | -225,172 | 35.55 |

Tract #5 (`vp_lobula_columnar → cb_ventrolateral_protocerebrum`, **1,124,024 synapses**, `93.8%` excitatory, `60.38 µm`) forms the principal anatomical bridge from the Optic Lobe to the Central Brain—the direct target of our Virtual Lesion A (Section 3.6)—while tract #13 (`cb_gnathal_sez → out_descending`, **561,031 synapses**) couples the Subesophageal Zone to descending motor command pathways.

---

### 3.3 Quantitative 3D Volumetric Validation

To verify that our pure-NumPy Surface Nets + Taubin meshes accurately capture *Drosophila* neuroanatomy rather than merely forming decorative envelopes, we benchmarked the reconstructed 3D brain against standard reference templates on an 8 µm voxel grid (**Figure 5C** and **Table 3**).

**Table 3. Quantitative 3D Volumetric Validation Against Reference Anatomical Templates (8.0 µm Voxel Grid).**

| Template Comparison | 3D Dice (DSC) | 3D IoU (Jaccard) | HD95 (µm) | Mean Sym. Surf. Dist. (µm) | Rec. Volume (M µm³) | Ref. Volume (M µm³) | Volume Ratio |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **Whole Brain vs. `FLYWIRE_whole_brain.ply`** | **0.8875** | **0.7977** | **32.00** | **11.35** | 36.03 | 31.97 | 1.127 |
| **Central Brain vs. `FLYWIRE.ply`** | **0.7160** | **0.5577** | **40.79** | **21.25** | 28.75 | 20.33 | 1.415 |
| **Whole Brain vs. `JRC2018F.ply` (Isotropic 1.6619×)** | **0.7201** | **0.5627** | **57.13** | **23.38** | 36.03 | 42.61 | 0.846 |
| Central Brain vs. `JRC2018F.ply` (Rigid) | 0.4922 | 0.3264 | 75.51 | 36.30 | 28.75 | 10.19 | 2.823 |
| Whole Brain vs. `JRC2018F.ply` (Rigid) | 0.4231 | 0.2683 | 94.99 | 46.70 | 36.03 | 10.20 | 3.533 |

Against the native **`FLYWIRE_whole_brain.ply`** reference, our reconstructed union mesh achieved high volumetric fidelity: **Dice = `0.8875`**, **IoU = `0.7977`**, **HD95 = `32.00 µm`** (4 voxels), and **mean symmetric surface distance = `11.35 µm`** (1.4 voxels). Against **`FLYWIRE.ply`** (central brain) and isotropically scaled **`JRC2018F.ply`** (`1.6619×`, correcting for the expected ~3.5× confocal-vs.-EM volume scaling difference seen in rigid alignment), Dice scores reached **`0.7160`** and **`0.7201`**, respectively.

Across all 139,248 neurons, **`128,148` (`92.03%`)** fall strictly inside the reconstructed meshes and **`133,677` (`96.0%`)** lie within 1 voxel (`8 µm`), ranging from `88.75%` (`out_endocrine`) to `99.44%` (`ol_medulla_intrinsic`) and `100.0%` (`sens_ascending_body`). Across the **27 bilaterally paired sub-regions**, the mean **bilateral volume symmetry index** reached **`0.9317`** (median volume asymmetry = `8.26%`, with central hubs such as `cb_gnathal_sez` at `0.9999` and `cb_inferior_posterior_central` at `0.9992`), confirming anatomical consistency across hemispheres.

---

### 3.4 Whole-Brain Virtual Neurophysiology Across 7 Ethological Scenarios (`n = 10`)

The whole-brain LIF model (`138,639` neurons, `15.09 M` edges, `n = 10` seeds `[101–110]`) exhibited selective, reproducible circuit recruitment across 7 distinct ethological scenarios (**Figure 3** and **Table 4**) without runaway global excitation.

![Figure 3 — Whole-Brain Virtual Neurophysiology Across 7 Ethological Scenarios](figures/fig3_virtual_neurophysiology_heatmaps.png)

**Figure 3.** *Whole-Brain Virtual Neurophysiology (`138,639` LIF Neurons, `n = 10` Trials).* **A**: `29 × 7` regional mean firing rate heatmap ($\log_{10}(\text{Hz} + 1)$); black borders and asterisks denote stimulated regions. **B**: Temporal propagation cascades (onset latency in ms and regional mean rate in Hz) across four core sensorimotor circuits. **C**: Canonical marker firing rates (mean ± Student-*t* 95% CI, `n = 10`).

**Table 4. Quantitative Summary of the 7 Ethological Scenarios in the Whole-Brain LIF Network (`500 ms`, Mean ± 95% CI, `n = 10` Seeds).**

| Scenario (`id`) | Stimulated Neurons (Rate) | Total Spikes (Mean ± 95% CI) | Active Neurons | Key Downstream Regions (Mean ± 95% CI; Onset) | Canonical Markers (Mean ± 95% CI) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **1. Spontaneous Baseline** (`baseline_spontaneous`) | 847 (5% afferents, 5 Hz sub-threshold) | 22,718.9 ± 51,010.9 | 1,152.6 | `olf_antennal_lobe` (8.24 ± 18.63 Hz; 224 ms), `mb_output_neurons` (8.05 ± 18.20 Hz; 236 ms), `olf_lateral_horn` (3.88 ± 8.78 Hz; 228 ms) | All motor markers = **`0.0 Hz`** |
| **2. Sugar Feeding (PER)** (`sugar_feeding_per`) | 29 bilateral `LB3` GRNs (180 Hz) | 10,945.6 ± 173.1 | 420.9 | `out_motor` (19.53 ± 0.61 Hz; 16 ms), `cb_gnathal_sez` (2.74 ± 0.06 Hz; 6 ms), `out_descending` (1.54 ± 0.04 Hz; 10 ms) | **`MN9` = 99.2 ± 3.6 Hz** (`CB0700` 230.6 Hz; `MNx01` 201.6 Hz) |
| **3. Bitter Avoidance** (`bitter_avoidance`) | 20 `LB1a–d` GRNs (150 Hz) | 2,310.5 ± 46.2 | 70.1 | `cb_gnathal_sez` (0.31 ± 0.01 Hz; 6 ms), `out_endocrine` (0.12 ± 0.02 Hz; 70 ms), `out_descending` (0.06 ± 0.003 Hz; 24 ms) | `MN9` = **0.0 Hz**; Sugar+Bitter: **`MN9` = 12.8 ± 6.0 Hz (-87.10% ± 6.23%)** |
| **4. Visual Looming Escape** (`visual_looming_escape`) | 10,720 right-eye (`R1-8`, `L1/2/4`, `T4/5`, 150 Hz) | 895,840.8 ± 1,178.9 | 16,758.5 | `ol_lobula_complex` (3.00 ± 0.01 Hz; 2 ms), `vc_visual_centrifugal` (2.79 ± 0.10 Hz; 2 ms), `out_descending` (2.62 ± 0.10 Hz; 6 ms), `vp_lobula_columnar` (1.33 ± 0.01 Hz; 2 ms) | **`DNp01` max = 42.0 ± 4.6 Hz** (mean 30.4 ± 3.3 Hz); **`LPLC2` = 4.86 ± 0.13 Hz** (59.0 ± 2.3 active) |
| **5. Olfactory Food Attraction** (`olfactory_food_attraction`) | 365 attractive ORNs (`DM1/2/4`, `VA2`, `VM2/5d`, `DP1m`, 150 Hz) | 460,503.8 ± 204.2 | 10,534.6 | `olf_antennal_lobe` (153.94 ± 0.07 Hz; 4 ms), `mb_output_neurons` (153.84 ± 0.09 Hz; 16 ms), `olf_lateral_horn` (73.54 ± 0.05 Hz; 6 ms), `mb_kenyon_cells` (67.13 ± 0.04 Hz; 12 ms), `mb_dopaminergic_modulatory` (64.52 ± 0.05 Hz; 14 ms), `cb_superior_protocerebrum` (9.50 ± 0.01 Hz; 8 ms) | Canonical dual cascade `AL → LH` (innate) + `AL → KC → MBON` (associative) |
| **6. Antennal Grooming** (`antennal_grooming`) | 145 JONs (`JON-CE/F/D_m`, 180 Hz) | 17,775.8 ± 110.6 | 534.2 | `out_descending` (1.29 ± 0.04 Hz; 4 ms), `cb_gnathal_sez` (1.18 ± 0.02 Hz; 6 ms), `out_motor` (0.92 ± 0.04 Hz; 6 ms) | **`aBN1` = 51.0 ± 3.5 Hz**; **`aDN1` = 21.8 ± 2.2 Hz**; **`aDN2` = 21.8 ± 2.2 Hz** |
| **7. Auditory & Wind Navigation** (`auditory_wind_navigation`) | 844 JONs (`JO-A/B` auditory + `JO-C/D/E` wind, 150 Hz) | 73,976.7 ± 225.0 | 1,508.7 | `cb_gnathal_sez` (3.24 ± 0.02 Hz; 6 ms), `out_descending` (2.18 ± 0.05 Hz; 4 ms), `vc_visual_centrifugal` (0.54 ± 0.01 Hz; 10 ms), `cb_inferior_posterior_central` (0.37 ± 0.01 Hz; 4 ms), `cb_ventrolateral_protocerebrum` (0.26 ± 0.01 Hz; 6 ms) | **`aBN1` = 63.0 ± 1.8 Hz**; **`DNp01` max = 56.0 ± 1.7 Hz**; **`aDN2` = 28.0 ± 1.3 Hz**; **`aDN1` = 27.2 ± 1.7 Hz** |

**Mechanistic Circuit Cascades:**
- **Resting Stability (`baseline_spontaneous`):** Under weak sub-threshold tonic noise (5 Hz, 5 mV across 5% of sensory afferents), spontaneous activity occurs intermittently in the recurrent olfactory-associative axis (`olf_antennal_lobe` / `mb_output_neurons`, late onset `224–236 ms`, high inter-trial variance reflecting stochastic ignition in a subset of trials) while **every reflexive motor command neuron remains strictly silent (`0.0 Hz`)** across all 10 trials.
- **Feeding Reflex and Competitive Bitter Veto (`sugar_feeding_per` & `bitter_avoidance`):** Driving just 29 labellar sugar GRNs (`LB3`) recruits a remarkably sparse subnetwork (`420.9` active neurons = `0.30%` of the brain), activating `cb_gnathal_sez` at `6 ms`, `out_descending` at `10 ms`, and `out_motor` at `16 ms` (`19.53 ± 0.61 Hz`), driving proboscis motor neuron **`MN9` to `99.2 ± 3.6 Hz`**. Isolated bitter stimulation (`20` `LB1a–d` GRNs) recruits `cb_gnathal_sez` (`6 ms`) while leaving `MN9` at **`0.0 Hz`**; simultaneous sugar+bitter co-stimulation suppresses `MN9` by **`-87.10% ± 6.23%`** (down to **`12.8 ± 6.0 Hz`**), directly recapitulating competitive aversive gating in the SEZ (Shiu et al., 2024).
- **Ultrafast Visual Escape (`visual_looming_escape`):** Unilateral retinal/motion stimulation propagates within milliseconds: `ol_visual_sensory` (`0 ms`) → `ol_lobula_complex` (`2 ms`) & `vp_lobula_columnar` (`2 ms`, recruiting **`59.0 ± 2.3` active `LPLC2` neurons** at `4.86 ± 0.13 Hz`) → `out_descending` (`6 ms`), driving **Giant Fiber `DNp01` to `42.0 ± 4.6 Hz` max** (`30.4 ± 3.3 Hz` bilateral mean) alongside top-down `vc_visual_centrifugal` modulation (`2.79 ± 0.10 Hz`).
- **Parallel Innate vs. Associative Olfaction (`olfactory_food_attraction`):** Stimulating 365 food-attractive ORNs drives `olf_antennal_lobe` at `4 ms` (`153.94 ± 0.07 Hz`), bifurcating rapidly into the innate valence stream in **Lateral Horn** (`6 ms`, `73.54 ± 0.05 Hz`) and the associative memory stream in **Mushroom Body** (`mb_kenyon_cells` at `12 ms`, `67.13 ± 0.04 Hz` → `mb_dopaminergic_modulatory` at `14 ms`, `64.52 ± 0.05 Hz` → `mb_output_neurons` at `16 ms`, `153.84 ± 0.09 Hz`), converging onto `cb_superior_protocerebrum` (`8 ms`, `9.50 ± 0.01 Hz`) and `out_descending` (`6.15 Hz`).
- **Mechanosensory Grooming and Multimodal Startle (`antennal_grooming` & `auditory_wind_navigation`):** Selective grooming JON stimulation recruits the canonical grooming circuit (`aBN1` **51.0 ± 3.5 Hz**, `aDN1` **21.8 ± 2.2 Hz**, `aDN2` **21.8 ± 2.2 Hz**; `534.2` active neurons = `0.39%` of brain). Broad auditory/wind stimulation (`844` JONs) recruits both the antennal circuit (`aBN1` **63.0 ± 1.8 Hz**, `aDN2` **28.0 ± 1.3 Hz**) and `cb_ventrolateral_protocerebrum` (Wedge/AMMC, `6 ms`), `cb_inferior_posterior_central` (`4 ms`), and Giant Fiber **`DNp01` (`56.0 ± 1.7 Hz` max)**, reflecting multimodal mechanosensory-visual integration in emergency takeoff.

---

### 3.5 Parameter Sensitivity and Numerical Timestep Convergence

To establish that our physiological conclusions are neither brittle artifacts of exact synaptic weight tuning nor numerical discretization errors at `dt = 0.2 ms`, we conducted systematic parameter sensitivity and timestep-halving analyses across 5 core scenarios (`n = 5` seeds `[101–105]`; **Figure 5A–B** and **Table 5**).

![Figure 5 — Parameter Sensitivity, Numerical Timestep Convergence & 3D Volumetric Validation](figures/fig5_sensitivity_and_geometry_validation.png)

**Figure 5.** *Parameter Sensitivity, Numerical Convergence, and 3D Volumetric Validation.* **A**: Canonical marker firing rates (mean ± 95% CI, `n = 5`) across `w_syn = 0.220 mV (-20%)`, `0.275 mV (nominal)`, and `0.330 mV (+20%)`, with 29-region mean Pearson $r = 0.993$ (`-20%`) and $r = 0.981$ (`+20%`). **B**: Timestep convergence (`dt = 0.1 ms` vs. `0.2 ms`) across canonical markers with $y = x$ identity line and per-scenario 29-region Pearson $r$ (mean `0.9998`), MAE (`0.0585 Hz`), and max difference. **C**: 3D Volumetric Dice and IoU against `FLYWIRE_whole_brain.ply`, `FLYWIRE.ply`, and `JRC2018F.ply` (isotropic), plus neuron enclosure and bilateral symmetry KPIs.

**Table 5. Synaptic Weight Sensitivity (`w_syn ±20%`) and Timestep Convergence (`dt = 0.1` vs. `0.2 ms`) Across 5 Core Scenarios (`n = 5`).**

| Core Scenario | `w_syn -20%` (0.220 mV) 29-Reg $r$ | `w_syn +20%` (0.330 mV) 29-Reg $r$ | `dt = 0.1 vs. 0.2 ms` 29-Reg $r$ | `dt` MAE (Hz) | `dt` Max Δ (Hz) | Key Marker (`-20%` / `Nom.` / `+20%` Hz) |
| :--- | :---: | :---: | :---: | ---: | ---: | :--- |
| **Sugar Feeding (PER)** | 0.9868 | 0.9954 | 0.99962 | 0.0382 | 0.844 | `MN9`: 75.6 / 97.6 / 114.0 |
| **Sugar + Bitter Co-Stim.** | 0.9869 | 0.9895 | 0.99933 | 0.0393 | 0.891 | `MN9`: 3.2 / 13.2 / 20.4 |
| **Visual Looming Escape** | 0.9999 | 0.9321 | 1.00000 | 0.0126 | 0.091 | `DNp01` max: 29.6 / 42.0 / 28.4 |
| **Olfactory Attraction** | 0.9932 | 0.9978 | 0.99997 | 0.1989 | 2.293 | Dual `AL→LH/MB` preserved |
| **Antennal Grooming** | 0.9986 | 0.9908 | 1.00000 | 0.0034 | 0.049 | `aBN1`: 51.2 / 51.6 / 46.0 |
| **MEAN ACROSS 5 SCENARIOS** | **0.9931** | **0.9811** | **0.99978** | **0.0585** | — | **All qualitative motifs preserved** |

Perturbing `w_syn` by ±20% preserved regional activation profiles with high correlation (**mean `r = 0.9931`** at `-20%` and **`r = 0.9811`** at `+20%`). Importantly, bitter suppression of `MN9` persisted strongly across the entire weight range (`75.6 → 3.2 Hz` at `-20%`, `97.6 → 13.2 Hz` at nominal, and `114.0 → 20.4 Hz` at `+20%`). Halving the integration timestep from `dt = 0.2 ms` to `dt = 0.1 ms` confirmed tight numerical convergence across all 29 regions (**mean `r = 0.99978`**, minimum `r = 0.99933`, **mean `MAE = 0.0585 Hz`**), validating `dt = 0.2 ms` for full-scale `n = 10` simulations.

---

### 3.6 Causal Validation via In Silico Synaptic Ablations (`n = 10`)

Correlational firing during intact stimulation cannot by itself prove causal necessity. We therefore performed three targeted in silico ablations ($W_{\text{out}} = 0\text{ mV}$) in `virtual_lesions_ablation` (**Figure 4** and **Table 6**).

![Figure 4 — Causal Validation via In Silico Synaptic Ablations and Competitive Gustatory Suppression](figures/fig4_causal_virtual_lesions.png)

**Figure 4.** *Causal Validation via In Silico Synaptic Ablations (Lesions A–C) and Competitive Gustatory Suppression (`n = 10`, Mean ± 95% CI).* **A**: Silencing `vp_lobula_columnar` abolishes `DNp01` (`-100.0%`). **B**: Silencing `olf_antennal_lobe` abolishes `mb_output_neurons` and `mb_kenyon_cells` (`-100.0%`) and reduces `olf_lateral_horn` by `-99.98%`. **C**: Silencing `cb_gnathal_sez` abolishes `MN9` and `out_motor` (`-100.0%`). **D**: Simultaneous sugar+bitter co-stimulation suppresses `MN9` by `-87.10% ± 6.23%` (`99.2 → 12.8 Hz`).

**Table 6. Causal Dissociations Across the 3 In Silico Synaptic Ablations (`n = 10`, Mean ± 95% CI).**

| Virtual Lesion | Silenced Region (Neurons) | Base Scenario | Downstream Target | Pre-Lesion (Hz) | Post-Lesion (Hz) | Causal Reduction (% ± 95% CI) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **Lesion A** | `vp_lobula_columnar` (5,509) | Visual Looming | **★ `DNp01` (Giant Fiber max)** | **42.00 ± 4.57** | **0.00 ± 0.00** | **-100.00% ± 0.00%** |
| | | | **★ `DNp01` (Giant Fiber mean)** | **30.40 ± 3.31** | **0.00 ± 0.00** | **-100.00% ± 0.00%** |
| | | | `cb_ventrolateral_protocerebrum` | 0.516 ± 0.026 | 0.117 ± 0.014 | **-77.28% ± 2.13%** |
| | | | `cb_superior_protocerebrum` | 0.016 ± 0.001 | 0.004 ± 0.001 | **-75.16% ± 2.27%** |
| | | | `out_descending` | 2.624 ± 0.099 | 1.419 ± 0.037 | **-45.92% ± 1.81%** |
| | | | `cb_inferior_posterior_central` | 0.968 ± 0.045 | 0.524 ± 0.020 | **-45.91% ± 2.42%** |
| **Lesion B** | `olf_antennal_lobe` (1,154) | Olfactory Attraction | `mb_kenyon_cells` | 67.13 ± 0.04 | 0.00 ± 0.00 | **-100.00% ± 0.00%** |
| | | | `mb_output_neurons` | 153.84 ± 0.09 | 0.00 ± 0.00 | **-100.00% ± 0.00%** |
| | | | `olf_lateral_horn` | 73.54 ± 0.05 | 0.013 ± 0.0004 | **-99.98% ± 0.00%** |
| | | | `cb_superior_protocerebrum` | 9.50 ± 0.01 | 0.012 ± 0.0001 | **-99.88% ± 0.00%** |
| **Lesion C** | `cb_gnathal_sez` (4,228) | Sugar (PER) | **★ `MN9` (Proboscis Motor)** | **99.20 ± 3.64** | **0.00 ± 0.00** | **-100.00% ± 0.00%** |
| | | | `out_motor` | 19.53 ± 0.61 | 0.00 ± 0.00 | **-100.00% ± 0.00%** |
| | | | `out_descending` | 1.544 ± 0.039 | 0.307 ± 0.004 | **-80.10% ± 0.57%** |

These ablations establish three unambiguous causal proofs:
1. **Lesion A (`vp_lobula_columnar`):** Even though parallel visual pathways (such as `vp_medulla_anterior_optic`) remain intact and sustain `54.08%` of total `out_descending` firing, silencing lobula columnar neurons reduces Ventrolateral Protocerebrum activity by **`-77.28% ± 2.13%`** and **completely abolishes Giant Fiber `DNp01` firing (`-100.0%`)**, proving that `vp_lobula_columnar` is the obligatory causal bridge for visual looming escape.
2. **Lesion B (`olf_antennal_lobe`):** Silencing just `1,154` Antennal Lobe neurons blocks virtually all olfactory propagation (`-99.88%` to `-100.0%`) into both the associative memory stream (`mb_kenyon_cells`, `mb_output_neurons`: **`-100.0%`**) and the innate valence stream (`olf_lateral_horn`: **`-99.98%`**), confirming the Antennal Lobe as the obligatory first-order olfactory relay.
3. **Lesion C (`cb_gnathal_sez`):** Although sugar GRNs enter the ventral brain directly, silencing SEZ interneurons (`4,228` neurons) **completely abolishes cranial motor output (`out_motor` and `MN9`: `-100.0%`)** and cuts `out_descending` firing by **`-80.10% ± 0.57%`**, demonstrating that PER is not a monosynaptic reflex but causally requires the SEZ integrative hub—the same inhibitory-rich hub that mediates **`-87.10% ± 6.23%`** bitter suppression.

---

## 4. Discussion

### 4.1 Comparative Neuroanatomy: Functional Analogy (*Drosophila* ↔ Human Brain)

Arthropods and vertebrates diverged over 550 million years ago; accordingly, the correspondences summarized in **Table 7** represent **convergent evolution and functional analogy**, **not** developmental or evolutionary homology. Nevertheless, physical and informational constraints—retinotopic visual decomposition, sparse associative pattern separation, continuous ring-attractor heading estimation, parallel innate vs. learned valence, and compressed descending motor bottlenecks—have driven both lineages toward strikingly analogous computational architectures.

**Table 7. Comparative Functional Analogy Between *Drosophila melanogaster* (FlyWire v783) and the Human Brain (Convergent Evolution, Not Homology).**

| *Drosophila* Macro-Lobe (FlyWire v783) | Human Functional Analogue | Conserved Computational Principle |
| :--- | :--- | :--- |
| **Optic Lobe** (`optic_lobe`, 63.87%) | **Retina + Occipital Cortex (V1–V5/MT)** | Hierarchical retinotopic layers: temporal ON/OFF contrast filtering (Lamina ↔ bipolar cells), local edges/color (Medulla ↔ V1), and directional optical flow (`T4`/`T5` ↔ area MT/V5). |
| **Visual Projection Pathways** (`visual_pathways`, 6.15%) | **Pulvinar, Superior Colliculus & Dorsal/Ventral Streams** | Compression of retinotopic maps into behavioral feature detectors (`LC`/`LPLC` for looming/pursuit) paired with top-down attentional feedback (`vc_visual_centrifugal` ↔ corticothalamic feedback). |
| **Mushroom Body** (`mushroom_body`, 4.03%) | **Hippocampus (Dentate Gyrus/Subiculum) + Associative Striatum + VTA** | Sparse dimensional expansion (`5,177` Kenyon Cells ↔ Dentate Gyrus granule cells) for pattern separation, value readout (`96` MBONs), and dopaminergic reinforcement (`PAM`/`PPL1` ↔ VTA/SNc). |
| **Central Complex** (`central_complex`, 2.17%) | **Basal Ganglia + Posterior Parietal Cortex / Head-Direction System** | Continuous ring attractor (`EPG`) maintaining an internal compass, vector path integration (`PFN`/`PFL`), and action/sleep-wake gating (Hulse et al., 2021). |
| **Olfactory & Chemosensory** (`olfactory_chemosensory`, 3.99%) | **Olfactory Bulb, Piriform Cortex, Amygdala & Gustatory Insula** | Glomerular lateral gain normalization (`AL` ↔ Olfactory Bulb) bifurcating into fast innate valence (`LH` ↔ Cortical Amygdala) and learned memory (`MB`). |
| **Mechanosensory & Ascending** (`mechanosensory_multimodal`, 3.65%) | **Somatosensory Cortex, Cochlear/Vestibular Nuclei & Spinothalamic Tracts** | Auditory/wind/gravity transduction (`JO` ↔ cochlea/vestibule), cranial touch, and ascending body proprioceptive feedback (`AN` ↔ spinocerebellar tracts). |
| **Central Protocerebrum & SEZ** (`central_protocerebrum`, 15.07%) | **Prefrontal/Temporal Association Cortex + Ventral Brainstem (Pons/Medulla)** | Multimodal integration of learned and innate valence (`SLP`/`SMP` ↔ Prefrontal), visuomotor/auditory integration (`VLP`/`LAL` ↔ Parietal/Premotor), and orofacial feeding reflexes (`SEZ` ↔ Brainstem). |
| **Motor & Endocrine Output** (`motor_output_endocrine`, 1.07%) | **Corticospinal/Reticulospinal Tracts, Cranial Motor Nuclei & Hypothalamus/Pituitary** | Convergent descending command bottleneck (`out_descending` ↔ corticospinal tract), cranial motor effectors (`out_motor`), and metabolic/circadian neurosecretion (`out_endocrine` ↔ hypothalamic-pituitary axis). |

### 4.2 Design Principles of Biological Spiking Computation

Our empirical connectome and neurophysiology findings distill four concrete architectural principles for biologically grounded spiking neural networks (SNNs) and embodied AI:

1. **Sparse Recruitment (`<0.4%` Active Fraction):** Even under intense sensory drive (180 Hz sugar PER or antennal grooming), only `420.9` to `534.2` of `138,639` neurons (`0.30%–0.39%`) fire simultaneously, demonstrating extreme metabolic efficiency achieved via connectome-structured sparsity.
2. **Convergent Command Bottlenecks (`out_descending`, `7.2×` PageRank Enrichment):** Rather than wiring sensory layers densely to actuators, biology compresses ~138,000 brain neurons into ~1,300 high-centrality descending neurons, imposing a low-dimensional, composable, noise-resistant motor interface.
3. **Parallel Fast Innate and Slower Plastic Pathways:** The `AL → LH` (`6 ms`, innate valence) vs. `AL → KC → MBON` (`12–16 ms`, sparse associative memory) bifurcation and the `6 ms` `LPLC2 → DNp01` escape reflex demonstrate how biological controllers combine ultra-low-latency hardwired reflexes with slower sparse-expansion reinforcement modules.
4. **Heterogeneous E/I Gating by Computational Role:** Rather than maintaining a uniform E/I ratio, biological circuits deploy inhibition-heavy subnetworks (`ol_medulla_intrinsic` E/I = `0.44`; `vc_visual_centrifugal` E/I = `0.79`; `cb_gnathal_sez` E/I = `0.87`) specifically where contrast normalization, top-down gain control, or rapid competitive behavioral veto (such as `-87.10%` bitter suppression of `MN9`) is required.

### 4.3 Methodological Limitations

Four principal limitations bound the present study and motivate future extensions:
1. **Static Synaptic Weights:** Synaptic efficacies scale linearly with EM synapse counts without spike-timing-dependent plasticity (STDP) or dopamine-modulated `KC → MBON` plasticity.
2. **Six-Class EM Neurotransmitter Classifier:** As detailed in Section 2.5, the omission of histamine (retinal photoreceptors R1–R8) and axonal crowding of Kenyon Cell terminals require curated biological overrides during physiological modeling.
3. **Simplified Neuromodulatory Kinetics:** Dopamine, serotonin, and octopamine act *in vivo* via slow metabotropic G-protein-coupled receptors (GPCRs) over seconds to minutes, whereas the fast ionotropic LIF model ($\tau_{\text{syn}} = 5\text{ ms}$) primarily captures rapid synaptic transmission.
4. **Open-Loop Stimulation:** All seven ethological scenarios applied open-loop Poisson spike trains without closed-loop coupling to an embodied 3D biomechanical fly body and physical environment—a crucial next step for continuous sensorimotor control.

---

## 5. Complete Region-by-Region Functional Reference Atlas (All 29 Sub-Regions)

This section provides a complete quick-reference catalog of **all 29 functional sub-regions** in the FlyWire FAFB v783 atlas, detailing neuron counts, 3D volumes, PageRank mass, synaptic E/I ratios, dominant neurotransmitters, canonical cell types, and human functional analogies.

### 5.1 Master Summary Table of All 29 Sub-Regions

**Table 8. Complete Quantitative Profile of All 29 Sub-Regions in FlyWire FAFB v783.**

| # | Sub-Region ID | Macro-Lobe | Neurons (%) | Volume (M µm³) | PR (%) | Syn. E/I | Dominant NT | Top Cell Types |
| :-: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | `ol_visual_sensory` | Optic Lobe | 11,397 (8.18%) | 3.63 | 1.71% | 2.61 | ACh (56.7%)\* | `R1-6`, `R7`, `R8`, `HBeyelet` |
| 2 | `ol_lamina` | Optic Lobe | 13,327 (9.57%) | 7.04 | 4.56% | 1.81 | ACh (59.9%) | `L2`, `L1`, `L5`, `C3` |
| 3 | `ol_medulla_intrinsic` | Optic Lobe | 18,843 (13.53%) | 4.68 | 9.06% | 0.44 | GABA (37.2%) / Glu (35.3%) | `Mi1`, `Mi9`, `Mi4`, `Dm2` |
| 4 | `ol_medulla_lobula` | Optic Lobe | 28,815 (20.69%) | 5.73 | 13.46% | 3.52 | ACh (85.4%) | `T2a`, `Tm3`, `T3`, `Tm2` |
| 5 | `ol_medulla_lobula_plate` | Optic Lobe | 7,521 (5.40%) | 1.53 | 2.72% | 2.61 | ACh (90.6%) | `T4c`, `T4d`, `T4b`, `T4a` |
| 6 | `ol_lobula_complex` | Optic Lobe | 9,035 (6.49%) | 2.14 | 6.09% | 0.73 | ACh (75.5%) | `T5c`, `T5b`, `T5a`, `T5d` |
| 7 | `vp_lobula_columnar` | Visual Path. | 5,509 (3.96%) | 1.27 | 7.24% | 8.48 | ACh (91.2%) | `LC12`, `LC17`, `LLPC2`, `LC10a` |
| 8 | `vp_medulla_anterior_optic` | Visual Path. | 2,529 (1.82%) | 7.51 | 3.03% | 1.97 | ACh (73.5%) | `TmY14`, `MeTu1`, `MeTu3c`, `MeTu4a` |
| 9 | `vc_visual_centrifugal` | Visual Path. | 524 (0.38%) | 4.56 | 1.34% | 0.79 | GABA (56.7%) | `cLP02`, `cLP01a`, `cLP03a`, `cL01` |
| 10 | `mb_kenyon_cells` | Mushroom Body | 5,177 (3.72%) | 0.51 | 1.83% | ∞ | DA (99.9%)\* | `KCg-m`, `KCab`, `KCapbp-m`, `KCapbp-ap2` |
| 11 | `mb_output_neurons` | Mushroom Body | 96 (0.07%) | 2.12 | 0.72% | 1.15 | ACh (54.2%) | `MBON10`, `MBON25/34`, `MBON15-like`, `MBON07` |
| 12 | `mb_dopaminergic_modulatory` | Mushroom Body | 335 (0.24%) | 1.44 | 0.82% | 1.06 | DA (99.1%) | `PAM08`, `PAM01`, `PAM04`, `PAM06` |
| 13 | `cx_columnar_compass` | Central Complex | 1,243 (0.89%) | 0.33 | 1.26% | 54.59 | ACh (88.7%) | `FS4A`, `FS3`, `vDeltaM`, `vDeltaA_a` |
| 14 | `cx_ring_tangential` | Central Complex | 1,632 (1.17%) | 2.33 | 1.93% | 0.47 | Glu (38.2%) / ACh (36.5%) | `PFNp`, `PFNm`, `PFNa`, `EPG` |
| 15 | `cx_anterior_visual_tubu` | Central Complex | 150 (0.11%) | 0.10 | 0.08% | 241.60 | ACh (98.7%) | `TuBu09/10`, `TuBu03`, `TuBu08`, `TuBu07` |
| 16 | `olf_sensory_receptors` | Olfactory/Chem. | 2,385 (1.71%) | 1.59 | 0.35% | 2584.4 | ACh (71.7%) | `ORN_DA1`, `ORN_VA1d`, `ORN_VA1v`, `ORN_DL3` |
| 17 | `olf_antennal_lobe` | Olfactory/Chem. | 1,154 (0.83%) | 1.97 | 0.92% | 3.75 | ACh (49.3%) / GABA (31.2%) | `lLN1_bc`, `DA1_lPN`, `M_vPNml53`, `lLN2X12` |
| 18 | `olf_lateral_horn` | Olfactory/Chem. | 1,607 (1.15%) | 1.67 | 1.26% | 0.73 | ACh (45.8%) / Glu (36.0%) | `LHPV5c1`, `LHPV5b1`, `LHPV5b3`, `LHAV4a4` |
| 19 | `chemo_gustatory_sensory` | Olfactory/Chem. | 408 (0.29%) | 0.88 | 0.08% | 25.53 | ACh (77.2%) | `LB3`, `claw_tpGRN`, `LB1e`, `LB1c` |
| 20 | `sens_mechano_auditory` | Mechanosensory | 2,791 (2.00%) | 0.95 | 0.47% | 79.97 | ACh (80.8%) | `BM_InOm`, `JO-FV`, `JO-B1_a`, `BM_Taste` |
| 21 | `sens_ascending_body` | Mechanosensory | 538 (0.39%) | 0.07 | 0.08% | 2.90 | ACh (68.4%) | `SA_DMT_DMetaN_12`, `SA_DLV`, `SA_VTV_6` |
| 22 | `cb_ascending_interneurons` | Mechanosensory | 1,750 (1.26%) | 0.07 | 0.57% | 2.03 | ACh (64.9%) | `AN_GNG_165`, `AN_AVLP_53`, `AN_GNG_175` |
| 23 | `cb_superior_protocerebrum` | Central Protoc. | 7,505 (5.39%) | 3.52 | 7.22% | 1.20 | ACh (52.8%) / Glu (40.7%) | `SLP405`, `CB2517`, `SMP018`, `CB1225` |
| 24 | `cb_ventrolateral_protocerebrum` | Central Protoc. | 6,641 (4.77%) | 4.48 | 13.10% | 1.14 | ACh (59.4%) / GABA (22.3%) | `PVLP004/005`, `PVLP008`, `PVLP133`, `PLP115_b` |
| 25 | `cb_inferior_posterior_central` | Central Protoc. | 2,614 (1.88%) | 6.17 | 5.76% | 1.09 | ACh (51.1%) / Glu (30.0%) | `mAL4`, `PS008`, `PS005`, `PS087` |
| 26 | `cb_gnathal_sez` | Central Protoc. | 4,229 (3.04%) | 3.68 | 6.57% | 0.87 | ACh (50.4%) / GABA (31.8%) | `CB1964`, `CB1479`, `CB1469`, `CB0959` |
| 27 | `out_descending` | Motor/Endocrine | 1,303 (0.94%) | 5.05 | 6.76% | 1.79 | ACh (67.0%) | `DNpe008`, `DNg12_b`, `DNge091`, `DNge071` |
| 28 | `out_motor` | Motor/Endocrine | 110 (0.08%) | 1.29 | 0.98% | 0.78 | ACh (73.6%) | `CEM`, `CB0705`, `CB0720`, `CB0918` |
| 29 | `out_endocrine` | Motor/Endocrine | 80 (0.06%) | 1.31 | 0.04% | ∞ | ACh (37.5%) / 5-HT (25.0%) | `IPC`, `lNSC_unknown`, `mNSC_unknown`, `ITP` |

*\*See Section 2.5 regarding biological histamine in `ol_visual_sensory` and biological ACh in `mb_kenyon_cells`.*

### 5.2 Detailed Functional Reference for All 29 Sub-Regions

#### Optic Lobe (`optic_lobe` — 88,938 neurons; 63.87%)
1. **`ol_visual_sensory` — Visual Photoreceptors & Ocellar Sensory (`11,397` neurons):** Primary visual sensory neurons (`R1–R6` for luminance/motion, `R7`/`R8` for chromatic and polarization vision, plus ocellar afferents and `HBeyelet`) transducing photons into synaptic signals in the Lamina and Medulla. *Human functional analogue: Retinal Rods and Cones.*
2. **`ol_lamina` — Lamina & Lamina–Medulla Relay (`13,327` neurons):** First visual synaptic layer (`L1–L5`, `C2`/`C3`), performing temporal high-pass contrast filtering and splitting visual input into parallel **ON** (`L1`) and **OFF** (`L2`) channels. *Human functional analogue: Retinal Bipolar and Horizontal Cells.*
3. **`ol_medulla_intrinsic` — Medulla Intrinsic Interneurons (`18,843` neurons):** Strongly inhibitory local network (E/I = `0.44`; `Mi`, `Dm`, `Pm`) computing spatial adaptation, color opponency, local contrast, and temporal delays essential for elementary motion detection. *Human functional analogue: Retinal Amacrine Cells and Early V1 Local Circuits.*
4. **`ol_medulla_lobula` — Medulla-to-Lobula Transmedullary Pathways (`28,815` neurons):** Largest retinotopic population and highest absolute hub in the brain (`Hub Score = 1.000`, `PR = 13.46%`; `Tm`, `TmY`, `T2`/`T3`), extracting edges, forms, color, and objects from Medulla to Lobula. *Human functional analogue: V1 → V2/V4 Form and Feature Extraction Pathways.*
5. **`ol_medulla_lobula_plate` — Medulla-to-Lobula Plate Motion Pathways (`7,521` neurons):** Elementary motion detectors of the ON channel (`T4a–d`, tuned to the four cardinal directions), computing local optical flow velocity and direction. *Human functional analogue: Visual Area MT/V5.*
6. **`ol_lobula_complex` — Lobula & Lobula Plate Complex (`9,035` neurons):** Integrates OFF-channel motion detectors (`T5a–d`) and inhibitory Lobula Plate intrinsic interneurons (`LPi`), executing motion opponency and figure–ground segregation. *Human functional analogue: Associative Visual Areas MST / V4–IT.*

#### Visual Projection & Centrifugal Pathways (`visual_pathways` — 8,562 neurons; 6.15%)
7. **`vp_lobula_columnar` — Lobula Columnar Projection Neurons (`5,509` neurons):** Behavioral feature detectors (`LC`, `LPLC`, `LLPC`, `LPT`; E/I = `8.48`) compressing retinotopic maps into optic glomeruli for looming escape (`LC4`, `LPLC2`) and target pursuit (`LC10a`). Causally indispensable for `DNp01` (Lesion A: `-100.0%`). *Human functional analogue: Superior Colliculus and Dorsal/Ventral Visual Streams.*
8. **`vp_medulla_anterior_optic` — Medulla & Anterior Optic Tubercle Projections (`2,529` neurons):** `MeTu`, `MTe`, and `aMe` pathways conveying polarized skylight, sun azimuth, color, and circadian signals to the Anterior Optic Tubercle (AOTU) to anchor the spatial compass. *Human functional analogue: Retinohypothalamic Tract and Pulvinar.*
9. **`vc_visual_centrifugal` — Visual Centrifugal Feedback Neurons (`524` neurons):** Predominantly GABAergic top-down pathways (`56.7%`, E/I = `0.79`; `cL`, `cLP`) projecting from the central brain back to the Optic Lobe for attentional gating and motor efference copy. *Human functional analogue: Corticothalamic Top-Down Feedback.*

#### Mushroom Body (`mushroom_body` — 5,608 neurons; 4.03%)
10. **`mb_kenyon_cells` — Kenyon Cells (`5,177` neurons):** Intrinsic neurons (`KCg`, `KCab`, `KCapbp`) performing sparse high-dimensional expansion of olfactory and multimodal contexts to minimize memory interference. *Human functional analogue: Hippocampal Dentate Gyrus / Granule Cells.*
11. **`mb_output_neurons` — Mushroom Body Output Neurons (`96` neurons):** Compact convergent readout layer (`MBONs`) integrating thousands of plastic `KC → MBON` synapses to encode learned approach/avoidance valence. *Human functional analogue: Subiculum / Hippocampal Output and Striatum.*
12. **`mb_dopaminergic_modulatory` — Dopaminergic & Modulatory Inputs (`335` neurons):** Compartmentalized `PAM` (reward) and `PPL1` (punishment/novelty) clusters (`99.1%` DA) delivering reinforcement signals across Mushroom Body lobes to update associative memories. *Human functional analogue: Ventral Tegmental Area (VTA) and Substantia Nigra.*

#### Central Complex (`central_complex` — 3,025 neurons; 2.17%)
13. **`cx_columnar_compass` — Columnar Compass & Vector Neurons (`1,243` neurons):** Strongly excitatory columnar circuitry (E/I = `54.59`; `FS`, `vDelta`, `hDelta`, `PFL`) computing vector path integration, spatial goals, and left/right steering commands. *Human functional analogue: Head-Direction System and Entorhinal Cortex.*
14. **`cx_ring_tangential` — Ring & Tangential CX Neurons (`1,632` neurons):** Includes `EPG` Ellipsoid Body ring-attractor neurons, `PFN`, and Fan-Shaped Body tangential inputs; anchors the internal heading compass to visual/wind landmarks and regulates sleep–wake states. *Human functional analogue: Basal Ganglia and Arousal Circuits.*
15. **`cx_anterior_visual_tubu` — Anterior Visual Pathway (`150` neurons):** Compact cholinergic relay (`98.7%` ACh; `TuBu01–10`) linking the Anterior Optic Tubercle to the Bulb to update the Central Complex compass with celestial visual cues. *Human functional analogue: Visuospatial Thalamic Relay.*

#### Olfactory & Chemosensory System (`olfactory_chemosensory` — 5,554 neurons; 3.99%)
16. **`olf_sensory_receptors` — Olfactory, Hygrosensory & Thermosensory Receptors (`2,385` neurons):** Peripheral axons (`ORNs`) from the antennae and maxillary palps detecting food volatiles, pheromones (`ORN_DA1`, `VA1d/v`), humidity, and temperature. *Human functional analogue: Olfactory Epithelium.*
17. **`olf_antennal_lobe` — Antennal Lobe (`1,154` neurons):** Olfactory glomeruli containing inhibitory local interneurons (`lLN`, lateral gain normalization) and projection neurons (`ALPN`) feeding both Mushroom Body and Lateral Horn. Causally obligatory relay (Lesion B: `-100.0%` MB, `-99.98%` LH). *Human functional analogue: Olfactory Bulb.*
18. **`olf_lateral_horn` — Lateral Horn (`1,607` neurons):** Innate olfactory valence center (`LHPV`, `LHAV`, `LHLN`) driving rapid food attraction, repulsion, or courtship without prior learning (onset latency `6 ms`). *Human functional analogue: Cortical Amygdala and Piriform Cortex.*
19. **`chemo_gustatory_sensory` — Gustatory Sensory Afferents (`408` neurons):** Taste receptor neurons (`LB3` sugar, `LB1a–e` bitter, `claw_tpGRN`, water, and contact pheromones) projecting directly into the Subesophageal Zone. *Human functional analogue: Nucleus of the Solitary Tract / Gustatory Insula.*

#### Mechanosensory, Auditory & Ascending Pathways (`mechanosensory_multimodal` — 5,079 neurons; 3.65%)
20. **`sens_mechano_auditory` — Mechanosensory, Auditory & Wind Afferents (`2,791` neurons):** Head/eye bristle mechanoreceptors (`BM_InOm`), grooming sensors, and Johnston's Organ (`JO-A/B` courtship song audition; `JO-C/D/E` wind direction and gravity). *Human functional analogue: Cochlear/Vestibular Nuclei and Trigeminal Afferents.*
21. **`sens_ascending_body` — Ascending Body Sensory Afferents (`538` neurons):** Direct sensory fibers ascending from the ventral nerve cord (thorax, legs, and wings) conveying body proprioception and touch. *Human functional analogue: Spinothalamic Tract and Dorsal Columns.*
22. **`cb_ascending_interneurons` — Ascending Interneurons (`1,750` neurons):** `AN` interneurons reporting ongoing body behavioral state (walking, flight, posture) to the brain to close the sensorimotor loop. *Human functional analogue: Spinocerebellar Pathways.*

#### Central Integrative Protocerebrum & SEZ (`central_protocerebrum` — 20,989 neurons; 15.07%)
23. **`cb_superior_protocerebrum` — Superior Protocerebrum (`7,505` neurons):** Dorsal integrative territory (`SMP`, `SLP`, `SIP`; `PR = 7.22%`) where `MBONs`, Lateral Horn, and Central Complex outputs converge for learned-valence integration and executive action selection. *Human functional analogue: Prefrontal and Multimodal Association Cortex.*
24. **`cb_ventrolateral_protocerebrum` — Ventrolateral & Lateral Protocerebrum (`6,641` neurons):** Premier multimodal association hub of the central brain (`AVLP`, `PVLP`, `PLP`, `WED`, `LAL`; `PR = 13.10%`, `2.7×` enrichment), integrating visual feature detectors (`LC`/`LPLC`), audition/wind (Wedge), and premotor steering (LAL). *Human functional analogue: Posterior Parietal Association Cortex, Multimodal Thalamus, and Premotor Area.*
25. **`cb_inferior_posterior_central` — Inferior & Posterior Central Brain (`2,614` neurons):** Deep posterior nuclei (`CL`, `PS`, `VES`, `mAL`; `PR = 5.76%`, volume `6.17 M µm³`) integrating optic flow, courtship cues, and descending premotor pathways. *Human functional analogue: Integrative Midbrain and Reticular Formation.*
26. **`cb_gnathal_sez` — Gnathal Ganglion / Subesophageal Zone (`4,229` neurons):** Ventral integrative hub (`PR = 6.57%`, E/I = `0.87`) governing taste processing, proboscis extension (causally obligatory in Lesion C: `-100.0%` on `MN9`), bitter veto (`-87.10%`), antennal grooming, and locomotor modulation. *Human functional analogue: Ventral Brainstem (Pons and Medulla).*

#### Motor, Descending & Endocrine Output (`motor_output_endocrine` — 1,493 neurons; 1.07%)
27. **`out_descending` — Descending Command Neurons (`1,303` neurons):** Supreme executive bottleneck of the brain (`0.94%` of neurons capturing **`6.76%` of PageRank = `7.2×`**; includes `DNp01` Giant Fiber, `aDN1/2`, `DNg`, `DNpe`), projecting through the cervical connective to the VNC to command escape, walking, turning, takeoff, and courtship. *Human functional analogue: Corticospinal and Reticulospinal Tracts.*
28. **`out_motor` — Cranial & Neck Motor Neurons (`110` neurons):** Final motor effectors (`MN9`, `MNx01`, `CEM`, `CB0700`) directly innervating proboscis, antennal, and neck musculature. *Human functional analogue: Cranial Nerve Motor Nuclei.*
29. **`out_endocrine` — Neuroendocrine & Neurosecretory Neurons (`80` neurons):** *Pars Intercerebralis* and *Pars Lateralis* neurosecretory cells (`IPC`, `lNSC`, `mNSC`, `ITP`) releasing insulin-like peptides and neurohormones regulating metabolism, hunger, stress, and circadian rhythms. *Human functional analogue: Hypothalamus and Pituitary Axis.*

---

## 6. References

1. **Dorkenwald, S., Matsliah, A., Yu, S.-C., Schlegel, P., Lin, A., Gager, J., et al. (2024).** Neuronal wiring diagram of an adult brain. *Nature*, 634(8032), 124–138. https://doi.org/10.1038/s41586-024-07558-y
2. **Schlegel, P., Yin, Y., Bates, A. S., Dorkenwald, S., Eichler, K., Brooks, P., et al. (2024).** Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature*, 634(8032), 139–152. https://doi.org/10.1038/s41586-024-07686-5
3. **Shiu, P. K., Sterne, G. R., Spiller, N., Franconville, R., Sandoval, A., Zhou, J., et al. (2024).** A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*, 634(8032), 210–219. https://doi.org/10.1038/s41586-024-07763-9
4. **Lin, A., Yang, R., Dorkenwald, S., Matsliah, A., Sterling, A. R., Schlegel, P., et al. (2024).** Network statistics of the whole-brain connectome of *Drosophila*. *Nature*, 634(8032), 153–165. https://doi.org/10.1038/s41586-024-07968-y
5. **Eckstein, N., Bates, A. S., Champion, A., Du, M., Yin, Y., Schlegel, P., et al. (2024).** Neurotransmitter classification from electron microscopy images at synaptic sites in *Drosophila melanogaster*. *Cell*, 187(10), 2574–2594. https://doi.org/10.1016/j.cell.2024.03.016
6. **Zheng, Z., Lauritzen, J. S., Perlman, E., Robinson, C. G., Nichols, M., Milkie, D., et al. (2018).** A complete electron microscopy volume of the brain of adult *Drosophila melanogaster*. *Cell*, 174(3), 730–743. https://doi.org/10.1016/j.cell.2018.06.019
7. **Ito, K., Shinomiya, K., Ito, M., Armstrong, J. D., Boyan, G., Hartenstein, V., et al. (2014).** A systematic nomenclature for the insect brain. *Neuron*, 81(4), 755–765. https://doi.org/10.1016/j.neuron.2013.12.017
8. **Hulse, B. K., Haberkern, H., Franconville, R., Turner-Evans, D. B., Takemura, S.-y., Wolff, T., et al. (2021).** A connectome of the *Drosophila* central complex reveals network motifs suitable for flexible navigation and context-dependent action selection. *eLife*, 10, e66039. https://doi.org/10.7554/eLife.66039
9. **Bogovic, J. A., Otsuna, H., Heinrich, L., Ito, M., Jeter, J., Meissner, G., et al. (2020).** An unbiased template of the *Drosophila* brain and ventral nerve cord. *PLOS ONE*, 15(12), e0236495. https://doi.org/10.1371/journal.pone.0236495
10. **Brodmann, K. (1909).** *Vergleichende Lokalisationslehre der Grosshirnrinde in ihren Prinzipien dargestellt auf Grund des Zellenbaues*. Leipzig: Johann Ambrosius Barth.
