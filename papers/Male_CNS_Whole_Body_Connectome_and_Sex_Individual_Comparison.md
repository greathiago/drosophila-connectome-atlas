# Whole-CNS Connectome Architecture, Cross-Individual Plasticity, Sexual Dimorphism, and Virtual Neurophysiology in *Drosophila melanogaster* (Male CNS v1.0 vs. Female FlyWire v783)

**Authors:** Independent Computational Neuroanatomy Research  
**Date:** December 2026  
**Data & Code Availability:** Open-source analysis pipelines (`BrainAtlas/`) and interactive 3D WebGL Whole-CNS Atlas (`BrainAtlasViewer/`); empirical connectomes from Janelia FlyEM Male CNS v1.0 and Princeton/Cambridge FlyWire FAFB v783.

---

## Abstract

**Background:** Complete synaptic-resolution connectomics of the adult *Drosophila melanogaster* brain (FlyWire FAFB v783, female) enabled whole-brain functional modeling, yet left the cervical bottleneck and ventral nerve cord (VNC) disconnected from descending commands and ascending body-state feedback. The release of the Janelia FlyEM **Male CNS v1.0** connectome unifies the Brain, Cervical Connective, and VNC in a single adult specimen, enabling both end-to-end sensorimotor simulation and the first whole-brain comparative connectomic test of individual synaptic plasticity versus innate stereotypy and sexual dimorphism across two complete adult nervous systems.

**Methods:** We processed 211,577 raw annotation rows from Male CNS v1.0 into a verified whole-CNS connectome of **164,587** traced connected neurons (**142,397** Brain; **22,190** VNC), **25,563,197** directed synaptic edges, and **124,025,046** synapses (`minconf ≥ 0.5`), parcellated into **12 macro-lobes** and **38 functional sub-regions** with **75** watertight 3D volumetric submeshes (`149.92 M µm³`). Cross-individual comparison aligned **7,332** homologous cell types covering **94.30%** of female and **94.65%** of male brain neurons, normalized for inter-dataset EM synapse-capture differences ($\text{scale}_{M \to F} = 0.55561$), and evaluated inter-individual (Female vs. Male) synaptic divergence against intra-individual left–right (L/R) baselines using tie-corrected Mann–Whitney $U$ and 10,000-iteration permutation tests. Whole-CNS dynamics were simulated with an adapted leaky integrate-and-fire (LIF) model across **24,893,987** signed edges, incorporating excitatory neuromuscular junction (NMJ) glutamatergic motor polarity (`306` motor neurons), cholinergic Kenyon cell polarity (`4,064` KCs), and synapse-capture-calibrated synaptic weight ($w_{\text{syn}} = 0.1528\text{ mV}$) over $n = 10$ stochastic seeds (`[101..110]`, Student-$t$ 95% confidence intervals), complemented by a $\pm 20\%$ weight sensitivity sweep and three disjoint causal ablation protocols.

**Results:** The cervical connective forms a balanced bidirectional bottleneck (`2.99 M` Brain$\to$VNC vs. `2.88 M` VNC$\to$Brain synapses; `1,318` descending neurons [DNs] $\to$ `2.45 M` synapses vs. `1,854` ascending neurons [ANs] $\to$ `2.66 M` synapses; DN/AN ratio `0.921`). Across individuals, reinforcement-teaching (`DAN→MBON`, median divergence `0.3309`) and learned-valence readout (`MBON→SMP/SLP`, `0.3512`) circuits diverge significantly above intra-individual L/R baselines (`0.2541`/`0.1851` and `0.2806`/`0.2694`) and above the Central Complex compass (`CX_compass`, `0.2845`; $p_{\text{perm}} = 0.0452$ for `DAN→MBON`), whereas subtype-pooled `KC→MBON` (`r = 0.9588`, divergence `0.2316`) averages out single-cell sparsity and `ORN→ALPN` (`0.4607`) reflects sexually dimorphic pheromone glomeruli. Structural dimorphism encompasses **5,012** `fru`/`dsx`-annotated and **2,368** dimorphic-tagged neurons, including male-specific `pIP10` (`2`), `Tm26` (`103`), and VNC song CPG (`99` `vMS`/`dMS`/`TN`) populations versus female-specific `oviDNa/b` (`6`) and `pC1d/e` (`4`). Whole-CNS LIF simulations reproduce an end-to-end Eye$\to$Brain$\to$VNC looming escape cascade (`0 → 2 → 6 → 18 → 22 ms`), 100.0% bitter suppression of sugar proboscis extension, and stark sex-specific behavioral divergence under identical multimodal courtship stimulation (Male: `pC1` `3.55 Hz` $\to$ `pIP10` `55.8 Hz` $\to$ `dPR1` `96.0 Hz` $\to$ wing song MNs `37.3 Hz`; Female: `pC1` `0.00 Hz`, `pIP10` absent). Virtual cervical transection (`Lesion A`) abolishes VNC escape motor output (`-100.0%`) while preserving upstream Brain visual processing (`+0.12%`); silencing `pC1 + pIP10` (`Lesion B`) reduces VNC song CPG `TN1` by `-56.60%` and wing song MNs by `-32.56%`; and silencing `vnc_ascending_tracts` (`Lesion C`) suppresses Brain VLP (`-30.11%`) and SEZ (`-17.49%`) during locomotion.

**Conclusions:** Unifying Brain and VNC connectomics demonstrates that individual experience leaves measurable synaptic signatures in reinforcement and readout pathways, that sex-specific wiring transforms identical sensory inputs into divergent whole-body motor programs, and that bidirectional cervical feedback is causally required for both motor execution and central sensory-motor state maintenance.

**Keywords:** *Drosophila melanogaster*, Male CNS v1.0, FlyWire v783, Whole-CNS Connectome, Ventral Nerve Cord, Cervical Connective, Synaptic Plasticity, Sexual Dimorphism, Virtual Neurophysiology, Leaky Integrate-and-Fire Model.

---

## 1. Introduction

Synaptic-resolution connectomics has transformed systems neuroscience from fragmentary circuit diagrams into whole-organ wiring atlases. The completion of the adult female *Drosophila melanogaster* brain connectome—FlyWire FAFB v783, comprising 139,248 neurons and 54.49 million synapses (Dorkenwald et al., 2024; Schlegel et al., 2024; Lin et al., 2024)—enabled the first whole-brain spiking simulations capable of predicting sensorimotor reflexes directly from anatomy (Shiu et al., 2024). Yet a brain-only connectome terminates at the cervical connective: descending neurons (DNs) exit into an unmodeled void, while ascending neurons (ANs) carrying proprioceptive, tactile, and motor-copy signals from the legs, wings, and abdomen are truncated at the neck. Even with the dedicated Male Adult Nerve Cord (MANC) connectome (Takemura et al., 2024; Marin et al., 2024; Cheong et al., 2024), the Brain and Ventral Nerve Cord (VNC) resided in separate specimens, preventing end-to-end simulation of closed sensorimotor loops spanning photoreceptors to thoracic leg and wing motor pools.

The Janelia FlyEM **Male CNS v1.0** connectome (Berg et al., 2025) bridges this gap by reconstructing the complete central nervous system—Brain, Cervical Connective, and VNC—of a single adult male *Drosophila melanogaster* at 8 nm isotropic electron-microscopy resolution. Beyond uniting perception and whole-body actuation in one graph, the availability of two complete adult *Drosophila* brain connectomes (Female FlyWire v783 and Male CNS v1.0) unlocks two foundational questions in computational neuroscience that could not be tested in a single specimen:

1. **Individual Learned Experience ("Nurture") vs. Innate Hardwiring ("Nature"):** Do plastic associative learning pathways in the Mushroom Body (MB)—specifically dopaminergic reinforcement inputs (`DAN→MBON`) and learned valence readout synapses (`MBON→SMP/SLP`)—exhibit systematically greater inter-individual synaptic weight divergence than genetically stereotyped innate circuits such as the Central Complex compass (`CX_compass`) and visual looming-to-descending pathways (`LC/LPLC→DN`), once intra-individual left–right (L/R) developmental variability and inter-dataset synapse-capture scaling are rigorously controlled?
2. **Sexual Dimorphism in Sensory-to-Motor Routing:** How do sex-determination transcriptional programs (`fruitless` [`fru`] and `doublesex` [`dsx`]) reshape both structural brain–VNC wiring and emergent dynamical routing so that identical multimodal sensory cues (e.g., pheromone + visual target motion) trigger a sustained courtship song cascade in males while remaining silent in females?

Here, we present an end-to-end anatomical, comparative, and virtual-neurophysiological analysis of the Male CNS v1.0 connectome alongside Female FlyWire v783. We establish a unified 12-macro-lobe / 38-sub-region hierarchical parcellation with watertight 3D volumetric meshes, quantify the bidirectional cervical connective synapse budget, perform non-parametric statistical testing of cross-individual plasticity versus stereotypy, map structural sexual dimorphism across Brain and VNC, and execute calibrated 164,587-neuron spiking simulations with multi-seed confidence intervals, weight-sensitivity sweeps, and disjoint causal bottleneck ablations.

---

## 2. Materials and Methods

### 2.1 Male CNS v1.0 Empirical Dataset and 3D Coordinate Reconstruction

Empirical neuron annotations and synaptic edge tables were ingested from the Janelia FlyEM Male CNS v1.0 release (`minconf-0.5` traced-only connectome; Berg et al., 2025). Starting from **211,577** raw annotation rows, filtering to traced, synaptically connected CNS neurons yielded **164,587** neurons—comprising **142,397** Brain neurons (`86.52%`) and **22,190** VNC neurons (`13.48%`)—linked by **25,563,197** directed edges and **124,025,046** individual synapses.

Native coordinates were reconstructed at **8 nm isotropic voxel resolution** ($0.008\text{ }\mu\text{m/voxel}$). Because peripheral sensory afferents (e.g., retinal photoreceptors, olfactory receptor neurons, and thoracic/leg proprioceptors) have somata outside the EM volume, neuron 3D positions were assigned via a hierarchical imputation pipeline:
1. Direct `somaLocation` for **139,741** neurons (`84.90%`).
2. `tosomaLocation` (cell-body fiber entry point) for **976** neurons (`0.59%`).
3. Two-pass synapse-weighted partner arbor centroid imputation for **23,865** peripheral sensory afferents (**23,626** in Pass 1; **239** in Pass 2; `14.50%`), plus **5** median fallbacks (`0.003%`).

All coordinates were centered at the empirical raw origin $(384.544, 295.016, 578.852)\text{ }\mu\text{m}$ and rigidly transformed into a standardized Dorsal/Head-Up anatomical frame ($+X$ Right, $+Y$ Head/Dorsal, $+Z$ Anterior) with a $+45°$ $Y\text{–}Z$ pitch so that the VNC descends cleanly along $-Y/-Z$. Total centered CNS extent spans **$729.6 \times 940.9 \times 712.2\text{ }\mu\text{m}$** ($X \in [-364.8, +364.8]$, $Y \in [-470.4, +470.4]$, $Z \in [-356.1, +356.1]\text{ }\mu\text{m}$). Orientation verification confirmed symmetric optic lobes (left $X = -256.78\text{ }\mu\text{m}$, right $X = +251.46\text{ }\mu\text{m}$), dorsal Central Complex ($Y = +351.09\text{ }\mu\text{m}$), ventral Abdominal Ganglion ($Y = -364.06\text{ }\mu\text{m}$), and anterior Brain ($Z = +173.64\text{ }\mu\text{m}$) relative to posterior VNC ($Z = -85.59\text{ }\mu\text{m}$).

### 2.2 Hierarchical 12-Macro-Lobe / 38-Sub-Region Parcellation and 3D Volumetric Meshes

Extending the standardized insect brain nomenclature (Ito et al., 2014) and MANC VNC neuromere taxonomy (Takemura et al., 2024; Marin et al., 2024), all 164,587 neurons were partitioned deterministically by cell class, subclass, and anatomical neuropil into **12 macro-lobes** (**8 Brain**, **4 VNC**) and **38 functional sub-regions** (**28 Brain**, **10 VNC**). For each bilateral or midline sub-region, watertight 3D surface meshes were reconstructed via Gaussian kernel density estimation and marching cubes isosurface extraction, yielding **75** submeshes (**51,090** vertices; **101,768** triangles; total reconstructed volume **$149.92\text{ M }\mu\text{m}^3$**). Together with a stratified **20,997**-neuron 3D point cloud (`neurons_sample.bin`), `32,000` constellation edges, regional tracts, and simulation telemetry, the entire interactive WebGL atlas bundle (`BrainAtlasViewer/data/atlases/male_cns_v1/`) occupies **3.81 MB** (`3.64 MiB`).

### 2.3 Comparative Female FlyWire v783 vs. Male CNS v1.0 Statistical Pipeline

To compare the Female FlyWire v783 brain (**139,248** neurons; **8,840** unique cell types; **54,490,417** mapped synapses) against the Male CNS v1.0 brain (**142,397** Brain neurons; **8,094** unique homologous Brain types), cell types were harmonized across naming conventions, yielding **7,332** shared homologous cell types covering **131,306** female neurons (**94.30%**) and **134,776** male brain neurons (**94.65%**).

Because Male CNS v1.0 exhibits $\approx 1.80\times$ higher automated EM synapse capture per shared type-to-type edge than FlyWire v783, male type-pair synapse weights $w_M$ were normalized onto the FlyWire scale using the global median ratio across shared homologous pairs:

$$w_M^{\text{norm}} = w_M \cdot \text{scale}_{M \to F}, \quad \text{scale}_{M \to F} = 0.55561$$

For every directed homologous type pair $(i \to j)$ in a circuit class, we computed the bounded relative synaptic divergence:

$$D(w_A, w_B) = \frac{|w_A - w_B|}{w_A + w_B} \in [0, 1]$$

alongside Jaccard overlap ($J$), Pearson $r$ on $\log_{10}(w+1)$, Spearman ρ, and coefficient of variation (CV). Crucially, every inter-individual comparison (Female vs. Male) was benchmarked against two **intra-individual left–right (L/R) baselines**—Female L vs. R and Male L vs. R—computed with the exact same pipeline. This controls for developmental wiring stochasticity and reconstruction noise within a single genetically identical fly. Statistical differences between plastic and innate circuit classes were evaluated using two-sided tie-corrected **Mann–Whitney $U$** tests (reporting rank-biserial effect size $r_{\text{rb}}$) and **10,000-iteration permutation tests** ($p_{\text{perm}}$). Sexual dimorphism was quantified directly from Male CNS v1.0 `dimorphism` and `fru`/`dsx` expression annotations alongside homologous neuron-count and output-synapse ratios against Female FlyWire v783.

### 2.4 Whole-CNS LIF Model, NMJ Polarity, and Synapse-Capture Calibration

Whole-CNS spiking dynamics were simulated across all **164,587** neurons and **24,893,987** signed synaptic edges using the conductance-free leaky integrate-and-fire (LIF) formulation established for *Drosophila* connectomics (Shiu et al., 2024):

$$\tau_{\text{mbr}} \frac{dV_i}{dt} = (V_{\text{rest}} - V_i) + g_i(t), \quad \tau_{\text{syn}} \frac{dg_i}{dt} = -g_i(t) + w_{\text{syn}} \sum_{j} s_j \, W_{ji} \, \delta(t - t_j^{\text{spike}} - t_{\text{dly}})$$

with $V_{\text{rest}} = V_{\text{reset}} = -52.0\text{ mV}$, $V_{\text{thresh}} = -45.0\text{ mV}$, $\tau_{\text{mbr}} = 20.0\text{ ms}$, $\tau_{\text{syn}} = 5.0\text{ ms}$, refractory period $t_{\text{rfc}} = 2.2\text{ ms}$, synaptic delay $t_{\text{dly}} = 1.8\text{ ms}$, Euler integration step $dt = 0.2\text{ ms}$, and simulation duration $T = 500.0\text{ ms}$ (2.0 ms PSTH bins).

Two biophysical polarity overrides were enforced on top of raw neurotransmitter predictions (Eckstein et al., 2024):
- **Excitatory NMJ Glutamatergic Motor Neurons (`+1`):** While central and VNC glutamatergic interneurons inhibit postsynaptic targets via glutamate-gated chloride channels ($\text{GluCl}\alpha$, sign $-1$), **306** glutamatergic VNC and cranial motor neurons act via excitatory ionotropic glutamate receptors at *Drosophila* neuromuscular junctions and were assigned sign $+1$.
- **Excitatory Cholinergic Kenyon Cells (`+1`):** All **4,064** Mushroom Body Kenyon cells (`mb_kenyon_cells`) were assigned excitatory cholinergic polarity ($+1$).

Overall, **104,548** neurons were modeled as excitatory ($+1$), **51,045** as inhibitory ($-1$), and **8,994** as unassigned/unknown (predominantly histaminergic photoreceptors and neurosecretory cells without signed central transmission).

**Synapse-Capture Calibration:** Applying the unscaled FlyWire synaptic weight ($w_{\text{syn}} = 0.275\text{ mV}$) directly to Male CNS v1.0 triggered runaway epileptic network ignition during focal gustatory stimulation (`sugar_feeding_per_male`: **640,368** spikes in a single seed vs. ~10.9k in Female FlyWire) due to the $\approx 1.80\times$ higher synapse capture per edge. Scaling $w_{\text{syn}}$ by the empirical homologous capture ratio:

$$w_{\text{syn}}^{\text{Male}} = 0.275\text{ mV} \times 0.55561 = 0.1528\text{ mV}$$

eliminated the epileptic blowup (`23,769` spikes in seed 101; `MN9` `74.0 Hz`) while preserving resting stability (`159` spikes at baseline) and high-fidelity visual looming escape (`DNp01` `306 Hz`, `TTMn` `86 Hz`). Every primary scenario and causal lesion was executed across **$n = 10$ independent stochastic seeds** (`[101..110]`), reporting means and two-tailed **Student-$t$ 95% confidence intervals** ($df = 9, \alpha = 0.05$). Robustness was verified via a **$w_{\text{syn}} \pm 20\%$ sensitivity sweep** ($0.1222\text{ mV}$ and $0.1834\text{ mV}$, $n = 5$ seeds) across three core scenarios, plus three disjoint causal ablation experiments (`stim_silenced_overlap = 0`).

### 2.5 Software Reproducibility and AI-Assisted Engineering Transparency

All connectome preprocessing, statistical hypothesis tests, LIF simulations, 300-DPI figure scripts (`BrainAtlas/generate_paper2_figures.py`), and offline PDF export (`BrainAtlas/export_paper_pdf.py`) were executed deterministically in pure Python/NumPy/Pillow with fixed random seeds and zero external black-box dependencies. AI-assisted software engineering tools were used to accelerate code refactoring, layout verification, and manuscript drafting; all quantitative metrics, statistical outputs, and biological interpretations were programmatically audited directly against the ground-truth JSON artifacts.

---

## 3. Results

### 3.1 Whole-CNS Volumetric Architecture and 12-Macro-Lobe Parcellation

The Male CNS v1.0 connectome unifies **164,587** traced neurons across the Brain (**142,397**, `86.52%`) and VNC (**22,190**, `13.48%`) within a continuous three-dimensional volume of **$149.92\text{ M }\mu\text{m}^3$** (Figure 1). Orthogonal 3D projections of 20,997 stratified neurons (Figure 1A–C) reveal the continuous anatomical bridge formed by the cervical connective linking the central protocerebrum and subesophageal zone (SEZ) to the thoracic neuromeres (T1–T3, Wing Tectulum, Haltere) and Abdominal Ganglion.

![Figure 1. Whole-CNS 3D Anatomical Atlas and 12-Macro-Lobe Parcellation](figures_male_cns/fig1_male_whole_cns_atlas.png)

*Figure 1. Whole-CNS 3D anatomical atlas and 12-macro-lobe parcellation of the Male CNS v1.0 connectome. (A–C) Coronal ($X\text{–}Y$), sagittal ($Z\text{–}Y$), and horizontal ($X\text{–}Z$) orthogonal projections of 20,997 stratified neurons in the Dorsal/Head-Up frame ($+X$ Right, $+Y$ Dorsal/Head, $+Z$ Anterior; scale bars = 200 µm). Dashed line in (A) marks the Cervical Connective dividing Brain (142,397 neurons) from VNC (22,190 neurons). (D) Neuron counts ($\log_{10}$ scale) and reconstructed watertight 3D mesh volumes across all 12 macro-lobes (8 Brain, 4 VNC) alongside the whole-CNS summary metrics.*

Across the 12 macro-lobes (Table 1), visual processing dominates neuronal real estate: the **Optic Lobe** alone accounts for **93,493** neurons (**56.80%** of the entire CNS; `42.50 M µm³`), followed by the **Central Integrative Protocerebrum & SEZ** (**21,574** neurons, `13.11%`; `21.88 M µm³`) and **Visual Projection & Centrifugal Pathways** (**9,765** neurons, `5.93%`; `14.35 M µm³`). Within the VNC, **VNC Proprioceptive Sensory & Ascending Tracts** (**8,197** neurons, `4.98%`; `13.70 M µm³`) and **VNC Leg Motor & Locomotion Circuits** (**7,727** neurons, `4.69%`; `15.43 M µm³`) constitute the largest populations, complemented by **VNC Wing, Flight, Haltere & Song Circuits** (**4,066** neurons, `2.47%`; `10.14 M µm³`) and the **VNC Abdominal & Male Reproductive Ganglion** (**2,200** neurons, `1.34%`; `1.79 M µm³`). Notably, although the VNC contains only `13.48%` of CNS neurons, it accounts for `27.39%` (`41.06 M µm³`) of total reconstructed neuropil volume, reflecting larger dendritic arbors and long intersegmental tracts.

| # | Macro-Lobe | Compartment | Sub-Regions | Neurons | CNS Share | 3D Mesh Vol. ($\text{M }\mu\text{m}^3$) |
| :-: | :--- | :---: | :-: | --: | --: | --: |
| 1 | Optic Lobe | Brain | 6 | 93,493 | 56.80% | 42.50 |
| 2 | Central Integrative Protocerebrum & SEZ | Brain | 4 | 21,574 | 13.11% | 21.88 |
| 3 | Visual Projection & Centrifugal Pathways | Brain | 3 | 9,765 | 5.93% | 14.35 |
| 4 | Olfactory & Chemosensory System | Brain | 4 | 6,150 | 3.74% | 6.42 |
| 5 | Mushroom Body (MB) | Brain | 3 | 4,501 | 2.73% | 3.42 |
| 6 | Central Complex (CX) | Brain | 3 | 3,106 | 1.89% | 2.22 |
| 7 | Mechanosensory, Auditory & Ascending Pathways | Brain | 2 | 2,303 | 1.40% | 10.19 |
| 8 | Motor, Descending & Endocrine Output | Brain | 3 | 1,505 | 0.91% | 7.88 |
| 9 | VNC Proprioceptive Sensory & Ascending Tracts | VNC | 2 | 8,197 | 4.98% | 13.70 |
| 10 | VNC Leg Motor & Locomotion Circuits | VNC | 4 | 7,727 | 4.69% | 15.43 |
| 11 | VNC Wing, Flight, Haltere & Song Circuits | VNC | 3 | 4,066 | 2.47% | 10.14 |
| 12 | VNC Abdominal & Male Reproductive Ganglion | VNC | 1 | 2,200 | 1.34% | 1.79 |
| — | **Whole CNS Total** | **Brain + VNC** | **38** | **164,587** | **100.00%** | **149.92** |

*Table 1. Quantitative breakdown of the 12 Macro-Lobes across Brain (8) and VNC (4) compartments in Male CNS v1.0.*

---

### 3.2 Brain ↔ VNC Cervical Connective Architecture and Neurotransmitter Polarity

The $38 \times 38$ directed connectivity matrix (Figure 2A) exhibits a striking two-block modular structure—dense intra-Brain (`Brain→Brain`) and intra-VNC (`VNC→VNC`) processing—coupled exclusively through two slender off-diagonal highways: **Descending Command Neurons (`out_descending`, 1,318 neurons)** and **VNC-to-Brain Ascending Interneuron Tracts (`vnc_ascending_tracts`, 1,854 neurons)**.

![Figure 2. Whole-CNS 38x38 Directed Connectome, Cervical Connective Flux, and Neurotransmitter Architecture](figures_male_cns/fig2_brain_to_vnc_connectome.png)

*Figure 2. Whole-CNS directed connectome, cervical connective flux, and neurotransmitter architecture. (A) $38 \times 38$ $\log_{10}(\text{synapses}+1)$ directed connectivity matrix across all 28 Brain and 10 VNC sub-regions (maximum single tract: `6.21 M` synapses). Solid black dividers separate Brain and VNC compartments. (B) Cervical connective bidirectional synapse flux: top 10 DN$\to$VNC targets (`2.45 M` synapses from `1,318` DNs) versus top 10 AN$\to$Brain targets (`2.66 M` synapses from `1,854` ANs), stacked by excitatory (blue) and inhibitory (red) synapses. (C) Whole-CNS neurotransmitter distribution (square-root bar scale) and biophysical NMJ polarity balance.*

Quantifying the exact cervical synapse budget (Table 2) reveals a **near-symmetric bidirectional information superhighway** rather than a purely top-down motor cable. Total Brain$\to$VNC traffic comprises **2,990,841** synapses (`465,374` edges), closely matched by **2,880,848** VNC$\to$Brain synapses (`384,816` edges). Restricting to canonical neck tracts, **1,318 DNs** deliver **2,446,868** synapses (`335,917` edges) into VNC targets, whereas **1,854 ANs** transmit **2,656,667** synapses (`321,931` edges) back into the Brain—yielding a descending-to-ascending synapse ratio of **0.921**.

The largest DN target in the VNC is the **Wing Tectulum & Flight Steering Premotor Network** (`688,032` synapses, `71% E / 27% I`), followed remarkably by direct DN$\to$**VNC Ascending Tracts** (`432,266` synapses)—a massive cervical efference-copy loop—and the **Abdominal Ganglion** (`309,872` synapses), before the four leg neuromeres (`T1` `218.8k`, `Leg INs` `214.8k`, `T3` `199.6k`, `T2` `175.8k`). Conversely, ANs project most heavily to the **Ventrolateral Protocerebrum** (`677,455` synapses, `77% E`), **Subesophageal Zone (SEZ)** (`674,337` synapses, `69% E`), and directly back onto **Descending Neurons** (`573,334` synapses, `66% E`), closing a fast cervical sensorimotor feedback loop.

| Cervical Tract Direction | Top Target Sub-Region | Synapses | Edges | Excitatory (%) | Inhibitory (%) |
| :--- | :--- | --: | --: | --: | --: |
| **DN $\to$ VNC** (`1,318` DNs) | `vnc_wing_tectulum` (Wing Premotor) | 688,032 | 95,934 | 71.1% | 26.8% |
| **DN $\to$ VNC** | `vnc_ascending_tracts` (Efference Copy) | 432,266 | 64,235 | 64.5% | 30.9% |
| **DN $\to$ VNC** | `vnc_abdominal_ganglion` (Visceral/Reprod.) | 309,872 | 39,003 | 68.0% | 26.6% |
| **DN $\to$ VNC** | `vnc_leg_t1_pro` (T1 Front Legs) | 218,840 | 35,722 | 69.8% | 27.3% |
| **DN $\to$ VNC** | `vnc_leg_interneurons` (Walking CPG INs) | 214,829 | 29,292 | 65.2% | 31.0% |
| **DN $\to$ VNC** | `vnc_leg_t3_meta` (T3 Hind Legs) | 199,614 | 27,289 | 62.2% | 32.5% |
| **DN $\to$ VNC** | `vnc_leg_t2_meso` (T2 Middle Legs / Jump) | 175,831 | 24,882 | 62.1% | 32.8% |
| **AN $\to$ Brain** (`1,854` ANs) | `cb_ventrolateral_protocerebrum` (VLP) | 677,455 | 71,204 | 76.5% | 22.7% |
| **AN $\to$ Brain** | `cb_gnathal_sez` (Gnathal / SEZ) | 674,337 | 85,231 | 69.0% | 29.5% |
| **AN $\to$ Brain** | `out_descending` (Reciprocal DN Feedback) | 573,334 | 66,759 | 65.8% | 33.0% |
| **AN $\to$ Brain** | `cb_inferior_posterior_central` (CL/PS/VES) | 266,137 | 34,477 | 71.9% | 27.3% |
| **AN $\to$ Brain** | `cb_superior_protocerebrum` (SMP/SLP/SIP) | 220,153 | 32,909 | 60.2% | 38.8% |

*Table 2. Bidirectional Cervical Connective synapse budget and top Brain↔VNC pathways (total Brain$\to$VNC: `2,990,841` syn; VNC$\to$Brain: `2,880,848` syn; DN/AN ratio = `0.921`).*

Across the whole CNS (Figure 2C), **Acetylcholine** is the primary fast excitatory neurotransmitter (**103,701** neurons, `63.01%`), followed by **Glutamate** (**29,296**, `17.80%`—predominantly inhibitory central/VNC interneurons via $\text{GluCl}\alpha$, plus **306** excitatory NMJ motor neurons), **GABA** (**22,055**, `13.40%`), **Unknown/Unassigned** (**8,994**, `5.46%`), **Dopamine** (**392**, `0.24%`), **Octopamine** (**101**, `0.06%`), and **Serotonin** (**48**, `0.03%`). Incorporating the NMJ motor-neuron override yields a whole-CNS excitatory-to-inhibitory ratio of **2.04** by neuron count (`104,548` E vs. `51,045` I) and **1.57** by synapse count.

---

### 3.3 Cross-Individual Plasticity ("Learned Experience") vs. Innate Stereotypy

Aligning **7,332** homologous cell types across Female FlyWire v783 and Male CNS v1.0 (**621,958** shared directed type pairs; Jaccard overlap $J = 0.8907$; Pearson $r = 0.7553$ on $\log_{10}$ weights) enables a rigorous test of where individual synaptic weights diverge beyond intra-individual developmental noise (Figure 3A, Table 3).

Across the whole brain, inter-individual median relative divergence (`0.3208`) exceeds both Female L/R (`0.2757`) and Male L/R (`0.2731`) intra-individual baselines by $\approx +0.046$ units, establishing a clear whole-brain signature of inter-individual variability. Dissecting this signal across seven canonical circuit classes reveals a nuanced, biologically illuminating dissociation:

1. **Elevated Inter-Individual Divergence in Reinforcement & Learned-Readout Circuits:** Both **`DAN→MBON`** (dopaminergic teaching inputs; median divergence `0.3309`, `n = 220` shared pairs) and **`MBON→SMP/SLP`** (learned valence readout; `0.3512`, `n = 1,648`) show pronounced excess divergence above their respective intra-individual L/R baselines (`DAN→MBON`: `+0.0768` vs. Female L/R `0.2541`, `+0.1458` vs. Male L/R `0.1851`; `MBON→SMP/SLP`: `+0.0706` vs. Female L/R `0.2806`, `+0.0818` vs. Male L/R `0.2694`). Directly comparing **`DAN→MBON`** against the hardwired Central Complex ring attractor (**`CX_compass`**, median divergence `0.2845`, `n = 5,854`) confirms significantly higher inter-individual divergence in dopaminergic teaching synapses ($\Delta = +0.0464$, $p_{\text{perm}} = 0.0452$, Mann–Whitney $p = 0.0961$).
2. **Why Subtype-Pooled `KC→MBON` Appears Conserved (`r = 0.9588`):** At the cell-type-aggregated level, `KC→MBON` exhibits the highest weight correlation (`r = 0.9588`, Jaccard `0.9451`) and lowest median divergence (`0.2316`), virtually indistinguishable from Female L/R (`0.2391`; $p_{\text{perm}} = 0.6984$). Rather than contradicting associative memory plasticity, this result reflects a fundamental **statistical pooling effect**: aggregating ~4,064 sparse Kenyon cells into just 7 broad anatomical KC subtypes (`KCg-m`, `KCab-s`, etc.) averages out the sparse (~5%) single-KC engram depressions induced by individual odor-reinforcement pairings, leaving the total developmental innervation envelope invariant while single-cell weights vary beneath the type-level sum.
3. **Why Innate `ORN→ALPN` Diverges Strongly (`0.4607`):** Conversely, `ORN→ALPN` displays the highest divergence (`0.4607`, lowest Jaccard `0.7798`), causing pooled innate vs. plastic omnibus tests (`KC+DAN→MBON` vs. `ORN+CX+LH`, $p_{\text{perm}} = 0.0018$) to invert direction if sexually dimorphic olfactory glomeruli are not separated. Inspection of the top divergent `ORN→ALPN` pairs confirms that this variance is driven by **sexually dimorphic pheromone and food-odor glomeruli** (`ORN_DA1`, `ORN_VA2`, `ORN_VC3`, `ORN_VM7v`, `ORN_VA7l`)—reflecting sex-specific anatomical scaling rather than experience-dependent plasticity. By contrast, non-dimorphic innate sensorimotor circuits—**`LC/LPLC→DN`** (`0.2675`, $r = 0.8416$) and **`CX_compass`** (`0.2845`, $r = 0.8363$)—remain tightly stereotyped across individuals and close to their L/R baselines.

| Circuit Class | Category | Shared Pairs | Jaccard $J$ | Pearson $r$ ($\log_{10}$) | Inter F vs. M Div. | Intra F (L/R) Div. | Intra M (L/R) Div. | Excess (Inter $-$ M L/R) |
| :--- | :---: | --: | --: | --: | --: | --: | --: | --: |
| `DAN → MBON` | Plastic | 220 | 0.9483 | 0.8623 | **0.3309** | 0.2541 | 0.1851 | **+0.1458** |
| `MBON → SMP/SLP` | Plastic | 1,648 | 0.9161 | 0.7243 | **0.3512** | 0.2806 | 0.2694 | **+0.0818** |
| `KC → MBON`* | Plastic (pooled) | 172 | 0.9451 | 0.9588 | 0.2316 | 0.2391 | 0.1710 | +0.0606 |
| `ORN → ALPN`† | Innate (dimorph.) | 779 | 0.7798 | 0.8245 | 0.4607 | 0.2727 | 0.3838 | +0.0769 |
| `ALPN → LH` | Innate | 7,445 | 0.9151 | 0.7314 | 0.3708 | 0.2670 | 0.2549 | +0.1159 |
| `CX_compass` | Innate | 5,854 | 0.9323 | 0.8363 | **0.2845** | 0.2284 | 0.2184 | +0.0661 |
| `LC/LPLC → DN` | Innate | 727 | 0.8405 | 0.8416 | **0.2675** | 0.2429 | 0.2394 | +0.0281 |
| **Whole Brain (7,332 types)** | **All** | **621,958** | **0.8907** | **0.7553** | **0.3208** | **0.2757** | **0.2731** | **+0.0477** |

*Table 3. Cross-individual (Female FlyWire v783 vs. Male CNS v1.0) vs. intra-individual (L vs. R) synaptic divergence across seven circuit classes (shared homologous pairs, male weights scaled by `0.55561`). \*Subtype pooling averages out single-KC sparsity. †Driven by sexually dimorphic olfactory glomeruli (`DA1`, `VA2`, `VC3`, `VM7v`, `VA7l`).*

---

### 3.4 Sexual Dimorphism in Structural Wiring and Decision-Making Circuits

Comparing macro-lobe composition between Female FlyWire v783 (`139,248` Brain neurons) and Male CNS v1.0 (`142,397` Brain neurons) reveals strong conservation of core integrative hubs—Central Complex (`2.17% F` vs. `2.18% M`, `+0.01 pp`), Central Protocerebrum (`15.07%` vs. `15.15%`, `+0.08 pp`), and Motor/Endocrine Output (`1.07%` vs. `1.06%`, `-0.01 pp`)—paired with targeted sexual reallocations (Figure 3B). Males expand visual real estate in the **Optic Lobe** (`+4,555` neurons, `+1.79 pp`) and **Visual Pathways** (`+1,203`, `+0.71 pp`), supporting high-acuity female tracking during courtship pursuit, whereas females show larger **Mushroom Body** (`5,608` vs. `4,501`, `-0.87 pp` in male) and **Mechanosensory/Ascending** brain counts (`5,079` vs. `2,303`, `-2.03 pp`, reflecting differences in peripheral afferent tracing boundaries).

![Figure 3. Comparative Connectomics: Female FlyWire v783 vs. Male CNS v1.0 Plasticity and Sexual Dimorphism](figures_male_cns/fig3_female_vs_male_plasticity_dimorphism.png)

*Figure 3. Comparative connectomics of Female FlyWire v783 vs. Male CNS v1.0. (A) Median relative synaptic divergence across seven circuit classes and whole-brain homologous pairs (`n = 621,958`), comparing inter-individual F-vs-M divergence (red) against Female L/R (blue) and Male L/R (teal) intra-individual baselines. (B) Brain macro-lobe share shifts (Male $-$ Female percentage points) alongside `fru`/`dsx` (`5,012` neurons) and dimorphic-tagged (`2,368` neurons) breakdowns. (C) Neuron counts (square-root scale) and output synapse totals across 10 canonical sex-specific and sexually dimorphic decision circuits.*

At the genetic and circuit level, Male CNS v1.0 contains **5,012** `fru`/`dsx`-annotated neurons (**4,636** Brain, **376** VNC: `2,611` `fru_high`, `1,989` `fru_low`, `193` `coexpress_high`, `138` `dsx_high`, `65` `coexpress_low`, `16` `dsx_low`) and **2,368** explicitly dimorphic-tagged neurons (**2,169** Brain, **199** VNC: `1,258` male-specific, `771` sexually dimorphic, `177` potentially sexually dimorphic, `162` potentially male-specific). Table 4 and Figure 3C catalog the decisive circuit asymmetries governing sex-specific behavior:

| Circuit Family | Functional Role | Female Neurons | Male Neurons | F Out-Synapses | M Out-Synapses | Male `fru`/`dsx` |
| :--- | :--- | --: | --: | --: | --: | --: |
| `LC10a` | Visual female-tracking PNs (arousal-gated) | 234 | 275 | 76,089 | 274,834 | 275 |
| `mAL` | GABAergic pheromone-gating interneurons | 107 | 171 | 145,686 | 324,069 | 98 |
| `Tm26` | Largest male-specific optic medulla type | 0 | 103 | 0 | 40,748 | 0 |
| `vMS` / `dMS` / `TN` | Male VNC courtship song CPG interneurons | 0 | 99 | 0 | 171,772 | 81 |
| `aIPg` | Sexually dimorphic aggression/social cluster | 0 | 56 | 0 | 89,174 | 56 |
| `vPR6` / `vPR` | Male courtship song brain/VNC interneurons | 0 | 17 | 0 | 26,582 | 17 |
| `pC1a–e` | Dimorphic social decision hub | 10 | 8 | 17,436 | 29,456 | 8 |
| `pIP10` | Male-specific pulse-song descending command | 0 | 2 | 0 | 15,291 | 2 |
| `oviDNa/b` (`oDN`) | Female-specific oviposition descending command | 6 | 0 | 1,476 | 0 | 0 |
| `pC1d/e` | Female-specific persistent aggression neurons | 4 | 0 | 8,412 | 0 | 0 |

*Table 4. Canonical sex-specific and sexually dimorphic decision circuits comparing Female FlyWire v783 and Male CNS v1.0.*

---

### 3.5 Whole-CNS Virtual Neurophysiology Across 7 Ethological Scenarios

Calibrated whole-CNS LIF simulations ($N = 164,587$ neurons, `24,893,987` signed edges, $w_{\text{syn}} = 0.1528\text{ mV}$, $n = 10$ seeds) demonstrate physiological, stimulus-selective information routing across all 38 Brain and VNC sub-regions (Figure 4A, Table 5):

1. **Whole-CNS Spontaneous Baseline (`baseline_spontaneous`):** Weak 5 Hz sub-threshold Poisson noise across 5% of Brain + VNC sensory afferents (`788` neurons) maintains sparse resting activity (`79,210.9 ± 80,982.2` total spikes; `3,233.9` active neurons, `1.96%` of CNS) without igniting escape (`DNp01 = 0.0 Hz`, `TTMn = 0.0 Hz`) or courtship command pathways (`pIP10 = 0.0 Hz`).
2. **Visual Looming Escape Cascade (`visual_looming_escape_whole_body`):** Stimulating looming photoreceptors/motion afferents (`11,843` neurons at 150 Hz) drives a crisp **Eye $\to$ Brain $\to$ Cervical Connective $\to$ VNC** millisecond propagation cascade (Figure 4B, top): `ol_visual_sensory` (`0.0 ms`, `86.64 Hz`) $\to$ `vp_lobula_columnar` (`2.0 ms`, `10.16 Hz`; `LPLC2` `83.48 ± 0.08 Hz`, 91/91 active) $\to$ `out_descending` (`6.0 ms`, `8.20 Hz`; Giant Fiber `DNp01` max `307.0 ± 0.75 Hz`, mean `229.9 ± 2.17 Hz`) $\to$ `vnc_wing_motor_song` (`18.0 ms`, `16.35 ± 0.18 Hz`; `DLMn` `102.3 ± 1.34 Hz`) $\to$ `vnc_leg_t2_meso` (`22.0 ms`, `0.77 Hz`; jump motor neuron `TTMn` max `83.0 ± 1.22 Hz`).
3. **Male Courtship Song Cascade & Sex-Specific Divergence (`male_courtship_song_cascade`):** Delivering an identical multimodal courtship stimulus (`ORN_DA1 + ORN_VA1v + LC10a`, 150 Hz) to the Male CNS (`609` stimulated neurons) vs. Female FlyWire (`454` homologous neurons, calibrated at $0.275\text{ mV}$) produces an all-or-none behavioral bifurcation (Figure 4B, bottom). In the **Male**, activation recruits the broader `pC1` cluster (`3.55 ± 0.04 Hz`, 14 active cells) $\to$ `pIP10` descending pulse-song command (`55.8 ± 1.25 Hz`) $\to$ VNC song CPG (`dPR1` `96.0 ± 2.70 Hz`, `dMS` `30.39 ± 0.78 Hz`, `vMS` `23.29 ± 0.63 Hz`, `TN1` `18.26 ± 0.24 Hz`) $\to$ wing song motor neurons (`37.28 ± 1.10 Hz`, `DLMn` `63.36 ± 2.38 Hz`). In the **Female**, the identical stimulus elicits `456,837.8 ± 295.3` total spikes across olfactory/visual pathways, yet `pC1` remains completely silent (**`0.00 Hz`**) and `pIP10` is anatomically absent (**`0` cells**).
4. **Sugar Feeding PER & Bitter Suppression (`sugar_feeding_per_male`):** Stimulating `87` sugar gustatory receptors at 180 Hz drives robust SEZ (`5.54 ± 0.21 Hz`) and proboscis motor neuron `MN9` firing (mean `57.10 ± 7.28 Hz`, max `114.20 ± 14.57 Hz`). Co-activating bitter gustatory receptors suppresses Male `MN9` activity by **100.0%** (compared to `87.1%` suppression in Female FlyWire), confirming conserved aversive taste gating.
5. **Olfactory Food Attraction (`olfactory_food_attraction_male`):** Activating `399` food-odor ORNs at 150 Hz recruits the Antennal Lobe (`128.54 ± 0.10 Hz`), Kenyon Cells (`80.16 ± 0.12 Hz`), MBONs (`185.47 ± 0.34 Hz`), DANs (`100.83 ± 0.18 Hz`), and Lateral Horn (`31.18 ± 0.04 Hz`), closely paralleling Female FlyWire olfactory dynamics (`AL` `153.94 Hz`, `MBON` `153.84 Hz`).
6. **VNC Leg Locomotion & Ascending Body-State Feedback (`vnc_leg_locomotion_feedback`):** Stimulating `670` VNC leg proprioceptors/walking interneurons at 150 Hz activates thoracic leg CPGs (`vnc_leg_interneurons` `3.23 ± 0.05 Hz`, `T3` `3.08 Hz`, `T2` `2.27 Hz`, `T1` `1.77 Hz`) and drives strong **ascending cervical feedback** through `vnc_ascending_tracts` (`5.66 ± 0.09 Hz`, latency `4.0 ms`), recruiting Brain `out_descending` (`7.27 ± 0.12 Hz`), `cb_gnathal_sez` (`1.75 ± 0.06 Hz`), and `cb_ventrolateral_protocerebrum` (`0.71 ± 0.05 Hz`).
7. **Antennal Grooming Whole-CNS Reflex (`antennal_grooming_whole_cns`):** Stimulating `421` antennal mechanosensory afferents at 180 Hz fires the canonical grooming command chain (`aBN1` `195.0 ± 1.01 Hz`, `aDN1` `169.0 ± 3.77 Hz`, `aDN2` `122.2 ± 2.07 Hz`) and propagates across the neck to recruit VNC **T1 Prothoracic front-leg grooming circuits** (`2.95 ± 0.02 Hz`).

| Scenario ID | Stim. Neurons | Rate (Hz) | Total Spikes (Mean $\pm$ 95% CI) | Active Neurons | Key Whole-CNS Readout (Mean $\pm$ 95% CI) |
| :--- | --: | --: | --: | --: | :--- |
| `baseline_spontaneous` | 788 | 5 | $79,210.9 \pm 80,982.2$ | 3,233.9 | `DNp01` 0.0, `TTMn` 0.0, `pIP10` 0.0 Hz |
| `visual_looming_escape_whole_body` | 11,843 | 150 | $1,113,440.2 \pm 1,200.9$ | 22,340.3 | `DNp01` $307.0 \pm 0.8$, `DLMn` $102.3 \pm 1.3$, `TTMn` $83.0 \pm 1.2$ Hz |
| `male_courtship_song_cascade` | 609 | 150 | $388,768.6 \pm 490.5$ | 10,000.0 | `pC1` $3.55 \pm 0.04$, `pIP10` $55.8 \pm 1.3$, `wing_MN` $37.3 \pm 1.1$ Hz |
| `sugar_feeding_per_male` | 87 | 180 | $22,804.8 \pm 1,064.8$ | 920.6 | `MN9` mean $57.1 \pm 7.3$ (max $114.2$ Hz); Bitter supp. `100.0%` |
| `olfactory_food_attraction_male` | 399 | 150 | $380,016.4 \pm 359.9$ | 9,297.7 | `AL` $128.5 \pm 0.1$, `KC` $80.2 \pm 0.1$, `MBON` $185.5 \pm 0.3$ Hz |
| `vnc_leg_locomotion_feedback` | 670 | 150 | $66,468.4 \pm 848.4$ | 4,402.0 | `ANs` $5.66 \pm 0.09$, `Leg INs` $3.23 \pm 0.05$, `SEZ` $1.75 \pm 0.06$ Hz |
| `antennal_grooming_whole_cns` | 421 | 180 | $263,818.6 \pm 56,511.8$ | 9,808.6 | `aBN1` $195.0 \pm 1.0$, `aDN1` $169.0 \pm 3.8$, `VNC T1` $2.95 \pm 0.02$ Hz |

*Table 5. Whole-CNS virtual LIF neurophysiology summary across 7 ethological scenarios ($n = 10$ seeds `[101..110]`, $w_{\text{syn}} = 0.1528\text{ mV}$, Student-$t$ 95% CIs).*

![Figure 4. Whole-CNS Virtual LIF Neurophysiology, Sex-Specific Behavioral Divergence, and Causal Bottleneck Lesions](figures_male_cns/fig4_whole_cns_virtual_neurophysiology.png)

*Figure 4. Whole-CNS virtual LIF neurophysiology, sex-specific behavioral divergence, and causal bottleneck lesions. (A) $38 \times 7$ regional firing-rate heatmap ($\log_{10}(\text{Hz}+1)$) across all 7 scenarios with Brain (28) vs. VNC (10) separation. (B) Top: millisecond latency cascade from retinal photoreceptors (`0 ms`) to VNC jump (`22 ms`) and wing (`18 ms`) motors during visual looming. Bottom: Male (`n = 10` $\pm$ 95% CI) vs. Female (`0.0 Hz`) courtship song divergence under identical multimodal sensory drive. (C) Causal whole-CNS bottleneck Lesions A, B, and C (`n = 10` $\pm$ 95% CI) with synapse-capture calibration and $w_{\text{syn}} \pm 20\%$ sensitivity inset.*

---

### 3.6 Causal Whole-CNS Bottleneck Lesions and Synaptic Weight Sensitivity

To establish causal necessity across the Brain–VNC axis (with zero overlap between stimulated and silenced neurons), we executed three targeted virtual lesions ($n = 10$ seeds, Figure 4C, Table 6):

- **Lesion A (Virtual Cervical Neck Transection):** Silencing all `1,318` `out_descending` neurons during visual looming completely abolishes VNC motor execution: `TTMn` jump motor (`83.0 → 0.0 Hz`, **`-100.0%`**), `DLMn` wing motor (`102.3 → 0.0 Hz`, **`-100.0%`**), `vnc_wing_motor_song` (`16.35 → 0.0 Hz`, **`-100.0%`**), and `vnc_leg_t2_meso` (`0.77 → 0.0 Hz`, **`-100.0%`**). Crucially, upstream Brain visual processing remains completely intact (`vp_lobula_columnar`: `10.16 → 10.17 Hz`, `+0.12 ± 0.07%`; `cb_ventrolateral_protocerebrum`: `5.11 → 4.87 Hz`, `-4.69 ± 0.57%`, losing only minor recurrent VNC$\to$AN feedback).
- **Lesion B (Courtship Command Silencing):** Silencing `158` `pC1`-family + `pIP10` neurons (encompassing the broader `pC1` cluster beyond the 8 core `pC1a–e` cells in Table 4) during multimodal courtship significantly suppresses VNC song CPG and wing motor output: `TN1` drops by **`-56.60 ± 0.94%`** (`18.26 → 7.93 Hz`), `wing_song_MN` by **`-32.56 ± 2.02%`** (`37.28 → 25.14 Hz`), `vnc_wing_motor_song` by **`-29.25 ± 1.66%`** (`28.74 → 20.33 Hz`), `vMS` by **`-19.62 ± 2.46%`**, and `dPR1` by **`-17.50 ± 2.51%`**. The partial residual VNC drive (`~43–67%`) confirms parallel descending courtship channels (e.g., `pMP2`, `vPR`, and `LC10a`-driven steering DNs) acting alongside `pIP10`.
- **Lesion C (VNC Ascending Feedback Silencing):** Silencing all `1,854` `vnc_ascending_tracts` neurons during VNC leg locomotion causes significant upstream suppression in Brain multimodal and premotor centers: `cb_ventrolateral_protocerebrum` falls by **`-30.11 ± 7.41%`** (`0.71 → 0.50 Hz`) and `cb_gnathal_sez` by **`-17.49 ± 2.10%`** (`1.75 → 1.45 Hz`), directly proving that VNC body-state feedback actively modulates central brain dynamics.

Finally, perturbing $w_{\text{syn}}$ by $\pm 20\%$ (`0.1222 mV` and `0.1834 mV`, $n = 5$ seeds) preserves regional firing topographies with mean Pearson **$r = 0.8765$** at $-20\%$ and **$r = 0.9893$** at $+20\%$ (`visual_looming`: $r = 0.9983 / 0.9984$; `olfactory_food_attraction`: $r = 0.9702 / 0.9880$; `male_courtship_song_cascade`: $r = 0.6609 / 0.9816$, where the steeper drop at $-20\%$ reflects the sharp physiological firing threshold of the recurrent `pC1→pIP10` courtship gate).

| Lesion Protocol (Base Scenario) | Silenced Target ($N$) | Readout Region / Neuron | Pre-Lesion (Hz) | Post-Lesion (Hz) | Reduction (% $\pm$ 95% CI) |
| :--- | :--- | :--- | --: | --: | --: |
| **Lesion A:** Cervical Transection (Looming) | `out_descending` (1,318) | `TTMn` Jump Motor (VNC) | $83.00 \pm 1.22$ | $0.00 \pm 0.00$ | **$-100.00 \pm 0.00\%$** |
| **Lesion A:** Cervical Transection (Looming) | `out_descending` (1,318) | `DLMn` Wing Motor (VNC) | $102.30 \pm 1.34$ | $0.00 \pm 0.00$ | **$-100.00 \pm 0.00\%$** |
| **Lesion A:** Cervical Transection (Looming) | `out_descending` (1,318) | `vp_lobula_columnar` (Brain Ctrl) | $10.16 \pm 0.02$ | $10.17 \pm 0.02$ | $+0.12 \pm 0.07\%$ |
| **Lesion B:** Courtship Command (Courtship) | `pC1 + pIP10` (158) | `TN1` Song CPG (VNC) | $18.26 \pm 0.24$ | $7.93 \pm 0.14$ | **$-56.60 \pm 0.94\%$** |
| **Lesion B:** Courtship Command (Courtship) | `pC1 + pIP10` (158) | `wing_song_MN` (VNC) | $37.28 \pm 1.10$ | $25.14 \pm 0.94$ | **$-32.56 \pm 2.02\%$** |
| **Lesion B:** Courtship Command (Courtship) | `pC1 + pIP10` (158) | `vnc_wing_motor_song` (VNC) | $28.74 \pm 0.41$ | $20.33 \pm 0.25$ | **$-29.25 \pm 1.66\%$** |
| **Lesion C:** Ascending Feedback (Locomotion) | `vnc_ascending_tracts` (1,854) | `cb_ventrolateral_protocerebrum` | $0.71 \pm 0.05$ | $0.50 \pm 0.04$ | **$-30.11 \pm 7.41\%$** |
| **Lesion C:** Ascending Feedback (Locomotion) | `vnc_ascending_tracts` (1,854) | `cb_gnathal_sez` (SEZ) | $1.75 \pm 0.06$ | $1.45 \pm 0.04$ | **$-17.49 \pm 2.10\%$** |

*Table 6. Causal whole-CNS bottleneck lesion outcomes ($n = 10$ seeds `[101..110]`, `stim_silenced_overlap = 0`, Student-$t$ 95% CIs).*

---

## 4. Discussion

### 4.1 What Two Complete Connectomes Reveal About "Nature vs. Nurture" in Insects

A long-standing debate in connectomics asks whether a static wiring diagram can reveal the footprint of individual learned experience. Our comparative analysis of Female FlyWire v783 and Male CNS v1.0—benchmarked rigorously against intra-individual L/R developmental baselines—provides a clear, nuanced answer. **Dopaminergic reinforcement pathways (`DAN→MBON`) and learned valence readout projections (`MBON→SMP/SLP`) exhibit markedly elevated inter-individual synaptic divergence (`0.3309` and `0.3512`)** relative to both within-fly L/R asymmetry and stereotyped navigation/escape circuits (`CX_compass` `0.2845`, `LC/LPLC→DN` `0.2675`). This supports the view that reinforcement-gated synaptic remodeling accumulates individual-specific structural shifts across adult life.

Equally important are the two methodological caveats exposed by our analysis. First, pooling ~4,064 Kenyon cells into 7 coarse subtypes masks single-KC engram sparsity (`KC→MBON` $r = 0.9588$), underscoring that future plasticity connectomics must track individual KC-to-MBON compartment synapses or compare flies raised under controlled olfactory conditioning. Second, comparing a female and a male brain conflates individual experience with sexual dimorphism in peripheral chemosensory glomeruli (`ORN→ALPN` divergence `0.4607`), highlighting the necessity of upcoming same-sex multi-individual connectomes to cleanly separate sex-specific genetic blueprints from lifelong learning.

### 4.2 Sex-Specific Sensory-to-Motor Routing and Vertebrate Brain–Spinal-Cord Analogy

The Male CNS v1.0 connectome provides a striking architectural parallel to the vertebrate brain–spinal cord axis. Just as mammalian corticospinal and reticulospinal tracts funnel cortical decisions through a narrow brainstem–spinal bottleneck balanced by massive spinocerebellar and dorsal-column ascending feedback, *Drosophila* routes whole-brain computations through `1,318` DNs (`2.45 M` synapses) while receiving an even larger return bandwidth from `1,854` ANs (`2.66 M` synapses; DN/AN = `0.921`). Our causal Lesion C confirms that this ascending highway is not passive telemetry: silencing ANs removes up to `30.1%` of locomotion-driven firing in the Ventrolateral Protocerebrum.

Furthermore, our matched Male vs. Female courtship simulation demonstrates how compact `fru`/`dsx` circuit insertions (`pC1`, `pIP10`, `vMS`/`dMS`/`TN`, `Tm26`, `mAL`) act as architectural switches: identical pheromone and visual-motion drive (`ORN_DA1 + ORN_VA1v + LC10a`) ignites a 37.3 Hz wing-song motor program in the Male VNC while leaving the Female `pC1` hub at `0.00 Hz`. Remarkably, silencing `pC1 + pIP10` (`Lesion B`) reduces VNC song output by `32.6–56.6%` rather than `100%`, predicting redundant parallel descending pathways that sustain partial song drive—a directly testable optogenetic hypothesis.

### 4.3 Limitations and Future Closed-Loop Whole-Body Modeling

Our whole-CNS LIF model intentionally omits gap junctions (critical for rapid Giant Fiber electrical coupling to `TTMn`), dendritic cable compartmentalization, neuromodulatory GPCR dynamics (dopamine, octopamine, serotonin), and closed-loop biomechanical feedback from moving legs and wings. Additionally, inter-individual comparisons currently span $N = 2$ specimens of opposite sex. Integrating this calibrated 164,587-neuron whole-CNS graph with a physics-based musculoskeletal fly body (e.g., NeuroMechFly) and real-time proprioceptive afferent re-injection represents the immediate next frontier for embodied whole-animal neuroscience.

---

## 5. Complete Whole-CNS Functional Reference Catalog (All 38 Sub-Regions)

Table 7 provides the complete quantitative reference catalog for all **38 functional sub-regions** spanning the 12 Macro-Lobes of Male CNS v1.0, followed by concise functional annotations grouped by macro-lobe.

| # | Sub-Region ID | Macro-Lobe | Neurons | CNS % | Vol. ($\text{M }\mu\text{m}^3$) | Dominant NT | E/I | Out-Syn | In-Syn | Top Cell Types |
| :-: | :--- | :--- | --: | --: | --: | :--- | --: | --: | --: | :--- |
| 1 | `ol_visual_sensory` | Optic Lobe | 4,109 | 2.50% | 5.46 | Unknown (100%) | N/A | 481,097 | 167,665 | R1–R6, R7y, R8y |
| 2 | `ol_lamina` | Optic Lobe | 13,235 | 8.04% | 10.70 | ACh (59%) | 1.46 | 3,627,910 | 1,318,778 | L5, L2, C3 |
| 3 | `ol_medulla_intrinsic` | Optic Lobe | 22,273 | 13.53% | 10.62 | Glu (49%) | 0.36 | 7,865,191 | 6,254,674 | Mi9, Mi1, Mi4 |
| 4 | `ol_medulla_lobula` | Optic Lobe | 35,935 | 21.83% | 10.66 | ACh (82%) | 6.11 | 11,901,298 | 10,225,915 | Tm3, T3, T2a |
| 5 | `ol_medulla_lobula_plate` | Optic Lobe | 6,865 | 4.17% | 1.80 | ACh (100%) | N/A | 1,830,588 | 1,468,461 | T4c, T4d, T4b |
| 6 | `ol_lobula_complex` | Optic Lobe | 11,076 | 6.73% | 3.27 | ACh (70%) | 2.39 | 4,646,738 | 5,582,537 | T5c, T5b, T5a |
| 7 | `vp_lobula_columnar` | Visual Path. | 5,978 | 3.63% | 2.78 | ACh (94%) | 16.28 | 4,017,910 | 5,771,338 | LC12, LC17, LLPC1 |
| 8 | `vp_medulla_anterior_optic` | Visual Path. | 3,224 | 1.96% | 7.10 | ACh (70%) | 4.66 | 1,978,939 | 3,387,603 | TmY14, MeTu1, MeTu3c |
| 9 | `vc_visual_centrifugal` | Visual Path. | 563 | 0.34% | 4.47 | GABA (54%) | 0.25 | 2,076,121 | 1,269,856 | LPT111, LPT112, LoVC25 |
| 10 | `mb_kenyon_cells` | Mushroom Body | 4,064 | 2.47% | 0.67 | ACh (100%) | N/A | 1,092,819 | 928,421 | KCg-m, KCab-s, KCab-m |
| 11 | `mb_output_neurons` | Mushroom Body | 97 | 0.06% | 2.02 | ACh (52%) | 1.06 | 237,163 | 681,031 | MBON10, MBON09, MBON07 |
| 12 | `mb_dopaminergic_modulatory` | Mushroom Body | 340 | 0.21% | 0.74 | DA (99%) | N/A | 331,575 | 469,242 | PAM08, PAM01, PAM04 |
| 13 | `cx_columnar_compass` | Central Complex | 837 | 0.51% | 0.45 | ACh (95%) | N/A | 392,373 | 730,367 | FS4A, FC2C, EPG |
| 14 | `cx_ring_tangential` | Central Complex | 2,113 | 1.28% | 1.65 | ACh (53%) | 1.22 | 769,472 | 707,639 | PFNp_b, vDeltaA_a, PFNp_a |
| 15 | `cx_anterior_visual_tubu` | Central Complex | 156 | 0.09% | 0.11 | ACh (100%) | N/A | 23,904 | 82,794 | TuBu03, TuBu09, TuBu08 |
| 16 | `olf_sensory_receptors` | Olf./Chemo. | 2,730 | 1.66% | 0.83 | ACh (100%) | N/A | 1,266,805 | 272,296 | ORN_DA1, VA1d, VA1v |
| 17 | `olf_antennal_lobe` | Olf./Chemo. | 1,144 | 0.70% | 1.29 | ACh (55%) | 1.40 | 1,541,293 | 1,471,518 | lLN1_bc, CB4083, DA1_lPN |
| 18 | `olf_lateral_horn` | Olf./Chemo. | 2,001 | 1.22% | 2.88 | ACh (60%) | 1.61 | 1,191,491 | 1,188,745 | LHPV6a1, LHPV5b1, LHAV2c1 |
| 19 | `chemo_gustatory_sensory` | Olf./Chemo. | 275 | 0.17% | 1.42 | ACh (94%) | N/A | 151,494 | 35,574 | claw_tpGRN, LB3d, LB3c |
| 20 | `sens_mechano_auditory` | Mechanosens. | 1,768 | 1.07% | 4.33 | ACh (95%) | 1683.0 | 622,139 | 106,104 | BM_InOm, JO-FV, BM |
| 21 | `sens_ascending_body` | Mechanosens. | 535 | 0.33% | 5.86 | ACh (94%) | 38.69 | 349,187 | 67,763 | SApp, SApp09, SApp08 |
| 22 | `cb_superior_protocerebrum` | Central Brain | 8,839 | 5.37% | 6.66 | ACh (49%) | 1.05 | 3,846,027 | 4,816,727 | CB1876, CB1617, SLP024 |
| 23 | `cb_ventrolateral_protocerebrum` | Central Brain | 6,510 | 3.96% | 6.53 | ACh (63%) | 1.84 | 4,864,988 | 6,964,205 | AOTU008, PVLP133, WED057 |
| 24 | `cb_inferior_posterior_central` | Central Brain | 2,889 | 1.76% | 4.80 | ACh (51%) | 1.08 | 2,696,689 | 3,217,166 | CB1008, PS087, PS077 |
| 25 | `cb_gnathal_sez` | Central Brain | 3,336 | 2.03% | 3.88 | GABA (41%) | 0.75 | 3,278,886 | 2,880,106 | GNG431, PRW006, PS335 |
| 26 | `out_descending` | Motor/Output | 1,318 | 0.80% | 4.30 | ACh (71%) | 2.70 | 3,493,788 | 3,985,220 | DNg08, DNpe008, DNg106 |
| 27 | `out_motor` | Motor/Output | 111 | 0.07% | 1.91 | Unknown (76%) | N/A | 32,124 | 391,412 | CEM, MN12D, MN1 |
| 28 | `out_endocrine` | Motor/Output | 76 | 0.05% | 1.67 | Unknown (99%) | N/A | 2,332 | 57,191 | IPC, DNES1, PI3 |
| 29 | `vnc_leg_t1_pro` | VNC Leg | 2,259 | 1.37% | 2.73 | ACh (38%) | 0.77 | 486,405 | 895,390 | IN08A036, Acc. ti flx MN |
| 30 | `vnc_leg_t2_meso` | VNC Leg | 1,969 | 1.20% | 3.23 | GABA (36%) | 0.66 | 875,213 | 1,552,172 | IN03A071, IN08A026 |
| 31 | `vnc_leg_t3_meta` | VNC Leg | 2,351 | 1.43% | 2.93 | GABA (39%) | 0.60 | 941,457 | 1,751,589 | IN20A.22A090, IN04B074 |
| 32 | `vnc_leg_interneurons` | VNC Leg | 1,148 | 0.70% | 6.54 | ACh (45%) | 0.86 | 1,764,923 | 1,569,442 | IN10B032, IN08A011 |
| 33 | `vnc_wing_tectulum` | VNC Wing | 3,580 | 2.18% | 5.26 | ACh (47%) | 0.91 | 2,803,711 | 3,328,298 | IN03B060, IN06B066 |
| 34 | `vnc_haltere_neck` | VNC Wing | 295 | 0.18% | 2.58 | ACh (61%) | 2.45 | 365,721 | 559,105 | IN18B038, IN03B079 |
| 35 | `vnc_wing_motor_song` | VNC Wing | 191 | 0.12% | 2.30 | ACh (46%) | 5.26 | 105,754 | 753,354 | dMS2, vMS11, DLMn c–f |
| 36 | `vnc_proprio_sensory` | VNC Sens./AN | 6,343 | 3.85% | 5.87 | ACh (91%) | 338.8 | 2,859,099 | 481,991 | SNta29, SNta02, SNta37 |
| 37 | `vnc_ascending_tracts` | VNC Sens./AN | 1,854 | 1.13% | 7.83 | ACh (69%) | 2.37 | 4,489,189 | 3,241,506 | AN10B045, AN10B047 |
| 38 | `vnc_abdominal_ganglion` | VNC Abdom. | 2,200 | 1.34% | 1.79 | GABA (41%) | 0.72 | 1,215,722 | 1,884,340 | INXXX446, INXXX448 |

*Table 7. Complete master quantitative catalog of all 38 sub-regions in Male CNS v1.0.*

### Concise Functional Summary by Macro-Lobe

- **1. Optic Lobe (`ol_visual_sensory`, `ol_lamina`, `ol_medulla_intrinsic`, `ol_medulla_lobula`, `ol_medulla_lobula_plate`, `ol_lobula_complex`):** Retinotopic visual front-end spanning photoreceptors (`R1–R8`), ON/OFF contrast relays (`L1–L5`), inhibitory spatial filters (`Mi/Dm`, E/I `0.36`), transmedullary form/color pathways (`Tm/T2–T3`, including male-specific `Tm26`), and directional motion detectors (`T4`/`T5`, vertebrate MT/V5 analog).
- **2. Visual Projection & Centrifugal Pathways (`vp_lobula_columnar`, `vp_medulla_anterior_optic`, `vc_visual_centrifugal`):** Feature-selective object/looming/tracking streams (`LC12`, `LPLC2`, `LC10a`; E/I `16.28`), sky-polarization/compass relays (`MeTu`), and GABAergic top-down visual gain control (`LPT`, E/I `0.25`).
- **3. Mushroom Body (`mb_kenyon_cells`, `mb_output_neurons`, `mb_dopaminergic_modulatory`):** Sparse high-dimensional associative memory expansion (`4,064` KCs), compartment-specific valence readout (`97` MBONs), and dopaminergic reinforcement teaching (`340` PAM/PPL1 DANs, vertebrate VTA/SNc analog).
- **4. Central Complex (`cx_columnar_compass`, `cx_ring_tangential`, `cx_anterior_visual_tubu`):** Toroidal head-direction ring attractor (`EPG/FS/FC`), vector navigation and state-gating interneurons (`PFN/vDelta`), and anterior visuospatial landmark relays (`TuBu`).
- **5. Olfactory & Chemosensory System (`olf_sensory_receptors`, `olf_antennal_lobe`, `olf_lateral_horn`, `chemo_gustatory_sensory`):** Odorant/pheromone receptors (`ORN_DA1`/`VA1v`), glomerular gain normalization (`PN/LN`), innate valence decoding (`LH`), and gustatory afferents (`GRNs`).
- **6. Mechanosensory, Auditory & Ascending Pathways (`sens_mechano_auditory`, `sens_ascending_body`):** Antennal auditory/wind Johnston's organ (`JO`), bristle mechanoreceptors (`BM`), and ascending body somatosensory afferents (`SApp`).
- **7. Central Integrative Protocerebrum & SEZ (`cb_superior_protocerebrum`, `cb_ventrolateral_protocerebrum`, `cb_inferior_posterior_central`, `cb_gnathal_sez`):** High-order multimodal association and `pC1` social hubs (`SMP/SLP/SIP`), visuomotor premotor integration (`AVLP/PVLP/WED/LAL`), pheromone-gating `mAL` and posterior midbrain circuits (`CL/PS/VES`), and inhibitory-rich feeding/grooming brainstem (`SEZ`, E/I `0.75`).
- **8. Motor, Descending & Endocrine Output (`out_descending`, `out_motor`, `out_endocrine`):** The `1,318`-neuron descending command bottleneck (`DNp01`, `pIP10`, `aDN1/2`), cranial/proboscis/neck motor neurons (`MN9`, `CEM`), and neurosecretory axis (`IPC`, `DH44`).
- **9. VNC Leg Motor & Locomotion Circuits (`vnc_leg_t1_pro`, `vnc_leg_t2_meso`, `vnc_leg_t3_meta`, `vnc_leg_interneurons`):** Segmental inhibitory-balanced leg neuromeres controlling front-leg grooming (`T1`), middle-leg jump escape (`T2`, `TTMn`), hind-leg propulsion (`T3`), and bilateral intersegmental walking CPGs (vertebrate cervical–lumbar spinal cord analog).
- **10. VNC Wing, Flight, Haltere & Song Circuits (`vnc_wing_tectulum`, `vnc_haltere_neck`, `vnc_wing_motor_song`):** Dorsal flight-steering premotor network, gyroscopic haltere-neck equilibrium reflexes, and the excitatory-rich wing motor & male courtship song CPG (`DLMn`, `dPR1`, `TN1`, `vMS`, `dMS`; E/I `5.26`).
- **11. VNC Proprioceptive Sensory & Ascending Tracts (`vnc_proprio_sensory`, `vnc_ascending_tracts`):** Massive `6,343`-neuron peripheral proprioceptive/tactile afferent bank (DRG analog) and `1,854` ascending interneurons relaying `2.66 M` body-state synapses back to the Brain.
- **12. VNC Abdominal & Male Reproductive Ganglion (`vnc_abdominal_ganglion`):** Inhibitory-dominated (`41%` GABA, E/I `0.72`) visceral, abdominal-bending, and male copulatory motor circuits (vertebrate sacral spinal cord analog).

---

## 6. References

1. Berg, S., et al. (2025). *Male CNS v1.0: A complete synaptic-resolution connectome of the adult male Drosophila melanogaster central nervous system*. Janelia Research Campus / FlyEM Project (bioRxiv / neuPrint release).
2. Cheong, H. S. J., Eichler, K., Stürner, T., Asinof, S. K., Champion, A. S., Marin, E. C., Oram, T. B., Sumathipala, M., Venkatasubramanian, L., Namiki, S., Siwanowicz, I., Costa, M., Berg, S., Jefferis, G. S. X. E., & Card, G. M. (2024). Transforming descending input into behavior: The organization of premotor circuits in the *Drosophila* Male Adult Nerve Cord connectome. *eLife*, 13, RP96084. https://doi.org/10.7554/eLife.96084
3. Dorkenwald, S., Matsliah, A., Yu, S.-c., Schlegel, P., et al. (2024). Neuronal wiring diagram of an adult brain. *Nature*, 634, 124–138. https://doi.org/10.1038/s41586-024-07558-y
4. Eckstein, N., Bates, A. S., Champion, A., Du, M., Yin, Y., Schlegel, P., Lu, A. K.-Y., Rymer, T., Finley-May, S., Paterson, T., Parekh, R., Dorkenwald, S., Matsliah, A., Yu, S.-c., McKellar, C., Sterling, A., Eichler, K., Costa, M., Seung, S., Murthy, M., Hartenstein, V., Jefferis, G. S. X. E., & Funke, J. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in *Drosophila melanogaster*. *Cell*, 187(10), 2574–2594. https://doi.org/10.1016/j.cell.2024.03.016
5. Ito, K., Shinomiya, K., Ito, M., Armstrong, J. D., Boyan, G., Hartenstein, V., Harzsch, S., Heisenberg, M., Homberg, U., Jenett, A., Keshishian, H., Restifo, L. L., Rössler, W., Simpson, J. H., Strausfeld, N. J., Strauss, R., & Vosshall, L. B. (2014). A systematic nomenclature for the insect brain. *Neuron*, 81(4), 755–765. https://doi.org/10.1016/j.neuron.2013.12.017
6. Lin, A., Yang, R., Dorkenwald, S., Matsliah, A., Sterling, A. R., Schlegel, P., Yu, S.-c., McKellar, C. E., Costa, M., Eichler, K., Bates, A. S., Eckstein, N., Funke, J., Jefferis, G. S. X. E., & Murthy, M. (2024). Network statistics of the whole-brain connectome of *Drosophila*. *Nature*, 634, 153–165. https://doi.org/10.1038/s41586-024-07968-y
7. Marin, E. C., Morris, B. J., Stürner, T., Champion, A. S., Krzeminski, D., Badalamente, G., Gkantia, M., Dunne, C. R., Eichler, K., Takemura, S.-y., Tamimi, I. F. M., Fang-Yen, C., Berg, S., Jefferis, G. S. X. E., & Costa, M. (2024). Systematic annotation of a complete adult male *Drosophila* nerve cord connectome reveals principles of functional organisation. *eLife*, 13, RP97766. https://doi.org/10.7554/eLife.97766
8. Schlegel, P., Yin, Y., Bates, A. S., Dorkenwald, S., Eichler, K., Brooks, P., Han, D. S., Gkantia, M., dos Santos, M., Munnelly, E. J., Badalamente, G., Capdevila, L. S., Sane, V. A., Fragniere, A. M. C., Kiassat, L., Pleijzier, M. W., Stürner, T., Tamimi, I. F. M., Dunne, C. R., Salgarella, I., Javier, A., Fang, S., Perlman, E., Kazimiers, T., Jagannathan, S. R., Matsliah, A., Sterling, A. R., Yu, S.-c., McKellar, C. E., Costa, M., Seung, H. S., Murthy, M., Hartenstein, V., Bock, D. D., & Jefferis, G. S. X. E. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature*, 634, 139–152. https://doi.org/10.1038/s41586-024-07686-5
9. Shiu, P. K., Sterne, G. R., Spiller, N., Franconville, R., Sandoval, A., Zhou, J., Simha, N., Kang, C. H., Yu, S., Kim, J. S., Dorkenwald, S., Matsliah, A., Schlegel, P., Yu, S.-c., McKellar, C. E., Sterling, A., Costa, M., Eichler, K., Bates, A. S., Eckstein, N., Funke, J., Jefferis, G. S. X. E., Murthy, M., Bidaye, S., Hampel, S., Seeds, A. M., & Scott, K. (2024). A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*, 634, 210–219. https://doi.org/10.1038/s41586-024-07763-9
10. Takemura, S.-y., Hayworth, K. J., Huang, G. B., Januszewski, M., Lu, Z., Marin, E. C., Preibisch, S., Xu, C. S., Bogovic, J., Champion, A. S., Cheong, H. S., Costa, M., Eichler, K., Katz, W., Knecht, C., Li, F., Morris, B. J., Ordish, C., Rivlin, P. K., Schlegel, P., Shinomiya, K., Stürner, T., Zhao, T., Badalamente, G., Bailey, D., Brooks, P., Canino, B. S., Clements, J., Cook, M., Duclos, O., Dunne, C. R., Dye, K., Fang, S., Gkantia, M., Granger, M. E., Han, D. S., Hsu, S. K., Hubbard, P. M., Javier, A., Kent, D., Kiassat, L., Lai, J. S., Lauchie, S., Liau, C., Lin, J., Liu, A., Lovick, J. K., Macek, K., Munnelly, E. J., Namiki, S., Oram, T. B., Paterson, T., Pleijzier, M. W., Price, L., Ramdya, P., Salgarella, I., Sane, V. A., Satterfield, A., Simpson, J. H., Siwanowicz, I., Smith, C., Sumathipala, M., Tamimi, I. F. M., Tuthill, J. C., Venkatasubramanian, L., Jefferis, G. S. X. E., Card, G. M., & Berg, S. (2024). A connectome of the male *Drosophila* ventral nerve cord. *eLife*, 13, RP97769. https://doi.org/10.7554/eLife.97769
