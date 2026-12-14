"""
Whole-Brain Anatomical & Graph-Theoretic Parcellation for FlyWire v783
(Drosophila melanogaster, 139,248 neurons, 15,091,983 synaptic connections).

Outputs (written to `FLYWIRE_ATLAS_DATA_DIR`, default `./data/brain_atlas`):
  - flywire_v783_neurons_parcellated.parquet
  - flywire_v783_connectome_stats.json
  - index.json

Usage:
  python -m BrainAtlas.parcellation
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .atlas_schema import (
    AtlasIndex,
    AtlasIndexEntry,
    BrainAtlasManifest,
    BrainRegionSpec,
    CoordinateSystemSpec,
    MacroLobeSpec,
    TractSpec,
)

# ---------------------------------------------------------------------------
# Default paths (configurable via FLYWIRE_ATLAS_DATA_DIR / FLYWIRE_RAW_DATA_DIR)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("FLYWIRE_ATLAS_DATA_DIR", str(REPO_ROOT / "data")))
DEFAULT_ANNOTATIONS_TSV = Path(
    os.environ.get("FLYWIRE_ANNOTATIONS_TSV", str(DATA_ROOT / "flywire" / "flywire_neuron_annotations.tsv"))
)
DEFAULT_CONNECTIVITY_PARQUET = Path(
    os.environ.get(
        "FLYWIRE_CONNECTIVITY_PARQUET",
        str(DATA_ROOT / "flywire" / "Connectivity_783.parquet"),
    )
)
DEFAULT_COMPLETENESS_CSV = Path(
    os.environ.get(
        "FLYWIRE_COMPLETENESS_CSV",
        str(DATA_ROOT / "flywire" / "Completeness_783.csv"),
    )
)
DEFAULT_OUTPUT_DIR = Path(os.environ.get("FLYWIRE_OUTPUT_DIR", str(DATA_ROOT / "brain_atlas")))

# FAFB v783 voxel dimensions in micrometers (nm -> um)
VOXEL_UM = (0.004, 0.004, 0.040)

# ---------------------------------------------------------------------------
# 2-Level Anatomical Hierarchy Metadata (8 Macro-Lobes, 29 Sub-Regions)
# ---------------------------------------------------------------------------
MACRO_LOBE_METADATA: List[Dict[str, str]] = [
    {
        "id": "optic_lobe",
        "name_en": "Optic Lobe",
        "name_pt": "Lobo Óptico (Processamento Visual)",
        "color_hex": "#38BDF8",
        "description_pt": (
            "Sistema visual periférico e intermediário responsável por capturar luz, contraste, cor, "
            "bordas locais e fluxo óptico de movimento em alta velocidade nas camadas Lâmina, Medula, Lóbula e Placa da Lóbula."
        ),
        "human_analogy_pt": "Retina e Córtex Visual Primário/Associativo (Lobo Occipital, áreas V1–V5/MT)",
        "human_analogy_en": "Retina & Occipital Visual Cortex (V1–V5/MT)",
    },
    {
        "id": "visual_pathways",
        "name_en": "Visual Projection & Centrifugal Pathways",
        "name_pt": "Vias de Projeção e Retorno Visual",
        "color_hex": "#0EA5E9",
        "description_pt": (
            "Feixes de longa distância que comprimem características visuais (objetos, aproximação/ameaça, "
            "bússola celeste) do Lobo Óptico para o cérebro central, além de vias centrífugas de atenção e modulação."
        ),
        "human_analogy_pt": "Pulvinar Talâmico, Radiação Óptica e Vias Visuais Dorsal/Ventral",
        "human_analogy_en": "Pulvinar, Optic Radiation & Dorsal/Ventral Visual Streams",
    },
    {
        "id": "mushroom_body",
        "name_en": "Mushroom Body",
        "name_pt": "Corpo Cogumelo (Aprendizado Associativo e Memória)",
        "color_hex": "#F59E0B",
        "description_pt": (
            "Centro de aprendizado associativo e memória de longo prazo. Expande estímulos sensoriais em códigos "
            "esparsos (células de Kenyon) e ajusta pesos sinápticos via sinais dopaminérgicos de recompensa e punição."
        ),
        "human_analogy_pt": "Hipocampo, Córtex Associativo e Estriado (Memória Associativa e Reforço)",
        "human_analogy_en": "Hippocampus, Associative Cortex & Striatum",
    },
    {
        "id": "central_complex",
        "name_en": "Central Complex",
        "name_pt": "Complexo Central (Navegação Espacial e Bússola)",
        "color_hex": "#A855F7",
        "description_pt": (
            "Circuito em anel e colunas na linha média do cérebro que mantém uma bússola interna de orientação "
            "espacial, integra vetores de deslocamento e traduz metas de navegação em comandos de direção."
        ),
        "human_analogy_pt": "Gânglios da Base, Córtex Parietal Posterior e Sistema de Células de Direção",
        "human_analogy_en": "Basal Ganglia, Posterior Parietal Cortex & Head-Direction System",
    },
    {
        "id": "olfactory_chemosensory",
        "name_en": "Olfactory & Chemosensory System",
        "name_pt": "Sistema Olfativo, Gustativo e Quimiossensorial",
        "color_hex": "#10B981",
        "description_pt": (
            "Processa odores, feromônios, umidade, temperatura e paladar desde os receptores periféricos até "
            "os glomérulos do Lobo Antenal e o Corno Lateral (respostas inatas de atração e aversão)."
        ),
        "human_analogy_pt": "Bulbo Olfatório, Córtex Piriforme, Amígdala (Valência Inata) e Ínsula Gustativa",
        "human_analogy_en": "Olfactory Bulb, Piriform Cortex, Amygdala & Gustatory Insula",
    },
    {
        "id": "mechanosensory_multimodal",
        "name_en": "Mechanosensory, Auditory & Ascending Pathways",
        "name_pt": "Sistema Mecanossensorial, Auditivo e Vias Ascendentes",
        "color_hex": "#EC4899",
        "description_pt": (
            "Integra tato (cerdas da cabeça e olhos), audição e gravidade/vento (Órgão de Johnston) e sinais "
            "ascendentes do corpo (pernas, asas e propriocepção vindos do cordão nervoso ventral)."
        ),
        "human_analogy_pt": "Córtex Somatossensorial, Auditivo/Vestibular e Trato Espinotalâmico Ascendente",
        "human_analogy_en": "Somatosensory/Auditory/Vestibular Cortex & Ascending Spinal Tracts",
    },
    {
        "id": "central_protocerebrum",
        "name_en": "Central Integrative Protocerebrum & SEZ",
        "name_pt": "Protocérebro Integrativo e Zona Subesofágica (SEZ)",
        "color_hex": "#6366F1",
        "description_pt": (
            "Grande núcleo integrativo multimodal do cérebro central onde convergem memória, visão, olfato, "
            "estado interno e controle motor fino (alimentação, limpeza e seleção de ações)."
        ),
        "human_analogy_pt": "Córtex Pré-Frontal/Associativo Multimodal, Tálamo e Tronco Encefálico Integrativo",
        "human_analogy_en": "Prefrontal/Multimodal Association Cortex, Thalamus & Brainstem",
    },
    {
        "id": "motor_output_endocrine",
        "name_en": "Motor, Descending & Endocrine Output",
        "name_pt": "Saída Motora, Neurônios Descendentes e Sistema Endócrino",
        "color_hex": "#EF4444",
        "description_pt": (
            "Camada executiva final do cérebro: neurônios descendentes de comando para o corpo (caminhar, voar, "
            "fugir), neurônios motores cranianos (probóscide, antenas, pescoço) e células neurossecretoras hormonais."
        ),
        "human_analogy_pt": "Córtex Motor / Trato Corticoespinhal, Núcleos Motores Cranianos e Hipotálamo/Hipófise",
        "human_analogy_en": "Motor Cortex / Corticospinal Tract, Cranial Motor Nuclei & Hypothalamus/Pituitary",
    },
]

REGION_METADATA: List[Dict[str, str]] = [
    # --- 1. Optic Lobe ---
    {
        "id": "ol_visual_sensory",
        "macro_lobe_id": "optic_lobe",
        "name_en": "Visual Photoreceptors & Ocellar Sensory",
        "name_pt": "Fotorreceptores Visuais e Ocelares",
        "color_hex": "#7DD3FC",
        "description_pt": "Neurônios sensoriais visuais primários (fotorreceptores R1–R8, área da borda dorsal e ocelos) que convertem fótons em sinais elétricos.",
        "human_analogy_pt": "Cones e Bastonetes da Retina",
        "human_analogy_en": "Retinal Photoreceptors (Rods & Cones)",
    },
    {
        "id": "ol_lamina",
        "macro_lobe_id": "optic_lobe",
        "name_en": "Lamina & Lamina-Medulla Relay",
        "name_pt": "Lâmina e Relé Lâmina–Medula",
        "color_hex": "#38BDF8",
        "description_pt": "Primeira camada sináptica visual (L1–L5 e vias LA↔ME); realiza filtragem de contraste temporal e separa canais ON/OFF.",
        "human_analogy_pt": "Células Bipolares e Horizontais da Retina",
        "human_analogy_en": "Retinal Bipolar & Horizontal Cells",
    },
    {
        "id": "ol_medulla_intrinsic",
        "macro_lobe_id": "optic_lobe",
        "name_en": "Medulla Intrinsic Interneurons",
        "name_pt": "Interneurônios Intrínsecos da Medula",
        "color_hex": "#0284C7",
        "description_pt": "Rede densa de neurônios locais da Medula (Mi, Dm, Pm) que processam luminância, cor, adaptação espacial e bordas locais.",
        "human_analogy_pt": "Camadas Iniciais do Córtex Visual V1 e Células Amácrinas",
        "human_analogy_en": "Early V1 Local Circuits & Retinal Amacrine Cells",
    },
    {
        "id": "ol_medulla_lobula",
        "macro_lobe_id": "optic_lobe",
        "name_en": "Medulla-to-Lobula Transmedullary Pathways",
        "name_pt": "Vias Transmedulares Medula–Lóbula",
        "color_hex": "#0369A1",
        "description_pt": "Maior população retinotópica do cérebro (Tm, TmY); extrai formas, cor e objetos levando informação colunar da Medula para a Lóbula.",
        "human_analogy_pt": "Vias V1 → V2/V4 de Extração de Formas e Objetos",
        "human_analogy_en": "V1 → V2/V4 Form & Feature Extraction Pathways",
    },
    {
        "id": "ol_medulla_lobula_plate",
        "macro_lobe_id": "optic_lobe",
        "name_en": "Medulla-to-Lobula Plate Motion Pathways",
        "name_pt": "Vias de Movimento Medula–Placa da Lóbula",
        "color_hex": "#0EA5E9",
        "description_pt": "Detectores elementares de movimento (T4 e circuitos associados) que calculam direção local de fluxo óptico e velocidade visual.",
        "human_analogy_pt": "Área Visual MT/V5 (Detecção de Movimento Direcional)",
        "human_analogy_en": "Visual Area MT/V5 (Directional Motion Detection)",
    },
    {
        "id": "ol_lobula_complex",
        "macro_lobe_id": "optic_lobe",
        "name_en": "Lobula & Lobula Plate Complex",
        "name_pt": "Complexo Lóbula e Placa da Lóbula",
        "color_hex": "#075985",
        "description_pt": "Estágio avançado do Lobo Óptico (T5, neurônios locais de Lóbula/Placa e conexões bilaterais) para integração de movimento amplo e figura-fundo.",
        "human_analogy_pt": "Áreas Visuais Associativas MST / V4–IT",
        "human_analogy_en": "Higher Visual Areas MST / V4–IT",
    },
    # --- 2. Visual Projection & Centrifugal ---
    {
        "id": "vp_lobula_columnar",
        "macro_lobe_id": "visual_pathways",
        "name_en": "Lobula & Lobula Plate Projection Neurons",
        "name_pt": "Neurônios de Projeção da Lóbula (LC / LPLC)",
        "color_hex": "#22D3EE",
        "description_pt": "Detectores especializados (LC, LPLC, LPC, LLPC, LPT) que comprimem o campo visual em sinais comportamentais como fuga de ameaça, perseguição e fluxo óptico.",
        "human_analogy_pt": "Colículo Superior e Via Dorsal/Ventral de Características Visuais",
        "human_analogy_en": "Superior Colliculus & Feature-Selective Visual Streams",
    },
    {
        "id": "vp_medulla_anterior_optic",
        "macro_lobe_id": "visual_pathways",
        "name_en": "Medulla & Anterior Optic Tubercle Projections",
        "name_pt": "Projeções da Medula e Tubérculo Óptico Anterior",
        "color_hex": "#06B6D4",
        "description_pt": "Vias MeTu, MTe e aMe que levam informação de luz polarizada, posição solar, cor e ritmo circadiano da Medula para o Tubérculo Óptico Anterior.",
        "human_analogy_pt": "Via Retino-Hipotalâmica e Projeções Visuais ao Pulvinar",
        "human_analogy_en": "Retinohypothalamic & Pulvinar Visual Projections",
    },
    {
        "id": "vc_visual_centrifugal",
        "macro_lobe_id": "visual_pathways",
        "name_en": "Visual Centrifugal Feedback Neurons",
        "name_pt": "Neurônios Visuais Centrífugos (Feedback)",
        "color_hex": "#67E8F9",
        "description_pt": "Vias descendentes do cérebro central de volta para o Lobo Óptico, modulando ganho visual conforme estado motor, atenção e cópia eferente.",
        "human_analogy_pt": "Feedback Corticotalâmico e Modulação Atencional Top-Down",
        "human_analogy_en": "Corticothalamic Feedback & Top-Down Visual Attention",
    },
    # --- 3. Mushroom Body ---
    {
        "id": "mb_kenyon_cells",
        "macro_lobe_id": "mushroom_body",
        "name_en": "Kenyon Cells (Sparse Memory Expansion)",
        "name_pt": "Células de Kenyon (Expansão Esparsa de Memória)",
        "color_hex": "#F59E0B",
        "description_pt": "Mais de 5.000 neurônios intrínsecos (subtipos α/β, α'/β' e γ) que criam representações esparsas de odores e contextos para armazenamento sem interferência.",
        "human_analogy_pt": "Giro Denteado e Células Granulares do Hipocampo/Cerebelo",
        "human_analogy_en": "Hippocampal Dentate Gyrus & Cerebellar Granule Layer",
    },
    {
        "id": "mb_output_neurons",
        "macro_lobe_id": "mushroom_body",
        "name_en": "Mushroom Body Output Neurons (MBONs)",
        "name_pt": "Neurônios de Saída do Corpo Cogumelo (MBONs)",
        "color_hex": "#D97706",
        "description_pt": "Pequeno conjunto de neurônios de leitura que integram milhares de sinapses plásticas das Células de Kenyon para guiar aproximação ou evitação aprendida.",
        "human_analogy_pt": "Subículo / Saída Hipocampal e Neurônios de Valor no Estriado",
        "human_analogy_en": "Hippocampal Output (CA1/Subiculum) & Striatal Value Readout",
    },
    {
        "id": "mb_dopaminergic_modulatory",
        "macro_lobe_id": "mushroom_body",
        "name_en": "Dopaminergic & Modulatory Inputs (DANs / MBINs)",
        "name_pt": "Entradas Dopaminérgicas e Modulatórias (DANs / MBINs)",
        "color_hex": "#FBBF24",
        "description_pt": "Neurônios dopaminérgicos (PAM e PPL1) e modulatórios que injetam sinais de recompensa, punição e novidade para reescrever memórias nos lobos do Corpo Cogumelo.",
        "human_analogy_pt": "Área Tegmentar Ventral (VTA) e Substância Negra (Erro de Predição Dopaminérgico)",
        "human_analogy_en": "VTA / Substantia Nigra Dopaminergic Reinforcement System",
    },
    # --- 4. Central Complex ---
    {
        "id": "cx_columnar_compass",
        "macro_lobe_id": "central_complex",
        "name_en": "Central Complex Columnar Compass & Vector Neurons",
        "name_pt": "Neurônios Colunares de Bússola e Vetor (CX)",
        "color_hex": "#A855F7",
        "description_pt": "Neurônios colunares (EPG, PFL, PFN, hDelta) que implementam um atrator em anel para direção da cabeça, integração de trajetória e vetores de navegação.",
        "human_analogy_pt": "Células de Direção da Cabeça (Head-Direction) e Córtex Entorrinal",
        "human_analogy_en": "Head-Direction Cells & Entorhinal Path Integration Network",
    },
    {
        "id": "cx_ring_tangential",
        "macro_lobe_id": "central_complex",
        "name_en": "Central Complex Ring & Tangential Context Neurons",
        "name_pt": "Neurônios em Anel e Tangenciais do Complexo Central",
        "color_hex": "#9333EA",
        "description_pt": "Neurônios em anel (Corpo Elipsoide) e tangenciais (Corpo em Leque) que ancoram a bússola em marcos visuais/táteis e regulam sono, vigília e metas.",
        "human_analogy_pt": "Gânglios da Base (Seleção de Ação) e Circuitos de Estado Vigília/Sono",
        "human_analogy_en": "Basal Ganglia Action Gating & Sleep/State Circuits",
    },
    {
        "id": "cx_anterior_visual_tubu",
        "macro_lobe_id": "central_complex",
        "name_en": "Anterior Visual Pathway (TuBu Relay)",
        "name_pt": "Via Visual Anterior (Relé TuBu)",
        "color_hex": "#C084FC",
        "description_pt": "Neurônios TuBu que conectam o Tubérculo Óptico Anterior ao Bulbo, alimentando os neurônios em anel do Complexo Central com marcos visuais do ambiente.",
        "human_analogy_pt": "Relé Talâmico Visual-Espacial para o Sistema de Navegação",
        "human_analogy_en": "Visuospatial Thalamic Relay to Head-Direction System",
    },
    # --- 5. Olfactory & Chemosensory ---
    {
        "id": "olf_sensory_receptors",
        "macro_lobe_id": "olfactory_chemosensory",
        "name_en": "Olfactory, Hygrosensory & Thermosensory Receptors",
        "name_pt": "Receptores Olfativos, de Umidade e Temperatura",
        "color_hex": "#34D399",
        "description_pt": "Axônios sensoriais das antenas e palpos maxilares que detectam moléculas voláteis, feromônios, umidade e variações térmicas.",
        "human_analogy_pt": "Epitélio Olfatório (Neurônios Receptores Olfativos)",
        "human_analogy_en": "Olfactory Epithelium Sensory Neurons",
    },
    {
        "id": "olf_antennal_lobe",
        "macro_lobe_id": "olfactory_chemosensory",
        "name_en": "Antennal Lobe (Projection & Local Interneurons)",
        "name_pt": "Lobo Antenal (Neurônios de Projeção e Locais)",
        "color_hex": "#10B981",
        "description_pt": "Glomérulos olfativos com interneurônios locais (ALLN) para normalização de ganho e neurônios de projeção (ALPN) que enviam odores ao Corpo Cogumelo e Corno Lateral.",
        "human_analogy_pt": "Bulbo Olfatório (Glomérulos, Células Mitrais e Granulares)",
        "human_analogy_en": "Olfactory Bulb (Glomeruli, Mitral & Local Interneurons)",
    },
    {
        "id": "olf_lateral_horn",
        "macro_lobe_id": "olfactory_chemosensory",
        "name_en": "Lateral Horn (Innate Odor Valence)",
        "name_pt": "Corno Lateral (Valência Olfativa Inata)",
        "color_hex": "#059669",
        "description_pt": "Centro de processamento olfativo inato (LHLN, LHCENT e neurônios de saída LHAV/LHPV/LHAD/LHPD) que dispara respostas rápidas de atração, aversão e corte.",
        "human_analogy_pt": "Amígdala Cortical e Córtex Piriforme (Respostas Inatas a Odores)",
        "human_analogy_en": "Cortical Amygdala & Piriform Cortex (Innate Valence)",
    },
    {
        "id": "chemo_gustatory_sensory",
        "macro_lobe_id": "olfactory_chemosensory",
        "name_en": "Gustatory Sensory Afferents",
        "name_pt": "Aferentes Sensoriais Gustativos",
        "color_hex": "#6EE7B7",
        "description_pt": "Receptores de paladar (açúcar, água, amargo, sal e feromônios de contato) que se projetam diretamente na Zona Subesofágica (SEZ).",
        "human_analogy_pt": "Núcleo do Trato Solitário e Córtex Gustativo Primário (Ínsula)",
        "human_analogy_en": "Nucleus of the Solitary Tract & Primary Gustatory Cortex",
    },
    # --- 6. Mechanosensory, Auditory & Ascending ---
    {
        "id": "sens_mechano_auditory",
        "macro_lobe_id": "mechanosensory_multimodal",
        "name_en": "Mechanosensory, Auditory & Wind/Gravity Afferents",
        "name_pt": "Aferentes Mecanossensoriais, Auditivos e de Vento/Gravidade",
        "color_hex": "#F472B6",
        "description_pt": "Sensores de cerdas da cabeça/olhos, limpeza (grooming) e Órgão de Johnston (audição de canto de corte, direção do vento e gravidade).",
        "human_analogy_pt": "Núcleos Cocleares/Vestibulares e Aferentes Trigeminais Táteis",
        "human_analogy_en": "Cochlear/Vestibular Nuclei & Trigeminal Mechanoreceptors",
    },
    {
        "id": "sens_ascending_body",
        "macro_lobe_id": "mechanosensory_multimodal",
        "name_en": "Body Sensory Ascending Afferents",
        "name_pt": "Aferentes Sensoriais Ascendentes do Corpo",
        "color_hex": "#EC4899",
        "description_pt": "Projeções sensoriais diretas que sobem do cordão nervoso ventral (tórax, pernas e asas) levando propriocepção e tato corporal ao cérebro.",
        "human_analogy_pt": "Trato Espinotalâmico e Coluna Dorsal (Propriocepção Corporal)",
        "human_analogy_en": "Dorsal Column & Spinothalamic Sensory Tracts",
    },
    {
        "id": "cb_ascending_interneurons",
        "macro_lobe_id": "mechanosensory_multimodal",
        "name_en": "Ascending Interneurons (VNC-to-Brain Feedback)",
        "name_pt": "Interneurônios Ascendentes (Feedback Corpo→Cérebro)",
        "color_hex": "#DB2777",
        "description_pt": "Interneurônios que informam ao cérebro o estado comportamental atual do corpo (marcha, voo, postura das pernas) para fechar o ciclo sensório-motor.",
        "human_analogy_pt": "Vias Espinocerebelares e Feedback Proprioceptivo Ascendente",
        "human_analogy_en": "Spinocerebellar & Ascending Motor-State Feedback Tracts",
    },
    # --- 7. Central Integrative Protocerebrum & SEZ ---
    {
        "id": "cb_superior_protocerebrum",
        "macro_lobe_id": "central_protocerebrum",
        "name_en": "Superior Protocerebrum (SMP / SLP / SIP / Dorsal Central)",
        "name_pt": "Protocérebro Superior (SMP / SLP / SIP / Dorsal)",
        "color_hex": "#818CF8",
        "description_pt": "Região dorsal integrativa onde convergem saídas do Corpo Cogumelo (MBONs), Corno Lateral e Complexo Central para tomada de decisão e valência aprendida.",
        "human_analogy_pt": "Córtex Pré-Frontal e Córtex Associativo Multimodal",
        "human_analogy_en": "Prefrontal & High-Order Multimodal Association Cortex",
    },
    {
        "id": "cb_ventrolateral_protocerebrum",
        "macro_lobe_id": "central_protocerebrum",
        "name_en": "Ventrolateral & Lateral Protocerebrum (AVLP / PVLP / PLP / WED / LAL)",
        "name_pt": "Protocérebro Ventrolateral e Lateral (AVLP / PVLP / WED / LAL)",
        "color_hex": "#6366F1",
        "description_pt": "Hub multimodal de integração visuomotora (alvo das vias LC), auditiva-mecanossensorial (Wedge) e pré-motora de direção (Lateral Accessory Lobe).",
        "human_analogy_pt": "Córtex Parietal Associativo, Tálamo Multimodal e Área Pré-Motora",
        "human_analogy_en": "Parietal Association Cortex, Multimodal Thalamus & Premotor Area",
    },
    {
        "id": "cb_inferior_posterior_central",
        "macro_lobe_id": "central_protocerebrum",
        "name_en": "Inferior & Posterior Central Brain (CL / PS / VES / mAL)",
        "name_pt": "Cérebro Central Inferior e Posterior (CL / PS / VES / mAL)",
        "color_hex": "#4F46E5",
        "description_pt": "Núcleos centrais profundos e posteriores (Clamp, Posterior Slope, Vest, neurônios mAL de corte) que conectam sistemas sensoriais a vias pré-motoras descendentes.",
        "human_analogy_pt": "Mesencéfalo Integrativo, Tálamo Profundo e Formação Reticular",
        "human_analogy_en": "Integrative Midbrain, Deep Thalamus & Reticular Formation",
    },
    {
        "id": "cb_gnathal_sez",
        "macro_lobe_id": "central_protocerebrum",
        "name_en": "Gnathal Ganglion / Subesophageal Zone (SEZ)",
        "name_pt": "Gânglio Gnático / Zona Subesofágica (SEZ)",
        "color_hex": "#4338CA",
        "description_pt": "Centro ventral que integra paladar, controle da probóscide, alimentação, limpeza facial e atua como gargalo principal entre cérebro e cordão nervoso.",
        "human_analogy_pt": "Tronco Encefálico Ventral (Ponte e Bulbo — Reflexos Alimentares e Orofaciais)",
        "human_analogy_en": "Ventral Brainstem (Pons & Medulla — Feeding & Orofacial Control)",
    },
    # --- 8. Motor, Descending & Endocrine Output ---
    {
        "id": "out_descending",
        "macro_lobe_id": "motor_output_endocrine",
        "name_en": "Descending Command Neurons (DNs)",
        "name_pt": "Neurônios Descendentes de Comando (DNs)",
        "color_hex": "#EF4444",
        "description_pt": "Gargalo executivo de ~1.300 neurônios que descem pelo pescoço até o cordão nervoso ventral comandando caminhada, curvas, decolagem, fuga e corte.",
        "human_analogy_pt": "Trato Corticoespinhal e Reticuloespinhal (Comandos Motores Descendentes)",
        "human_analogy_en": "Corticospinal & Reticulospinal Descending Motor Tracts",
    },
    {
        "id": "out_motor",
        "macro_lobe_id": "motor_output_endocrine",
        "name_en": "Brain & Neck Motor Neurons",
        "name_pt": "Neurônios Motores Cranianos e do Pescoço",
        "color_hex": "#DC2626",
        "description_pt": "Neurônios motores eferentes que acionam diretamente músculos da probóscide, antenas, pescoço e estabilização da cabeça.",
        "human_analogy_pt": "Núcleos Motores dos Nervos Cranianos",
        "human_analogy_en": "Cranial Nerve Motor Nuclei",
    },
    {
        "id": "out_endocrine",
        "macro_lobe_id": "motor_output_endocrine",
        "name_en": "Endocrine & Neurosecretory Neurons (PI / PL)",
        "name_pt": "Neurônios Endócrinos e Neurossecretores (PI / PL)",
        "color_hex": "#F87171",
        "description_pt": "Células da Pars Intercerebralis e Pars Lateralis que liberam peptídeos semelhantes à insulina e hormônios reguladores de metabolismo, fome e ritmo circadiano.",
        "human_analogy_pt": "Hipotálamo e Hipófise (Eixo Neuroendócrino)",
        "human_analogy_en": "Hypothalamus & Pituitary Neuroendocrine Axis",
    },
]

REGION_INDEX_MAP: Dict[str, int] = {r["id"]: i for i, r in enumerate(REGION_METADATA)}
REGION_TO_MACRO: Dict[str, str] = {r["id"]: r["macro_lobe_id"] for r in REGION_METADATA}

# Prefix lookup tables for anatomical sub-parcellation
VP_LOBULA_PREFIXES = {"LC", "LPLC", "LPC", "LLPC", "LCe", "LT", "LPT", "LPTe"}
LH_PREFIXES = {"LHPV", "LHAV", "LHAD", "LHPD", "LH"}
SUP_PROTO_PREFIXES = {"SMP", "SLP", "SIP", "CRE"}
VL_PROTO_PREFIXES = {"AVLP", "PVLP", "PLP", "WED", "WEDPN", "AOTU", "LAL"}
INF_POST_PREFIXES = {"CL", "IB", "ATL", "VES", "PS", "aSP"}
SEZ_PREFIXES = {"GNG", "FLA", "SAD", "PRW"}


def _compute_convex_volume_um3(pts: np.ndarray) -> float:
    """Approximate 3D convex hull volume in um^3 (uses scipy if available, else trimesh)."""
    if pts.shape[0] < 4:
        return 0.0
    # Deduplicate points for numerical stability
    unique_pts = np.unique(np.round(pts, 3), axis=0)
    if unique_pts.shape[0] < 4:
        return 0.0
    try:
        from scipy.spatial import ConvexHull  # type: ignore

        hull = ConvexHull(unique_pts)
        return float(hull.volume)
    except Exception:
        pass
    try:
        import trimesh  # type: ignore

        hull_mesh = trimesh.convex.convex_hull(unique_pts)
        return float(abs(hull_mesh.volume))
    except Exception:
        # Fallback: axis-aligned bounding box volume * ellipsoid factor (pi/6)
        spans = unique_pts.max(axis=0) - unique_pts.min(axis=0)
        return float(np.prod(spans) * (math.pi / 6.0))


def assign_regions(df: pd.DataFrame, x_midline_raw_um: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministically assign EVERY neuron (100% coverage, 0 unassigned) to one of
    the 29 sub-regions and its parent macro-lobe.
    """
    n = len(df)
    sc = df["super_class"].fillna("").astype(str).to_numpy()
    cc = df["cell_class"].fillna("").astype(str).to_numpy()
    csc = df["cell_sub_class"].fillna("").astype(str).to_numpy()
    ct = df["cell_type"].fillna("").astype(str)
    prefix = ct.str.extract(r"^([A-Za-z]+)", expand=False).fillna("").to_numpy()

    x_raw = df["x_raw_um"].to_numpy()
    y_raw = df["y_raw_um"].to_numpy()

    region_ids = np.full(n, "", dtype=object)

    # 1. Optic Lobe (super_class == 'optic' + visual sensory)
    m_vis_sens = (sc == "sensory") & np.isin(cc, ["visual", "optic_lobes"])
    region_ids[m_vis_sens] = "ol_visual_sensory"

    m_optic = sc == "optic"
    region_ids[m_optic & np.isin(cc, ["LA", "LA>ME", "ME>LA"])] = "ol_lamina"
    region_ids[m_optic & (cc == "ME")] = "ol_medulla_intrinsic"
    region_ids[
        m_optic & np.isin(cc, ["ME>LO", "ME>LO.LOP", "ME>LOP.LO", "ME.LO", "LO>ME", "ME.LO.LOP"])
    ] = "ol_medulla_lobula"
    region_ids[
        m_optic & np.isin(cc, ["ME>LOP", "LOP>ME.LO", "LOP>LO.ME", "LOP>ME", "ME.LOP"])
    ] = "ol_medulla_lobula_plate"
    # Remaining optic neurons (LO>LOP, LO, LOP, LOP>LO, LO.LOP, bilateral, optic_lobes, ocellar, nan)
    region_ids[m_optic & (region_ids == "")] = "ol_lobula_complex"

    # 2. Visual Projection & Centrifugal
    m_vp = sc == "visual_projection"
    is_vp_lobula = np.isin(prefix, list(VP_LOBULA_PREFIXES))
    region_ids[m_vp & is_vp_lobula] = "vp_lobula_columnar"
    region_ids[m_vp & ~is_vp_lobula] = "vp_medulla_anterior_optic"
    region_ids[sc == "visual_centrifugal"] = "vc_visual_centrifugal"

    # 3. Mushroom Body
    region_ids[cc == "Kenyon_Cell"] = "mb_kenyon_cells"
    region_ids[cc == "MBON"] = "mb_output_neurons"
    region_ids[np.isin(cc, ["DAN", "MBIN"])] = "mb_dopaminergic_modulatory"

    # 4. Central Complex
    m_cx = cc == "CX"
    region_ids[m_cx & (csc == "columnar")] = "cx_columnar_compass"
    region_ids[m_cx & (csc != "columnar")] = "cx_ring_tangential"
    region_ids[cc == "TuBu"] = "cx_anterior_visual_tubu"

    # 5. Olfactory & Chemosensory
    region_ids[
        (sc == "sensory") & np.isin(cc, ["olfactory", "hygrosensory", "thermosensory"])
    ] = "olf_sensory_receptors"
    region_ids[np.isin(cc, ["ALPN", "ALLN", "ALIN", "ALON", "TPN"])] = "olf_antennal_lobe"
    region_ids[np.isin(cc, ["LHLN", "LHCENT"])] = "olf_lateral_horn"
    region_ids[cc == "gustatory"] = "chemo_gustatory_sensory"

    # 6. Mechanosensory, Auditory & Ascending
    region_ids[
        (sc == "sensory") & (region_ids == "")
    ] = "sens_mechano_auditory"  # mechanosensory, unknown_sensory, nan
    region_ids[(sc == "sensory_ascending") & (region_ids == "")] = "sens_ascending_body"
    region_ids[sc == "ascending"] = "cb_ascending_interneurons"

    # 8. Motor, Descending & Endocrine (assign before central fallback)
    region_ids[sc == "descending"] = "out_descending"
    region_ids[sc == "motor"] = "out_motor"
    region_ids[sc == "endocrine"] = "out_endocrine"

    # 7. Remaining Central Integrative Brain (mAL + central with NaN cell_class)
    m_rem = region_ids == ""
    # Route Lateral Horn output neurons (LHPV, LHAV, LHAD, LHPD, LH) to Lateral Horn
    region_ids[m_rem & np.isin(prefix, list(LH_PREFIXES))] = "olf_lateral_horn"

    m_rem = region_ids == ""
    # Route by explicit anatomical neuropil prefix first
    region_ids[m_rem & np.isin(prefix, list(SUP_PROTO_PREFIXES))] = "cb_superior_protocerebrum"
    region_ids[m_rem & np.isin(prefix, list(VL_PROTO_PREFIXES))] = "cb_ventrolateral_protocerebrum"
    region_ids[m_rem & (np.isin(prefix, list(INF_POST_PREFIXES)) | (cc == "mAL"))] = (
        "cb_inferior_posterior_central"
    )
    region_ids[m_rem & np.isin(prefix, list(SEZ_PREFIXES))] = "cb_gnathal_sez"

    # Spatially sub-parcellate remaining central neurons (mostly CB* & unlabelled) using real 3D coords
    m_rem = region_ids == ""
    dist_mid = np.abs(x_raw - x_midline_raw_um)
    region_ids[m_rem & (y_raw >= 265.0)] = "cb_gnathal_sez"
    region_ids[m_rem & (y_raw < 185.0)] = "cb_superior_protocerebrum"
    region_ids[m_rem & (y_raw >= 185.0) & (y_raw < 265.0) & (dist_mid >= 65.0)] = (
        "cb_ventrolateral_protocerebrum"
    )
    region_ids[m_rem & (y_raw >= 185.0) & (y_raw < 265.0) & (dist_mid < 65.0)] = (
        "cb_inferior_posterior_central"
    )

    unassigned = int((region_ids == "").sum())
    if unassigned != 0:
        raise RuntimeError(f"Parcellation failed: {unassigned} neurons remain unassigned!")

    macro_lobes = np.array([REGION_TO_MACRO[r] for r in region_ids], dtype=object)
    return region_ids, macro_lobes


def _weighted_pagerank_dense(weight_matrix: np.ndarray, damping: float = 0.85, iters: int = 100) -> np.ndarray:
    """Weighted PageRank on a dense NxN directed matrix W[src, dst]."""
    n = weight_matrix.shape[0]
    w = weight_matrix.astype(np.float64)
    out_sum = w.sum(axis=1)
    pr = np.full(n, 1.0 / n, dtype=np.float64)
    dangling = out_sum == 0.0
    inv_out = np.zeros(n, dtype=np.float64)
    inv_out[~dangling] = 1.0 / out_sum[~dangling]

    for _ in range(iters):
        dangling_mass = pr[dangling].sum() / n
        contrib = (pr * inv_out) @ w
        pr = (1.0 - damping) / n + damping * (contrib + dangling_mass)
    pr /= pr.sum()
    return pr


def _hits_hub_score_dense(weight_matrix: np.ndarray, iters: int = 100) -> np.ndarray:
    """Normalized HITS hub score on a dense NxN directed matrix W[src, dst] (zero diagonal)."""
    w = weight_matrix.astype(np.float64).copy()
    np.fill_diagonal(w, 0.0)
    n = w.shape[0]
    hub = np.ones(n, dtype=np.float64) / math.sqrt(n)
    for _ in range(iters):
        auth = w.T @ hub
        norm_a = np.linalg.norm(auth)
        if norm_a > 0:
            auth /= norm_a
        hub = w @ auth
        norm_h = np.linalg.norm(hub)
        if norm_h > 0:
            hub /= norm_h
    # Normalize to [0, 1] for intuitive UI display
    max_h = hub.max()
    return hub / max_h if max_h > 0 else hub


def _neuron_level_pagerank(
    n_nodes: int,
    pre_idx: np.ndarray,
    post_idx: np.ndarray,
    weights: np.ndarray,
    damping: float = 0.85,
    iters: int = 30,
) -> np.ndarray:
    """Vectorized weighted PageRank on the full 139,248-neuron directed connectome."""
    w = weights.astype(np.float64)
    out_strength = np.bincount(pre_idx, weights=w, minlength=n_nodes)
    dangling = out_strength == 0.0
    inv_out = np.zeros(n_nodes, dtype=np.float64)
    inv_out[~dangling] = 1.0 / out_strength[~dangling]

    pr = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)
    base = (1.0 - damping) / n_nodes
    for _ in range(iters):
        dangling_mass = pr[dangling].sum() / n_nodes
        edge_flow = pr[pre_idx] * inv_out[pre_idx] * w
        pr = base + damping * (np.bincount(post_idx, weights=edge_flow, minlength=n_nodes) + dangling_mass)
    pr /= pr.sum()
    return pr


def _top_counts(series: pd.Series, k: int = 10) -> List[Dict[str, Any]]:
    vc = series.dropna().astype(str).value_counts().head(k)
    return [{"name": str(name), "count": int(cnt)} for name, cnt in vc.items()]


def run_parcellation(
    annotations_path: Path = DEFAULT_ANNOTATIONS_TSV,
    connectivity_path: Path = DEFAULT_CONNECTIVITY_PARQUET,
    completeness_path: Path = DEFAULT_COMPLETENESS_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> BrainAtlasManifest:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BrainAtlas] Loading annotations from {annotations_path} ...")
    ann = pd.read_csv(annotations_path, sep="\t", low_memory=False)
    n_neurons = len(ann)
    print(f"[BrainAtlas] Loaded {n_neurons:,} neurons.")

    # Load completeness index (row index 0..138638 -> root_id)
    print(f"[BrainAtlas] Loading completeness index from {completeness_path} ...")
    comp = pd.read_csv(completeness_path)
    comp_id_col = comp.columns[0]
    comp_map = pd.Series(np.arange(len(comp), dtype=np.int32), index=comp[comp_id_col].values)
    ann["completeness_idx"] = ann["root_id"].map(comp_map).fillna(-1).astype(np.int32)

    # Convert FAFB v783 voxels to real-world micrometers (um)
    # Using pos_x/y/z for neuropil volume (100% present; insect somata sit in outer cortex rind)
    vx, vy, vz = VOXEL_UM
    ann["x_raw_um"] = ann["pos_x"].astype(np.float64) * vx
    ann["y_raw_um"] = ann["pos_y"].astype(np.float64) * vy
    ann["z_raw_um"] = ann["pos_z"].astype(np.float64) * vz

    raw_min = np.array([ann["x_raw_um"].min(), ann["y_raw_um"].min(), ann["z_raw_um"].min()])
    raw_max = np.array([ann["x_raw_um"].max(), ann["y_raw_um"].max(), ann["z_raw_um"].max()])
    origin_raw = (raw_min + raw_max) * 0.5
    dims_um = raw_max - raw_min

    ann["x_um"] = (ann["x_raw_um"] - origin_raw[0]).astype(np.float32)
    ann["y_um"] = (ann["y_raw_um"] - origin_raw[1]).astype(np.float32)
    ann["z_um"] = (ann["z_raw_um"] - origin_raw[2]).astype(np.float32)

    # Also compute centered soma coordinates (NaN preserved where soma is absent)
    ann["soma_x_um"] = (ann["soma_x"].astype(np.float64) * vx - origin_raw[0]).astype(np.float32)
    ann["soma_y_um"] = (ann["soma_y"].astype(np.float64) * vy - origin_raw[1]).astype(np.float32)
    ann["soma_z_um"] = (ann["soma_z"].astype(np.float64) * vz - origin_raw[2]).astype(np.float32)

    # Empirical pos vs soma distance check
    both_mask = ann["soma_x"].notna() & ann["soma_y"].notna() & ann["soma_z"].notna()
    pos_soma_dist = np.sqrt(
        (ann.loc[both_mask, "x_um"] - ann.loc[both_mask, "soma_x_um"]) ** 2
        + (ann.loc[both_mask, "y_um"] - ann.loc[both_mask, "soma_y_um"]) ** 2
        + (ann.loc[both_mask, "z_um"] - ann.loc[both_mask, "soma_z_um"]) ** 2
    )
    med_pos_soma_um = float(pos_soma_dist.median())
    missing_soma_count = int((~both_mask).sum())

    # Midline from 'center' neurons
    center_mask = ann["side"] == "center"
    x_midline_raw = float(ann.loc[center_mask, "x_raw_um"].mean()) if center_mask.any() else float(origin_raw[0])
    left_mean_x = float(ann.loc[ann["side"] == "left", "x_raw_um"].mean())
    right_mean_x = float(ann.loc[ann["side"] == "right", "x_raw_um"].mean())
    print(
        f"[BrainAtlas] Dimensions (um): {dims_um[0]:.2f} x {dims_um[1]:.2f} x {dims_um[2]:.2f} | "
        f"Left mean X={left_mean_x:.1f} um, Right mean X={right_mean_x:.1f} um, Center={x_midline_raw:.1f} um"
    )

    # Assign 2-level parcellation
    region_ids, macro_lobes = assign_regions(ann, x_midline_raw_um=x_midline_raw)
    ann["region_id"] = region_ids
    ann["macro_lobe"] = macro_lobes
    ann["region_idx"] = np.array([REGION_INDEX_MAP[r] for r in region_ids], dtype=np.int32)

    # -----------------------------------------------------------------------
    # Process ALL 15,091,983 synaptic connections from Connectivity_783.parquet
    # -----------------------------------------------------------------------
    print(f"[BrainAtlas] Loading full connectome from {connectivity_path} ...")
    conn = pd.read_parquet(
        connectivity_path,
        columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory", "Excitatory x Connectivity"],
    )
    total_edges_raw = len(conn)
    total_synapses_raw = int(conn["Connectivity"].sum())
    print(f"[BrainAtlas] Loaded {total_edges_raw:,} edges ({total_synapses_raw:,} total synapses).")

    # Fast sorted searchsorted mapping from root_id -> ann row index
    root_ids = ann["root_id"].to_numpy(dtype=np.int64)
    sort_order = np.argsort(root_ids)
    sorted_roots = root_ids[sort_order]

    pre_ids = conn["Presynaptic_ID"].to_numpy(dtype=np.int64)
    post_ids = conn["Postsynaptic_ID"].to_numpy(dtype=np.int64)
    syn_w = conn["Connectivity"].to_numpy(dtype=np.int64)
    exc_sign = conn["Excitatory"].to_numpy(dtype=np.int8)
    signed_w = conn["Excitatory x Connectivity"].to_numpy(dtype=np.int64)

    pre_pos = np.searchsorted(sorted_roots, pre_ids)
    post_pos = np.searchsorted(sorted_roots, post_ids)
    pre_valid = (pre_pos < n_neurons) & (sorted_roots[np.minimum(pre_pos, n_neurons - 1)] == pre_ids)
    post_valid = (post_pos < n_neurons) & (sorted_roots[np.minimum(post_pos, n_neurons - 1)] == post_ids)
    both_valid = pre_valid & post_valid

    pre_node = sort_order[pre_pos[both_valid]]
    post_node = sort_order[post_pos[both_valid]]
    w_valid = syn_w[both_valid]
    exc_valid = exc_sign[both_valid]
    sw_valid = signed_w[both_valid]

    mapped_edges = int(both_valid.sum())
    mapped_synapses = int(w_valid.sum())
    unmapped_edges = total_edges_raw - mapped_edges
    unmapped_synapses = total_synapses_raw - mapped_synapses
    print(
        f"[BrainAtlas] Mapped {mapped_edges:,}/{total_edges_raw:,} edges "
        f"({mapped_edges / total_edges_raw * 100:.4f}%) | "
        f"Mapped synapses: {mapped_synapses:,}/{total_synapses_raw:,} "
        f"({unmapped_edges:,} edges / {unmapped_synapses:,} synapses involve 14 IDs absent from annotations)."
    )

    # Neuron-level degrees, strengths, and PageRank
    in_degree = np.bincount(post_node, minlength=n_neurons)
    out_degree = np.bincount(pre_node, minlength=n_neurons)
    in_synapses = np.bincount(post_node, weights=w_valid, minlength=n_neurons).astype(np.int64)
    out_synapses = np.bincount(pre_node, weights=w_valid, minlength=n_neurons).astype(np.int64)

    print("[BrainAtlas] Computing full-connectome neuron-level PageRank (139,248 nodes) ...")
    neuron_pr = _neuron_level_pagerank(n_neurons, pre_node, post_node, w_valid, damping=0.85, iters=30)

    # Region-to-Region 29x29 Connectivity Matrices
    n_reg = len(REGION_METADATA)
    node_reg = ann["region_idx"].to_numpy(dtype=np.int32)
    pre_reg = node_reg[pre_node]
    post_reg = node_reg[post_node]
    pair_idx = pre_reg * n_reg + post_reg

    mat_syn = np.bincount(pair_idx, weights=w_valid, minlength=n_reg * n_reg).reshape(n_reg, n_reg).astype(np.int64)
    mat_edges = np.bincount(pair_idx, minlength=n_reg * n_reg).reshape(n_reg, n_reg).astype(np.int64)
    mat_exc_syn = (
        np.bincount(pair_idx, weights=np.where(exc_valid > 0, w_valid, 0), minlength=n_reg * n_reg)
        .reshape(n_reg, n_reg)
        .astype(np.int64)
    )
    mat_inh_syn = (
        np.bincount(pair_idx, weights=np.where(exc_valid < 0, w_valid, 0), minlength=n_reg * n_reg)
        .reshape(n_reg, n_reg)
        .astype(np.int64)
    )
    mat_net_signed = (
        np.bincount(pair_idx, weights=sw_valid, minlength=n_reg * n_reg).reshape(n_reg, n_reg).astype(np.int64)
    )

    # Sanity check: exact matrix sum == mapped_synapses
    assert int(mat_syn.sum()) == mapped_synapses, "Region synapse matrix sum mismatch!"
    assert int(mat_edges.sum()) == mapped_edges, "Region edge matrix sum mismatch!"
    assert int(mat_exc_syn.sum() + mat_inh_syn.sum()) == mapped_synapses, "E/I synapse sum mismatch!"

    # Region-level PageRank & HITS Hub Score
    reg_pr = _weighted_pagerank_dense(mat_syn, damping=0.85, iters=100)
    reg_hub = _hits_hub_score_dense(mat_syn, iters=100)

    # -----------------------------------------------------------------------
    # Build BrainRegionSpec list
    # -----------------------------------------------------------------------
    print("[BrainAtlas] Computing per-region geometry, NT profiles & graph stats ...")
    nt_keys = ["acetylcholine", "glutamate", "gaba", "dopamine", "serotonin", "octopamine", "unknown"]
    regions_out: List[BrainRegionSpec] = []
    region_centroids_um: Dict[str, List[float]] = {}

    for r_idx, rmeta in enumerate(REGION_METADATA):
        rid = rmeta["id"]
        mask = node_reg == r_idx
        sub = ann.loc[mask]
        cnt = int(mask.sum())
        pts = sub[["x_um", "y_um", "z_um"]].to_numpy(dtype=np.float64)
        pts_raw = sub[["x_raw_um", "y_raw_um", "z_raw_um"]].to_numpy(dtype=np.float64)

        centroid = [round(float(v), 3) for v in pts.mean(axis=0)] if cnt > 0 else [0.0, 0.0, 0.0]
        centroid_raw = [round(float(v), 3) for v in pts_raw.mean(axis=0)] if cnt > 0 else [0.0, 0.0, 0.0]
        bbox_min = [round(float(v), 3) for v in pts.min(axis=0)] if cnt > 0 else [0.0, 0.0, 0.0]
        bbox_max = [round(float(v), 3) for v in pts.max(axis=0)] if cnt > 0 else [0.0, 0.0, 0.0]
        conv_vol = round(_compute_convex_volume_um3(pts), 2)
        region_centroids_um[rid] = centroid

        # Side counts
        side_vc = sub["side"].fillna("na").astype(str).value_counts().to_dict()
        side_counts = {k: int(side_vc.get(k, 0)) for k in ["left", "right", "center", "na"]}

        # Neurotransmitter distribution (Drosophila central: ACh = excitatory, GABA & Glu = inhibitory)
        nt_series = sub["top_nt"].fillna("unknown").astype(str)
        nt_vc = nt_series.value_counts().to_dict()
        nt_counts = {k: int(nt_vc.get(k, 0)) for k in nt_keys}
        nt_fractions = {k: round(nt_counts[k] / cnt, 5) if cnt > 0 else 0.0 for k in nt_keys}
        exc_n = nt_counts["acetylcholine"]
        inh_n = nt_counts["gaba"] + nt_counts["glutamate"]
        ei_ratio_neurons = round(exc_n / inh_n, 4) if inh_n > 0 else None

        # Outgoing synapse-level E/I ratio for this region
        out_exc_syn = int(mat_exc_syn[r_idx, :].sum())
        out_inh_syn = int(mat_inh_syn[r_idx, :].sum())
        ei_ratio_synapses = round(out_exc_syn / out_inh_syn, 4) if out_inh_syn > 0 else None

        internal_syn = int(mat_syn[r_idx, r_idx])
        incoming_syn = int(mat_syn[:, r_idx].sum()) - internal_syn
        outgoing_syn = int(mat_syn[r_idx, :].sum()) - internal_syn

        internal_edg = int(mat_edges[r_idx, r_idx])
        incoming_edg = int(mat_edges[:, r_idx].sum()) - internal_edg
        outgoing_edg = int(mat_edges[r_idx, :].sum()) - internal_edg

        regions_out.append(
            BrainRegionSpec(
                id=rid,
                macro_lobe_id=rmeta["macro_lobe_id"],
                name_en=rmeta["name_en"],
                name_pt=rmeta["name_pt"],
                color_hex=rmeta["color_hex"],
                description_pt=rmeta["description_pt"],
                human_analogy_pt=rmeta["human_analogy_pt"],
                human_analogy_en=rmeta["human_analogy_en"],
                neuron_count=cnt,
                brain_fraction=round(cnt / n_neurons, 6),
                side_counts=side_counts,
                centroid_um=centroid,
                centroid_raw_um=centroid_raw,
                bbox_min_um=bbox_min,
                bbox_max_um=bbox_max,
                convex_volume_um3=conv_vol,
                nt_counts=nt_counts,
                nt_fractions=nt_fractions,
                ei_ratio_neurons=ei_ratio_neurons,
                ei_ratio_synapses=ei_ratio_synapses,
                internal_synapses=internal_syn,
                incoming_synapses=incoming_syn,
                outgoing_synapses=outgoing_syn,
                internal_edges=internal_edg,
                incoming_edges=incoming_edg,
                outgoing_edges=outgoing_edg,
                mean_in_degree=round(float(in_degree[mask].mean()), 3) if cnt > 0 else 0.0,
                mean_out_degree=round(float(out_degree[mask].mean()), 3) if cnt > 0 else 0.0,
                mean_in_synapses=round(float(in_synapses[mask].mean()), 3) if cnt > 0 else 0.0,
                mean_out_synapses=round(float(out_synapses[mask].mean()), 3) if cnt > 0 else 0.0,
                pagerank_region=round(float(reg_pr[r_idx]), 6),
                pagerank_neuron_sum=round(float(neuron_pr[mask].sum()), 6),
                hub_score=round(float(reg_hub[r_idx]), 6),
                top_cell_types=_top_counts(sub["cell_type"], 10),
                top_cell_classes=_top_counts(sub["cell_class"], 10),
                top_cell_sub_classes=_top_counts(sub["cell_sub_class"], 10),
            )
        )

    # -----------------------------------------------------------------------
    # Build MacroLobeSpec list
    # -----------------------------------------------------------------------
    macro_out: List[MacroLobeSpec] = []
    for mmeta in MACRO_LOBE_METADATA:
        mid = mmeta["id"]
        child_indices = [i for i, r in enumerate(REGION_METADATA) if r["macro_lobe_id"] == mid]
        child_ids = [REGION_METADATA[i]["id"] for i in child_indices]
        mask = np.isin(node_reg, child_indices)
        sub = ann.loc[mask]
        cnt = int(mask.sum())
        pts = sub[["x_um", "y_um", "z_um"]].to_numpy(dtype=np.float64)
        centroid = [round(float(v), 3) for v in pts.mean(axis=0)] if cnt > 0 else [0.0, 0.0, 0.0]
        side_vc = sub["side"].fillna("na").astype(str).value_counts().to_dict()
        side_counts = {k: int(side_vc.get(k, 0)) for k in ["left", "right", "center", "na"]}

        # Macro-level internal/incoming/outgoing synapses
        idx_arr = np.array(child_indices, dtype=np.int32)
        sub_mat = mat_syn[np.ix_(idx_arr, idx_arr)]
        m_internal = int(sub_mat.sum())
        m_incoming = int(mat_syn[:, idx_arr].sum()) - m_internal
        m_outgoing = int(mat_syn[idx_arr, :].sum()) - m_internal

        macro_out.append(
            MacroLobeSpec(
                id=mid,
                name_en=mmeta["name_en"],
                name_pt=mmeta["name_pt"],
                color_hex=mmeta["color_hex"],
                description_pt=mmeta["description_pt"],
                human_analogy_pt=mmeta["human_analogy_pt"],
                human_analogy_en=mmeta["human_analogy_en"],
                region_ids=child_ids,
                neuron_count=cnt,
                brain_fraction=round(cnt / n_neurons, 6),
                side_counts=side_counts,
                centroid_um=centroid,
                internal_synapses=m_internal,
                incoming_synapses=m_incoming,
                outgoing_synapses=m_outgoing,
            )
        )

    # -----------------------------------------------------------------------
    # Extract Top Inter-Regional Fiber Tracts
    # -----------------------------------------------------------------------
    tracts: List[TractSpec] = []
    for i in range(n_reg):
        for j in range(n_reg):
            if i == j:
                continue
            s_cnt = int(mat_syn[i, j])
            if s_cnt <= 0:
                continue
            src_id = REGION_METADATA[i]["id"]
            dst_id = REGION_METADATA[j]["id"]
            c_src = region_centroids_um[src_id]
            c_dst = region_centroids_um[dst_id]
            length = math.sqrt(sum((a - b) ** 2 for a, b in zip(c_src, c_dst)))
            tracts.append(
                TractSpec(
                    source_region_id=src_id,
                    target_region_id=dst_id,
                    synapse_count=s_cnt,
                    edge_count=int(mat_edges[i, j]),
                    excitatory_synapses=int(mat_exc_syn[i, j]),
                    inhibitory_synapses=int(mat_inh_syn[i, j]),
                    net_signed_weight=int(mat_net_signed[i, j]),
                    source_centroid_um=c_src,
                    target_centroid_um=c_dst,
                    length_um=round(length, 2),
                    color_hex=REGION_METADATA[i]["color_hex"],
                )
            )
    tracts.sort(key=lambda t: t.synapse_count, reverse=True)
    top_tracts = tracts[:120]

    # -----------------------------------------------------------------------
    # Global stats & Neurotransmitter summary
    # -----------------------------------------------------------------------
    global_nt_vc = ann["top_nt"].fillna("unknown").astype(str).value_counts().to_dict()
    global_nt_counts = {k: int(global_nt_vc.get(k, 0)) for k in nt_keys}
    global_nt_fractions = {k: round(global_nt_counts[k] / n_neurons, 5) for k in nt_keys}
    global_exc_syn = int(mat_exc_syn.sum())
    global_inh_syn = int(mat_inh_syn.sum())
    global_internal_syn = int(np.trace(mat_syn))
    global_inter_syn = mapped_synapses - global_internal_syn

    global_stats: Dict[str, Any] = {
        "total_neurons": n_neurons,
        "unassigned_neurons": 0,
        "completeness_matched_neurons": int((ann["completeness_idx"] >= 0).sum()),
        "total_edges_raw": total_edges_raw,
        "total_synapses_raw": total_synapses_raw,
        "mapped_edges": mapped_edges,
        "mapped_synapses": mapped_synapses,
        "unmapped_edges": unmapped_edges,
        "unmapped_synapses": unmapped_synapses,
        "excitatory_synapses_mapped": global_exc_syn,
        "inhibitory_synapses_mapped": global_inh_syn,
        "net_signed_weight_mapped": int(mat_net_signed.sum()),
        "global_ei_ratio_synapses": round(global_exc_syn / global_inh_syn, 4) if global_inh_syn > 0 else None,
        "global_ei_ratio_neurons": round(
            global_nt_counts["acetylcholine"] / (global_nt_counts["gaba"] + global_nt_counts["glutamate"]), 4
        ),
        "intra_regional_synapses": global_internal_syn,
        "inter_regional_synapses": global_inter_syn,
        "intra_regional_synapse_fraction": round(global_internal_syn / mapped_synapses, 5),
        "mean_in_degree": round(float(in_degree.mean()), 3),
        "mean_out_degree": round(float(out_degree.mean()), 3),
        "median_in_degree": float(np.median(in_degree)),
        "median_out_degree": float(np.median(out_degree)),
        "max_in_degree": int(in_degree.max()),
        "max_out_degree": int(out_degree.max()),
        "mean_synapses_per_edge": round(mapped_synapses / mapped_edges, 4),
        "neurotransmitter_counts": global_nt_counts,
        "neurotransmitter_fractions": global_nt_fractions,
        "neurotransmitter_ei_note": (
            "In Drosophila central brain, acetylcholine (ACh) is excitatory (+1), GABA is inhibitory (-1), "
            "and glutamate is predominantly inhibitory (-1) via GluCl-alpha channels; dopamine, serotonin, "
            "and octopamine are neuromodulatory."
        ),
        "side_counts": {k: int((ann["side"].fillna("na") == k).sum()) for k in ["left", "right", "center", "na"]},
        "pos_vs_soma_median_distance_um": round(med_pos_soma_um, 2),
        "missing_soma_count": missing_soma_count,
    }

    coord_spec = CoordinateSystemSpec(
        unit="um",
        coordinate_source="pos_xyz",
        coordinate_source_note=(
            "pos_x/y/z is present for 100% of 139,248 neurons and sits directly inside the synaptic neuropil; "
            f"soma_x/y/z is absent for {missing_soma_count:,} neurons (15.2%, peripheral afferents) and sits in the "
            f"outer cell-body cortex rind (median offset {med_pos_soma_um:.2f} um from pos)."
        ),
        voxel_size_um=list(VOXEL_UM),
        origin_raw_um=[round(float(v), 3) for v in origin_raw],
        raw_bounds_min_um=[round(float(v), 3) for v in raw_min],
        raw_bounds_max_um=[round(float(v), 3) for v in raw_max],
        centered_bounds_min_um=[round(float(v), 3) for v in (raw_min - origin_raw)],
        centered_bounds_max_um=[round(float(v), 3) for v in (raw_max - origin_raw)],
        dimensions_um=[round(float(v), 3) for v in dims_um],
        axes={
            "x": f"left (-X, mean {left_mean_x:.1f} um raw) to right (+X, mean {right_mean_x:.1f} um raw); midline ~{x_midline_raw:.1f} um",
            "y": "dorsal (-Y, e.g. ocellar/MB calyx) to ventral (+Y, e.g. SEZ/gustatory); negate Y for dorsal-up 3D",
            "z": "anterior (-Z, e.g. antennal lobe) to posterior (+Z, e.g. MB calyx)",
        },
    )

    # -----------------------------------------------------------------------
    # Save Parquet + JSON Manifest + Multi-Brain index.json
    # -----------------------------------------------------------------------
    parquet_path = output_dir / "flywire_v783_neurons_parcellated.parquet"
    stats_json_path = output_dir / "flywire_v783_connectome_stats.json"
    index_json_path = output_dir / "index.json"

    out_cols = [
        "root_id",
        "completeness_idx",
        "x_um",
        "y_um",
        "z_um",
        "soma_x_um",
        "soma_y_um",
        "soma_z_um",
        "macro_lobe",
        "region_id",
        "side",
        "top_nt",
        "super_class",
        "cell_class",
        "cell_type",
    ]
    out_df = ann[out_cols].copy()
    out_df["top_nt"] = out_df["top_nt"].fillna("unknown").astype(str)
    out_df["side"] = out_df["side"].fillna("na").astype(str)
    out_df["super_class"] = out_df["super_class"].fillna("").astype(str)
    out_df["cell_class"] = out_df["cell_class"].fillna("").astype(str)
    out_df["cell_type"] = out_df["cell_type"].fillna("").astype(str)
    out_df.to_parquet(parquet_path, index=False)
    print(f"[BrainAtlas] Saved parcellated neurons to {parquet_path}")

    manifest = BrainAtlasManifest(
        atlas_id="flywire_v783",
        species_or_model="Drosophila melanogaster (FlyWire FAFB v783)",
        title_en="FlyWire v783 Whole-Brain Connectome",
        title_pt="Conectoma Cerebral Completo — Drosophila melanogaster (FlyWire v783)",
        description_pt=(
            "Parcelamento anatômico e de grafos em 2 níveis (8 Macro-Lobos, 29 Sub-Regiões) cobrindo 100% dos "
            "139.248 neurônios e 15.091.983 conexões sinápticas (54,49 milhões de sinapses) do cérebro completo "
            "da mosca-da-fruta (FAFB v783)."
        ),
        data_source="FlyWire FAFB v783 (flywire_neuron_annotations.tsv + Connectivity_783.parquet + Completeness_783.csv)",
        coordinate_system=coord_spec,
        global_stats=global_stats,
        macro_lobes=macro_out,
        regions=regions_out,
        connectivity_matrix={
            "region_ids": [r["id"] for r in REGION_METADATA],
            "synapses": mat_syn.tolist(),
            "edges": mat_edges.tolist(),
            "excitatory_synapses": mat_exc_syn.tolist(),
            "inhibitory_synapses": mat_inh_syn.tolist(),
            "net_signed_weight": mat_net_signed.tolist(),
        },
        top_tracts=top_tracts,
        experiments=[],
        files={
            "neurons_parquet": parquet_path.name,
            "stats_json": stats_json_path.name,
        },
    )

    errors = manifest.validate()
    if errors:
        raise RuntimeError(f"Manifest validation failed: {errors}")

    manifest.save_json(stats_json_path)
    print(f"[BrainAtlas] Saved connectome stats manifest to {stats_json_path}")

    # Create/update index.json so 3D viewer can switch brains with zero UI changes
    index = AtlasIndex(
        default_atlas_id="flywire_v783",
        atlases=[
            AtlasIndexEntry(
                atlas_id=manifest.atlas_id,
                title_en=manifest.title_en,
                title_pt=manifest.title_pt,
                species_or_model=manifest.species_or_model,
                neuron_count=n_neurons,
                edge_count=total_edges_raw,
                synapse_count=total_synapses_raw,
                region_count=len(regions_out),
                macro_lobe_count=len(macro_out),
                manifest_file=stats_json_path.name,
                neurons_file=parquet_path.name,
                viewer_ready=True,
            )
        ],
    )
    index.save_json(index_json_path)
    print(f"[BrainAtlas] Saved multi-brain index to {index_json_path}")

    elapsed = time.perf_counter() - t0
    print(f"[BrainAtlas] Completed in {elapsed:.2f}s.")
    return manifest


if __name__ == "__main__":
    run_parcellation()
