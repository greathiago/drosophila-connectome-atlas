"""
Unified, Reusable BrainAtlas Data Contract (`atlas_schema.py`).

Designed so that BOTH biological whole-brain connectomes (e.g. `flywire_v783`)
and artificial/hybrid neural brains plug into the exact same
parcellation pipeline, connectome analytics, and 3D viewer via `index.json` with
zero UI code changes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "1.0.0"


@dataclass
class CoordinateSystemSpec:
    """Defines spatial units, centering, and anatomical axis orientation."""

    unit: str = "um"
    coordinate_source: str = "pos_xyz"
    coordinate_source_note: str = ""
    voxel_size_um: List[float] = field(default_factory=lambda: [0.004, 0.004, 0.040])
    origin_raw_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    raw_bounds_min_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    raw_bounds_max_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    centered_bounds_min_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    centered_bounds_max_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    dimensions_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    axes: Dict[str, str] = field(
        default_factory=lambda: {
            "x": "left (-X) to right (+X)",
            "y": "dorsal (-Y) to ventral (+Y) in FAFB image coords (negate Y for dorsal-up 3D)",
            "z": "anterior (-Z) to posterior (+Z)",
        }
    )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CoordinateSystemSpec":
        return cls(**data)


@dataclass
class MacroLobeSpec:
    """High-level anatomical/functional system (Level 1 of the 2-level parcellation)."""

    id: str
    name_en: str
    name_pt: str
    color_hex: str
    description_pt: str
    human_analogy_pt: str
    human_analogy_en: str
    region_ids: List[str] = field(default_factory=list)
    neuron_count: int = 0
    brain_fraction: float = 0.0
    side_counts: Dict[str, int] = field(default_factory=dict)
    centroid_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    internal_synapses: int = 0
    incoming_synapses: int = 0
    outgoing_synapses: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MacroLobeSpec":
        return cls(**data)


@dataclass
class BrainRegionSpec:
    """Detailed anatomical/functional sub-region (Level 2 of the 2-level parcellation)."""

    id: str
    macro_lobe_id: str
    name_en: str
    name_pt: str
    color_hex: str
    description_pt: str
    human_analogy_pt: str
    human_analogy_en: str

    # Population & lateralization
    neuron_count: int = 0
    brain_fraction: float = 0.0
    side_counts: Dict[str, int] = field(default_factory=dict)

    # 3D geometry in centered real-world micrometers (um)
    centroid_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    centroid_raw_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bbox_min_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bbox_max_um: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    convex_volume_um3: float = 0.0

    # Neurotransmitter & E/I profile (works for biological NTs or artificial sign profiles)
    nt_counts: Dict[str, int] = field(default_factory=dict)
    nt_fractions: Dict[str, float] = field(default_factory=dict)
    ei_ratio_neurons: Optional[float] = None
    ei_ratio_synapses: Optional[float] = None

    # Connectivity & graph-theoretic metrics
    internal_synapses: int = 0
    incoming_synapses: int = 0
    outgoing_synapses: int = 0
    internal_edges: int = 0
    incoming_edges: int = 0
    outgoing_edges: int = 0
    mean_in_degree: float = 0.0
    mean_out_degree: float = 0.0
    mean_in_synapses: float = 0.0
    mean_out_synapses: float = 0.0
    pagerank_region: float = 0.0
    pagerank_neuron_sum: float = 0.0
    hub_score: float = 0.0

    # Composition
    top_cell_types: List[Dict[str, Any]] = field(default_factory=list)
    top_cell_classes: List[Dict[str, Any]] = field(default_factory=list)
    top_cell_sub_classes: List[Dict[str, Any]] = field(default_factory=list)

    # Optional 3D asset reference (populated by mesh/hull generator)
    mesh_file: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BrainRegionSpec":
        return cls(**data)


@dataclass
class TractSpec:
    """Directed inter-regional axonal/synaptic fiber tract between two regions."""

    source_region_id: str
    target_region_id: str
    synapse_count: int
    edge_count: int
    excitatory_synapses: int
    inhibitory_synapses: int
    net_signed_weight: int
    source_centroid_um: List[float]
    target_centroid_um: List[float]
    length_um: float
    color_hex: str = "#60A5FA"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TractSpec":
        return cls(**data)


@dataclass
class ExperimentSpec:
    """
    Describes a stimulation, perturbation, ablation, or live activity recording
    that can be overlaid on the 3D BrainAtlas viewer.
    """

    id: str
    name_en: str
    name_pt: str
    description_pt: str
    experiment_type: str = "stimulation"  # e.g. stimulation, ablation, sensory_replay, live_inference
    stimulated_regions: List[str] = field(default_factory=list)
    recorded_regions: List[str] = field(default_factory=list)
    stimulus_protocol: Dict[str, Any] = field(default_factory=dict)
    timeseries_file: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentSpec":
        return cls(**data)


@dataclass
class BrainAtlasManifest:
    """
    Top-level manifest for any parcellated brain (`flywire_v783`, custom models, etc.).
    Serialized to `<atlas_id>_connectome_stats.json` or `manifest.json`.
    """

    atlas_id: str
    species_or_model: str
    title_en: str
    title_pt: str
    description_pt: str
    data_source: str
    schema_version: str = SCHEMA_VERSION
    coordinate_system: CoordinateSystemSpec = field(default_factory=CoordinateSystemSpec)
    global_stats: Dict[str, Any] = field(default_factory=dict)
    macro_lobes: List[MacroLobeSpec] = field(default_factory=list)
    regions: List[BrainRegionSpec] = field(default_factory=list)
    connectivity_matrix: Dict[str, Any] = field(default_factory=dict)
    top_tracts: List[TractSpec] = field(default_factory=list)
    experiments: List[ExperimentSpec] = field(default_factory=list)
    files: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path, indent: int = 2) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=indent)
        return out_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BrainAtlasManifest":
        return cls(
            atlas_id=data["atlas_id"],
            species_or_model=data["species_or_model"],
            title_en=data["title_en"],
            title_pt=data["title_pt"],
            description_pt=data["description_pt"],
            data_source=data["data_source"],
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            coordinate_system=CoordinateSystemSpec.from_dict(data["coordinate_system"]),
            global_stats=data.get("global_stats", {}),
            macro_lobes=[MacroLobeSpec.from_dict(m) for m in data.get("macro_lobes", [])],
            regions=[BrainRegionSpec.from_dict(r) for r in data.get("regions", [])],
            connectivity_matrix=data.get("connectivity_matrix", {}),
            top_tracts=[TractSpec.from_dict(t) for t in data.get("top_tracts", [])],
            experiments=[ExperimentSpec.from_dict(e) for e in data.get("experiments", [])],
            files=data.get("files", {}),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "BrainAtlasManifest":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def validate(self) -> List[str]:
        """Run structural integrity checks and return a list of errors (empty = valid)."""
        errors: List[str] = []
        region_ids = [r.id for r in self.regions]
        if len(region_ids) != len(set(region_ids)):
            errors.append("Duplicate region IDs found in manifest.")
        macro_ids = {m.id for m in self.macro_lobes}
        for r in self.regions:
            if r.macro_lobe_id not in macro_ids:
                errors.append(f"Region '{r.id}' references unknown macro_lobe_id '{r.macro_lobe_id}'.")
            if r.neuron_count < 0:
                errors.append(f"Region '{r.id}' has negative neuron_count.")
        total_neurons = self.global_stats.get("total_neurons")
        if total_neurons is not None:
            summed = sum(r.neuron_count for r in self.regions)
            if summed != total_neurons:
                errors.append(f"Region neuron sum ({summed}) != global total_neurons ({total_neurons}).")
        mat_ids = self.connectivity_matrix.get("region_ids", [])
        if mat_ids and mat_ids != region_ids:
            errors.append("connectivity_matrix.region_ids does not match manifest region order.")
        return errors


@dataclass
class AtlasIndexEntry:
    """Single brain entry in the viewer's `index.json` registry."""

    atlas_id: str
    title_en: str
    title_pt: str
    species_or_model: str
    neuron_count: int
    edge_count: int
    synapse_count: int
    region_count: int
    macro_lobe_count: int
    manifest_file: str
    neurons_file: str
    viewer_ready: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AtlasIndexEntry":
        return cls(**data)


@dataclass
class AtlasIndex:
    """Multi-brain registry (`index.json`) consumed by the 3D viewer."""

    schema_version: str = SCHEMA_VERSION
    default_atlas_id: str = "flywire_v783"
    atlases: List[AtlasIndexEntry] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path, indent: int = 2) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=indent)
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> "AtlasIndex":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            default_atlas_id=data.get("default_atlas_id", "flywire_v783"),
            atlases=[AtlasIndexEntry.from_dict(a) for a in data.get("atlases", [])],
        )
