"""
BrainAtlas — Generic Whole-Brain Parcellation & 3D Connectome Atlas Framework.

Supports both biological connectomes (e.g., FlyWire v783 Drosophila melanogaster)
and artificial/hybrid neural architectures under a single unified schema
(`BrainAtlasManifest`) and multi-brain registry (`index.json`).
"""

from .atlas_schema import (
    SCHEMA_VERSION,
    AtlasIndex,
    AtlasIndexEntry,
    BrainAtlasManifest,
    BrainRegionSpec,
    CoordinateSystemSpec,
    ExperimentSpec,
    MacroLobeSpec,
    TractSpec,
)

__all__ = [
    "SCHEMA_VERSION",
    "AtlasIndex",
    "AtlasIndexEntry",
    "BrainAtlasManifest",
    "BrainRegionSpec",
    "CoordinateSystemSpec",
    "ExperimentSpec",
    "MacroLobeSpec",
    "TractSpec",
]
