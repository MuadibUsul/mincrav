"""World construction pipelines: Native Voxel Generator, Anvil .mca Reader & Minecraft/Mineways Importer."""

from typing import Any

from backend.world.anvil_reader import MinecraftAnvilReader, write_sample_anvil_world
from backend.world.voxel_generator import GreedyMeshResult, NativeVoxelGenerator, VoxelGrid

__all__ = [
    "VoxelGrid",
    "GreedyMeshResult",
    "NativeVoxelGenerator",
    "MinecraftAnvilReader",
    "write_sample_anvil_world",
    "MinecraftWorldImporter",
    "MinecraftImportResult",
    "ImporterSecurityError",
]


def __getattr__(name: str) -> Any:
    if name in ("MinecraftWorldImporter", "MinecraftImportResult", "ImporterSecurityError"):
        from backend.world import minecraft_importer

        return getattr(minecraft_importer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
