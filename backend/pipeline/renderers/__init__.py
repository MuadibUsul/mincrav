"""RendererRegistry factory for MC-AutoStudio V2.0 pluggable shot renderers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Type

from backend.config import AppConfig, PROJECT_ROOT
from backend.pipeline.renderers.ai_video_renderer import AIVideoRenderer
from backend.pipeline.renderers.base import BaseRenderer, RendererError
from backend.pipeline.renderers.blender_renderer import BlenderRenderer
from backend.pipeline.renderers.mc_bot_renderer import MCBotRenderer


class RendererRegistry:
    """Factory mapping `shot.engine` names to `BaseRenderer` implementations."""

    _registry: Dict[str, Type[BaseRenderer]] = {
        "blender": BlenderRenderer,
        "ai_video": AIVideoRenderer,
        "mc_bot": MCBotRenderer,
    }

    @classmethod
    def register(cls, engine_name: str, renderer_cls: Type[BaseRenderer]) -> None:
        cls._registry[engine_name] = renderer_cls

    @classmethod
    def available_engines(cls) -> List[str]:
        return sorted(cls._registry.keys())

    @classmethod
    def get(
        cls,
        engine_name: str,
        config: AppConfig,
        project_root: Path = PROJECT_ROOT,
    ) -> BaseRenderer:
        renderer_cls = cls._registry.get(engine_name)
        if renderer_cls is None:
            raise RendererError(
                f"Unknown render engine {engine_name!r}. Available: {cls.available_engines()}"
            )
        return renderer_cls(config=config, project_root=project_root)


__all__ = [
    "AIVideoRenderer",
    "BaseRenderer",
    "BlenderRenderer",
    "MCBotRenderer",
    "RendererError",
    "RendererRegistry",
]
