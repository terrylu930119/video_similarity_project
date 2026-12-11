"""
Live hardware telemetry and GPU model lifecycle management.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import psutil
import torch
from backend.config import CACHE_DIR
from core.cache import FeatureCache
from core.text.v2_extractor import text_model_manager
from core.visual.v2_extractor import visual_backbone_manager


def get_telemetry() -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
    vram_alloc = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1) if gpu_available else 0.0
    vram_reserved = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 1) if gpu_available else 0.0
    vram_total = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
        if gpu_available
        else 0.0
    )

    loaded_models: List[str] = []
    if visual_backbone_manager.is_loaded("dinov2_small"):
        loaded_models.append("DINOv2-Small")
    t_stat = text_model_manager.status()
    for wm in t_stat["whisper_loaded"]:
        loaded_models.append(f"Faster-Whisper-{wm}")
    if t_stat["embedder_loaded"]:
        loaded_models.append("Multilingual-MPNet")

    cache = FeatureCache(CACHE_DIR)
    return {
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "vram_allocated_mb": vram_alloc,
        "vram_reserved_mb": vram_reserved,
        "vram_total_mb": vram_total,
        "ram_process_mb": round(proc.memory_info().rss / (1024 ** 2), 1),
        "ram_system_pct": vm.percent,
        "cpu_pct": psutil.cpu_percent(interval=None),
        "loaded_models": loaded_models,
        "cache_size_mb": cache.total_size_mb(),
    }


def unload_all_models() -> Dict[str, Any]:
    visual_backbone_manager.unload_all()
    text_model_manager.unload_all()
    return get_telemetry()
