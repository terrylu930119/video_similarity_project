"""
V2 GPU-accelerated batched visual feature extractor.

DINOv2-Small using direct numpy->tensor FP16 batched inference without disk JPEG roundtrips.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from core.model_store import model_snapshot
from utils.gpu_utils import gpu_manager
from utils.logger import logger


MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "dinov2_small": {
        "hf_id": "facebook/dinov2-small",
        "size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "sim_floor": 0.77,
        "high_ceil": 0.96,
    },
}


class VisualBackboneManager:
    """Thread-safe lazy loader & cache for visual backbones."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded: Dict[str, torch.nn.Module] = {}

    def get(self, model_key: str) -> Tuple[torch.nn.Module, Dict[str, Any]]:
        if model_key not in MODEL_SPECS:
            raise ValueError(f"Unknown visual model: {model_key}. Choices: {list(MODEL_SPECS)}")
        spec = MODEL_SPECS[model_key]
        with self._lock:
            if model_key in self._loaded:
                return self._loaded[model_key], spec
            gpu_manager.initialize()
            device = gpu_manager.get_device()
            hf_id = spec["hf_id"]
            logger.info(f"[VisualV2] Loading {model_key} ({hf_id}) on {device}...")

            from transformers import AutoModel

            model_path = model_snapshot(hf_id, ("config.json", "model.safetensors"))
            model = AutoModel.from_pretrained(model_path, local_files_only=True)

            model = model.to(device).eval()
            if device.type == "cuda":
                model = model.half()
            self._loaded[model_key] = model
            logger.info(f"[VisualV2] {model_key} ready.")
            return model, spec

    def unload_all(self) -> None:
        with self._lock:
            self._loaded.clear()
        gpu_manager.clear_gpu_memory()

    def is_loaded(self, model_key: str) -> bool:
        return model_key in self._loaded


visual_backbone_manager = VisualBackboneManager()


def _preprocess_frames_to_tensor(
    frames: np.ndarray,
    size: int,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Resize (T, H, W, 3) uint8 RGB frames and normalize into (T, 3, size, size) float32 tensor."""
    resized = np.empty((len(frames), size, size, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        if f.shape[0] == size and f.shape[1] == size:
            resized[i] = f
        else:
            resized[i] = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)

    t = torch.from_numpy(resized).to(device).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    t.sub_(mean_t).div_(std_t)
    return t


def extract_visual_features(
    frames: np.ndarray,
    model_key: str = "dinov2_small",
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract L2-normalized global frame embeddings (T, 768) float32 AND
    4x4 spatial patch grid embeddings (T, 16, 384) float16 in a single backbone pass.
    """
    if len(frames) == 0:
        return np.empty((0, 1), dtype=np.float32), np.empty((0, 16, 1), dtype=np.float16)

    model, spec = visual_backbone_manager.get(model_key)
    device = gpu_manager.get_device()

    embs = []
    patches = []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for i in range(0, len(frames), batch_size):
            batch = _preprocess_frames_to_tensor(
                frames[i:i + batch_size], spec["size"], spec["mean"], spec["std"], device
            )
            if use_amp:
                batch = batch.half()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    g_out, p_out = _forward_backbone_with_patches(model, model_key, batch)
            else:
                g_out, p_out = _forward_backbone_with_patches(model, model_key, batch)
            g_out = F.normalize(g_out.float(), p=2, dim=1)
            p_out = F.normalize(p_out.float(), p=2, dim=-1)
            embs.append(g_out.cpu().numpy())
            patches.append(p_out.half().cpu().numpy())

    return (
        np.concatenate(embs, axis=0).astype(np.float32),
        np.concatenate(patches, axis=0).astype(np.float16),
    )


def extract_visual_embeddings(
    frames: np.ndarray,
    model_key: str = "dinov2_small",
    batch_size: int = 64,
) -> np.ndarray:
    """
    Extract L2-normalized frame embeddings (T, D) float32 from RGB uint8 frames.
    """
    embs, _ = extract_visual_features(frames, model_key=model_key, batch_size=batch_size)
    return embs


def _forward_backbone_with_patches(
    model: torch.nn.Module, model_key: str, batch: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # dinov2: global [CLS, mean(patches)] + 4x4 spatially pooled patch grid (B, 16, 384)
    out = model(pixel_values=batch)
    tokens = out.last_hidden_state
    cls_tok = tokens[:, 0]
    patch_toks = tokens[:, 1:]  # (B, 256, C) for 224x224 patch14
    patch_mean = patch_toks.mean(dim=1)
    global_emb = torch.cat([cls_tok, patch_mean], dim=1)

    b, n_p, c = patch_toks.shape
    side = int(round(n_p ** 0.5))
    if side * side == n_p and side >= 4 and side % 4 == 0:
        grid = patch_toks.transpose(1, 2).reshape(b, c, side, side)
        k = side // 4
        pooled = F.avg_pool2d(grid, kernel_size=k, stride=k)  # (B, C, 4, 4)
        patch_grid = pooled.flatten(2).transpose(1, 2)        # (B, 16, C)
    else:
        patch_grid = patch_toks[:, :16, :]
    return global_emb, patch_grid


def compute_video_descriptor(frame_embs: np.ndarray) -> np.ndarray:
    """
    Compact video-level descriptor (mean + 2-half temporal pyramid) for fast
    1-vs-N and N-vs-N candidate pre-filtering.
    """
    if len(frame_embs) == 0:
        return np.zeros((1,), dtype=np.float32)
    g_mean = frame_embs.mean(axis=0)
    mid = max(1, len(frame_embs) // 2)
    h1 = frame_embs[:mid].mean(axis=0)
    h2 = frame_embs[mid:].mean(axis=0) if mid < len(frame_embs) else h1
    desc = np.concatenate([g_mean, h1, h2], axis=0)
    norm = np.linalg.norm(desc) + 1e-8
    return (desc / norm).astype(np.float32)
