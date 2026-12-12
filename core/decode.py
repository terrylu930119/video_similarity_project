"""
Fast in-memory video & audio decoder using PyAV with FFmpeg fallback.

Eliminates disk JPEG frame spam and temporary WAV segmentation by decoding
adaptively sampled RGB frames and mono float32 audio directly into memory.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import av
import cv2
import numpy as np
from utils.logger import logger


class JobCanceledError(RuntimeError):
    """Raised when a cooperative cancellation event is triggered during decode or extraction."""


@dataclass
class VideoInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    total_frames: int
    has_audio: bool


@dataclass
class DecodedMedia:
    info: VideoInfo
    frames: np.ndarray          # (T, H, W, 3) uint8 RGB (already consensus-cropped if enabled)
    timestamps: np.ndarray      # (T,) float32 seconds
    crop_box: Tuple[int, int, int, int]  # (top, bottom, left, right) in resized frame coords
    audio_32k: Optional[np.ndarray]      # (N,) float32 mono 32kHz
    audio_16k: Optional[np.ndarray]      # (M,) float32 mono 16kHz
    motion_grids: Optional[np.ndarray] = None  # (T, 8, 8) float32 normalized motion energy map
    frame_motion: Optional[np.ndarray] = None  # (T,) float32 mean consecutive pixel L1 diff [0..255]


def choose_sample_fps(duration: float, max_frames: int = 600) -> float:
    """Adaptive sampling rate based on video duration."""
    if duration <= 0:
        return 1.0
    if duration <= 30.0:
        fps = 2.0
    elif duration <= 300.0:
        fps = 1.0
    elif duration <= 1200.0:
        fps = 0.5
    else:
        fps = 0.25
    if duration * fps > max_frames:
        fps = max_frames / duration
    return fps


def compute_motion_features(frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (T, 8, 8) L2-normalized spatial motion maps and (T,) scalar motion magnitudes."""
    n = len(frames)
    if n == 0:
        return np.empty((0, 8, 8), dtype=np.float32), np.empty((0,), dtype=np.float32)
    if n == 1:
        return np.zeros((1, 8, 8), dtype=np.float32), np.zeros((1,), dtype=np.float32)

    grays = np.empty((n, 64, 64), dtype=np.float32)
    for i, f in enumerate(frames):
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        grays[i] = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)

    diffs = np.abs(grays[1:] - grays[:-1])  # (T-1, 64, 64)
    scalar_diffs = diffs.mean(axis=(1, 2)).astype(np.float32)
    # Pool 64x64 -> 8x8 spatial motion grid
    grids_raw = diffs.reshape(n - 1, 8, 8, 8, 8).mean(axis=(2, 4))  # (T-1, 8, 8)

    motion_grids = np.zeros((n, 8, 8), dtype=np.float32)
    frame_motion = np.zeros((n,), dtype=np.float32)
    motion_grids[1:] = grids_raw
    motion_grids[0] = grids_raw[0]
    frame_motion[1:] = scalar_diffs
    frame_motion[0] = scalar_diffs[0]

    flat = motion_grids.reshape(n, -1)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    valid = (norms[:, 0] > 1e-3)
    flat[valid] = flat[valid] / norms[valid]
    flat[~valid] = 0.0
    return flat.reshape(n, 8, 8).astype(np.float32), frame_motion


def probe_video(video_path: str) -> VideoInfo:
    """Fast metadata probe via PyAV with OpenCV fallback."""
    try:
        with av.open(video_path) as container:
            v_stream = next((s for s in container.streams if s.type == "video"), None)
            a_stream = next((s for s in container.streams if s.type == "audio"), None)
            if v_stream is None:
                raise ValueError(f"No video stream in {video_path}")
            fps = float(v_stream.average_rate or v_stream.guessed_rate or 30.0)
            width = int(v_stream.width or 0)
            height = int(v_stream.height or 0)
            if v_stream.duration is not None and v_stream.time_base is not None:
                duration = float(v_stream.duration * v_stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)
            else:
                duration = 0.0
            total_frames = int(v_stream.frames or round(duration * fps))
            return VideoInfo(
                path=video_path,
                duration=max(0.0, duration),
                width=width,
                height=height,
                fps=fps,
                total_frames=total_frames,
                has_audio=a_stream is not None,
            )
    except Exception as e:
        logger.debug(f"PyAV probe fallback to OpenCV for {video_path}: {e}")
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            duration = total_frames / fps if fps > 0 else 0.0
            return VideoInfo(
                path=video_path,
                duration=duration,
                width=width,
                height=height,
                fps=fps,
                total_frames=total_frames,
                has_audio=True,
            )
        finally:
            cap.release()


def _resize_max_side(img_rgb: np.ndarray, max_side: int = 320) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if max(h, w) <= max_side:
        return img_rgb
    scale = max_side / float(max(h, w))
    nh, nw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
    return cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def compute_consensus_crop(
    frames: np.ndarray,
    black_thr: int = 14,
    max_border_frac: float = 0.25,
) -> Tuple[int, int, int, int]:
    """
    Compute a single video-level consensus letterbox/pillarbox crop box
    across sampled frames using median border detection.
    """
    if len(frames) == 0:
        return (0, 0, 0, 0)
    _, h, w, _ = frames.shape
    sample_idx = np.linspace(0, len(frames) - 1, min(16, len(frames)), dtype=int)
    tops, bottoms, lefts, rights = [], [], [], []
    max_v = int(h * max_border_frac)
    max_h = int(w * max_border_frac)

    for idx in sample_idx:
        gray = cv2.cvtColor(frames[idx], cv2.COLOR_RGB2GRAY)
        row_mean = gray.mean(axis=1)
        col_mean = gray.mean(axis=0)

        t = 0
        while t < max_v and row_mean[t] <= black_thr:
            t += 1
        b = h - 1
        while b > h - 1 - max_v and row_mean[b] <= black_thr:
            b -= 1
        l = 0
        while l < max_h and col_mean[l] <= black_thr:
            l += 1
        r = w - 1
        while r > w - 1 - max_h and col_mean[r] <= black_thr:
            r -= 1

        tops.append(t)
        bottoms.append(b)
        lefts.append(l)
        rights.append(r)

    top = int(np.median(tops))
    bottom = int(np.median(bottoms))
    left = int(np.median(lefts))
    right = int(np.median(rights))

    # Guard against over-cropping dark scenes
    if (bottom - top) < h * 0.45 or (right - left) < w * 0.45:
        return (0, h - 1, 0, w - 1)
    return (top, bottom, left, right)


def apply_crop_box(frames: np.ndarray, crop_box: Tuple[int, int, int, int]) -> np.ndarray:
    top, bottom, left, right = crop_box
    if len(frames) == 0:
        return frames
    _, h, w, _ = frames.shape
    if top <= 2 and left <= 2 and bottom >= h - 3 and right >= w - 3:
        return frames
    return frames[:, top:bottom + 1, left:right + 1, :]


def _decode_video_frames_pyav(
    video_path: str,
    sample_fps: float,
    max_side: int = 320,
    max_frames: int = 600,
    cancel_ev: Optional[threading.Event] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    frames_list: List[np.ndarray] = []
    ts_list: List[float] = []
    step = 1.0 / max(1e-8, sample_fps)
    next_t = 0.0
    last_t = 0.0

    with av.open(video_path) as container:
        v_stream = next((s for s in container.streams if s.type == "video"), None)
        if v_stream is None:
            raise ValueError(f"No video stream in {video_path}")
        v_stream.thread_type = "AUTO"
        tb = float(v_stream.time_base) if v_stream.time_base else (1.0 / 30.0)
        fps_guess = float(v_stream.average_rate or v_stream.guessed_rate or 30.0)

        for idx, frame in enumerate(container.decode(v_stream)):
            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCanceledError("解碼已取消")
            if frame.pts is not None:
                t = float(frame.pts * tb)
            else:
                t = idx / fps_guess
            last_t = max(last_t, t)
            if t + 1e-4 >= next_t:
                rgb = frame.to_ndarray(format="rgb24")
                frames_list.append(_resize_max_side(rgb, max_side=max_side))
                ts_list.append(t)
                next_t = t + step
                if len(frames_list) >= max_frames:
                    break

    if not frames_list:
        return np.empty((0, max_side, max_side, 3), dtype=np.uint8), np.empty((0,), dtype=np.float32), last_t

    # Ensure uniform shape in case of dynamic resolution streams
    h0, w0 = frames_list[0].shape[:2]
    uniform = [
        f if f.shape[:2] == (h0, w0) else cv2.resize(f, (w0, h0), interpolation=cv2.INTER_AREA)
        for f in frames_list
    ]
    return np.stack(uniform, axis=0), np.asarray(ts_list, dtype=np.float32), last_t


def _decode_audio_pyav(
    video_path: str,
    target_sr: int = 32000,
    cancel_ev: Optional[threading.Event] = None,
) -> Optional[np.ndarray]:
    try:
        with av.open(video_path) as container:
            a_stream = next((s for s in container.streams if s.type == "audio"), None)
            if a_stream is None:
                return None
            resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
            chunks: List[np.ndarray] = []
            for frame in container.decode(a_stream):
                if cancel_ev is not None and cancel_ev.is_set():
                    raise JobCanceledError("音訊解碼已取消")
                out_frames = resampler.resample(frame)
                for of in out_frames:
                    arr = of.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr[0]
                    chunks.append(arr.astype(np.float32, copy=False))
            # Flush resampler
            for of in resampler.resample(None):
                arr = of.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32, copy=False))
            if not chunks:
                return None
            audio = np.concatenate(chunks, axis=0)
            if audio.size < target_sr * 0.25:
                return None
            return audio
    except JobCanceledError:
        raise
    except Exception as e:
        logger.debug(f"PyAV audio decode failed for {video_path}, trying ffmpeg pipe: {e}")
        return _decode_audio_ffmpeg(video_path, target_sr=target_sr, cancel_ev=cancel_ev)


def _decode_audio_ffmpeg(
    video_path: str,
    target_sr: int = 32000,
    cancel_ev: Optional[threading.Event] = None,
    timeout_sec: float = 120.0,
) -> Optional[np.ndarray]:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", video_path, "-vn", "-ac", "1", "-ar", str(target_sr),
        "-f", "f32le", "pipe:1",
    ]
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.monotonic() + timeout_sec
        while proc.poll() is None:
            if cancel_ev is not None and cancel_ev.is_set():
                proc.kill()
                proc.communicate()
                raise JobCanceledError("FFmpeg 音訊解碼已取消")
            if time.monotonic() > deadline:
                proc.kill()
                proc.communicate()
                logger.warning(f"FFmpeg audio decode timed out ({timeout_sec}s): {video_path}")
                return None
            # Drain both pipes while FFmpeg is running. Waiting for exit first
            # deadlocks as soon as the raw audio exceeds the OS pipe buffer.
            try:
                stdout, _ = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
        else:
            stdout, _ = proc.communicate()
        if proc.returncode != 0 or not stdout:
            return None
        audio = np.frombuffer(stdout, dtype=np.float32).copy()
        return audio if audio.size >= target_sr * 0.25 else None
    except JobCanceledError:
        raise
    except Exception:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.communicate()
        return None


def downsample_32k_to_16k(audio_32k: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if audio_32k is None or audio_32k.size == 0:
        return None
    from scipy.signal import resample_poly
    return resample_poly(audio_32k, up=1, down=2).astype(np.float32)


def decode_media(
    video_path: str,
    sample_fps: Optional[float] = None,
    max_side: int = 320,
    max_frames: int = 600,
    decode_audio: bool = True,
    autocrop: bool = True,
    cancel_ev: Optional[threading.Event] = None,
) -> DecodedMedia:
    """Decode adaptively sampled RGB frames and mono float32 audio in memory."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if cancel_ev is not None and cancel_ev.is_set():
        raise JobCanceledError("任務已取消")

    info = probe_video(video_path)
    fps_to_use = sample_fps if sample_fps is not None else choose_sample_fps(info.duration, max_frames=max_frames)

    if info.duration > 0:
        fps_to_use = min(fps_to_use, max_frames / info.duration)
    frames, timestamps, last_t = _decode_video_frames_pyav(
        video_path, sample_fps=fps_to_use, max_side=max_side, max_frames=max_frames, cancel_ev=cancel_ev
    )
    if not len(frames):
        raise ValueError("影片沒有可解碼的影格")
    if info.duration <= 0.0 and last_t > 0.0:
        info.duration = last_t

    crop_box = compute_consensus_crop(frames) if (autocrop and len(frames) > 0) else (0, 0, 0, 0)
    if autocrop and len(frames) > 0:
        frames = apply_crop_box(frames, crop_box)

    motion_grids, frame_motion = compute_motion_features(frames)

    audio_32k = _decode_audio_pyav(video_path, target_sr=32000, cancel_ev=cancel_ev) if (decode_audio and info.has_audio) else None
    audio_16k = downsample_32k_to_16k(audio_32k) if audio_32k is not None else None

    return DecodedMedia(
        info=info,
        frames=frames,
        timestamps=timestamps,
        crop_box=crop_box,
        audio_32k=audio_32k,
        audio_16k=audio_16k,
        motion_grids=motion_grids,
        frame_motion=frame_motion,
    )


def generate_thumbnail(video_path: str, out_path: Path, max_width: int = 480) -> Optional[Path]:
    """Extract a representative non-black thumbnail frame as JPEG/WebP."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with av.open(video_path) as container:
            v_stream = next((s for s in container.streams if s.type == "video"), None)
            if v_stream is None:
                return None
            dur = float(v_stream.duration * v_stream.time_base) if (v_stream.duration and v_stream.time_base) else 0.0
            target_sec = min(max(0.5, dur * 0.15), 10.0) if dur > 0 else 0.5
            container.seek(int(target_sec * av.time_base))
            best_rgb = None
            for idx, frame in enumerate(container.decode(v_stream)):
                rgb = frame.to_ndarray(format="rgb24")
                if rgb.mean() > 12.0 or idx >= 5:
                    best_rgb = rgb
                    break
            if best_rgb is None:
                return None
            h, w = best_rgb.shape[:2]
            if w > max_width:
                nh = max(16, int(round(h * (max_width / float(w)))))
                best_rgb = cv2.resize(best_rgb, (max_width, nh), interpolation=cv2.INTER_AREA)
            bgr = cv2.cvtColor(best_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            return out_path
    except Exception as e:
        logger.warning(f"Thumbnail generation failed for {video_path}: {e}")
        return None
