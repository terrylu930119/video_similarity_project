"""
Deterministic 10-scenario benchmark dataset builder for Video Similarity Project.

Generates reproducible multi-scene videos with real TTS speech and distinct
synthetic audio tracks under benchmarks/corpus/, plus transformed variants
covering all 10 required evaluation scenarios and a 30-video batch corpus.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Any


CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"


BASE_SCRIPTS: List[Dict[str, Any]] = [
    {
        "id": "base_00",
        "has_speech": True,
        "speech": (
            "Deep space telescopes observe distant galaxies formed billions of years ago. "
            "Infrared sensors penetrate cosmic dust clouds to reveal newborn stars and planetary disks. "
            "Astronomers analyze spectral lines to measure chemical composition and redshift."
        ),
        "freq_a": 220,
        "freq_b": 330,
        "scenes": [
            "testsrc2=size=1280x720:rate=30",
            "mandelbrot=size=1280x720:rate=30:maxiter=60:start_scale=2.5:end_scale=0.3",
            "color=c=0x1d3557:size=1280x720:rate=30,drawbox=x=mod(t*180\\,1080):y=200:w=180:h=180:color=0xe63946@0.9:t=fill",
            "smptebars=size=1280x720:rate=30",
        ],
    },
    {
        "id": "base_01",
        "has_speech": True,
        "speech": (
            "Traditional sourdough baking relies on wild yeast fermentation and careful temperature control. "
            "Bakers fold the dough repeatedly to build gluten structure before overnight cold proofing. "
            "High steam inside the oven creates a crisp caramelized crust."
        ),
        "freq_a": 293,
        "freq_b": 440,
        "scenes": [
            "life=size=640x360:rate=30:ratio=0.4:mold=10,scale=1280:720:flags=neighbor",
            "color=c=0xf4a261:size=1280x720:rate=30,drawbox=x=300:y=mod(t*120\\,500):w=220:h=120:color=0x264653@0.9:t=fill",
            "rgbtestsrc=size=1280x720:rate=30",
            "cellauto=size=640x360:rate=30:rule=110,scale=1280:720:flags=neighbor",
        ],
    },
    {
        "id": "base_02",
        "has_speech": True,
        "speech": (
            "Modern timber skyscrapers combine cross laminated wood panels with steel reinforcement. "
            "Engineers design modular floor plates to reduce construction waste and carbon emissions. "
            "Acoustic insulation layers ensure quiet residential interiors."
        ),
        "freq_a": 349,
        "freq_b": 523,
        "scenes": [
            "gradients=size=1280x720:rate=30:speed=0.03",
            "color=c=0x2a9d8f:size=1280x720:rate=30,drawgrid=w=120:h=120:t=3:c=0xffffff@0.6",
            "haldclutsrc=8,scale=1280:720",
            "color=c=0x8ecae6:size=1280x720:rate=30,drawbox=x=mod(t*220\\,1000):y=mod(t*90\\,500):w=150:h=150:color=0xfb8500@0.9:t=fill",
        ],
    },
    {
        "id": "base_03",
        "has_speech": True,
        "speech": (
            "Hydrothermal vents along mid ocean ridges support thriving ecosystems without sunlight. "
            "Chemosynthetic bacteria convert mineral rich fluids into organic nutrients for tube worms. "
            "Autonomous submersibles map these volcanic trenches at extreme pressure."
        ),
        "freq_a": 196,
        "freq_b": 392,
        "scenes": [
            "sierpinski=size=1280x720:rate=30",
            "color=c=0x023047:size=1280x720:rate=30,drawbox=x=100:y=100:w=mod(t*150\\,900)+80:h=200:color=0x219ebc@0.8:t=fill",
            "yuvtestsrc=size=1280x720:rate=30",
            "color=c=0x6d597a:size=1280x720:rate=30,drawgrid=w=80:h=80:t=4:c=0xe56b6f@0.7",
        ],
    },
    {
        "id": "base_04",
        "has_speech": False,
        "speech": "",
        "freq_a": 261,
        "freq_b": 329,
        "scenes": [
            "color=c=0x2b2d42:size=1280x720:rate=30,drawbox=x=mod(t*260\\,1100):y=300:w=140:h=140:color=0xef233c@0.9:t=fill",
            "testsrc=size=1280x720:rate=30",
            "color=c=0xedf2f4:size=1280x720:rate=30,drawbox=x=500:y=mod(t*140\\,550):w=240:h=90:color=0x8d99ae@0.9:t=fill",
            "smptehdbars=size=1280x720:rate=30",
        ],
    },
    {
        "id": "base_05",
        "has_speech": False,
        "speech": "",
        "freq_a": 440,
        "freq_b": 554,
        "scenes": [
            "cellauto=size=640x360:rate=30:rule=30,scale=1280:720:flags=neighbor",
            "color=c=0x3a0ca3:size=1280x720:rate=30,drawbox=x=mod(t*190\\,1050):y=180:w=200:h=200:color=0x4cc9f0@0.9:t=fill",
            "pal75bars=size=1280x720:rate=30",
            "color=c=0x7209b7:size=1280x720:rate=30,drawgrid=w=160:h=90:t=5:c=0xf72585@0.75",
        ],
    },
    # Hard-negative sibling of base_00: same testsrc2/mandelbrot family & same TTS voice, different motion/script/timing
    {
        "id": "base_06_hardneg_visual",
        "has_speech": True,
        "speech": (
            "Urban bicycle networks reduce traffic congestion and improve daily commuter health. "
            "Protected intersections separate cyclists from turning vehicles at busy crossings."
        ),
        "freq_a": 587,
        "freq_b": 880,
        "scenes": [
            "testsrc2=size=1280x720:rate=30:alpha=200",
            "mandelbrot=size=1280x720:rate=30:maxiter=40:start_scale=1.2:end_scale=0.1",
            "color=c=0x1d3557:size=1280x720:rate=30,drawbox=x=900-mod(t*140\\,900):y=420:w=220:h=100:color=0xa8dadc@0.9:t=fill",
            "color=c=0x457b9d:size=1280x720:rate=30,drawgrid=w=64:h=64:t=2:c=0xf1faee@0.6",
        ],
    },
    # Hard-negative sibling of base_04: same dark background palette, different shapes & audio
    {
        "id": "base_07_hardneg_palette",
        "has_speech": False,
        "speech": "",
        "freq_a": 659,
        "freq_b": 784,
        "scenes": [
            "color=c=0x2b2d42:size=1280x720:rate=30,drawgrid=w=100:h=100:t=6:c=0x8d99ae@0.8",
            "color=c=0x1a1c29:size=1280x720:rate=30,drawbox=x=200:y=200:w=880:h=320:color=0x3d405b@0.9:t=4",
            "color=c=0x2b2d42:size=1280x720:rate=30,drawbox=x=mod(t*90\\,900):y=100:w=300:h=500:color=0xef233c@0.5:t=8",
            "color=c=0x2b2d42:size=1280x720:rate=30",
        ],
    },
]


def _run_ffmpeg(args: List[str]) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({' '.join(cmd)}): {proc.stderr}")


def _generate_tts_wav(text: str, wav_path: Path) -> None:
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 0; "
        f"$s.SetOutputToWaveFile('{str(wav_path).replace(chr(39), chr(39)*2)}'); "
        f"$s.Speak('{text.replace(chr(39), chr(39)*2)}'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
    if proc.returncode != 0 or not wav_path.exists():
        raise RuntimeError(f"TTS generation failed: {proc.stderr}")


def _build_base_video(spec: Dict[str, Any], out_dir: Path) -> Path:
    vid_id = spec["id"]
    out_path = out_dir / f"{vid_id}.mp4"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path

    tmp_dir = out_dir / "_tmp" / vid_id
    tmp_dir.mkdir(parents=True, exist_ok=True)

    scene_files: List[Path] = []
    for idx, vf_src in enumerate(spec["scenes"]):
        sc_path = tmp_dir / f"scene_{idx}.mp4"
        _run_ffmpeg([
            "-f", "lavfi", "-t", "6", "-i", vf_src,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(sc_path),
        ])
        scene_files.append(sc_path)

    concat_list = tmp_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in scene_files),
        encoding="utf-8",
    )
    silent_video = tmp_dir / "video_only.mp4"
    _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(silent_video)])

    # Audio track (24s): either TTS speech + low melody OR distinct multi-tone rhythm
    audio_wav = tmp_dir / "audio.wav"
    fa, fb = spec["freq_a"], spec["freq_b"]
    if spec["has_speech"] and spec["speech"]:
        speech_wav = tmp_dir / "speech.wav"
        _generate_tts_wav(spec["speech"], speech_wav)
        _run_ffmpeg([
            "-i", str(speech_wav),
            "-f", "lavfi", "-t", "24", "-i", f"sine=frequency={fa}:sample_rate=44100",
            "-f", "lavfi", "-t", "24", "-i", f"sine=frequency={fb}:sample_rate=44100",
            "-filter_complex",
            "[0:a]aresample=44100,apad=whole_dur=24[sp];"
            "[1:a]volume=0.06[s1];[2:a]volume=0.04[s2];"
            "[sp][s1][s2]amix=inputs=3:duration=first:dropout_transition=0[aout]",
            "-map", "[aout]", "-ac", "1", "-ar", "44100", str(audio_wav),
        ])
    else:
        _run_ffmpeg([
            "-f", "lavfi", "-t", "24", "-i",
            f"aevalsrc=0.25*sin(2*PI*{fa}*t*(1+0.5*floor(mod(t\\,4))))+0.2*sin(2*PI*{fb}*t)*gt(mod(t\\,1)\\,0.3):s=44100",
            "-ac", "1", "-ar", "44100", str(audio_wav),
        ])

    _run_ffmpeg([
        "-i", str(silent_video), "-i", str(audio_wav),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest",
        str(out_path),
    ])
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_path


def _build_batch_filler(idx: int, out_dir: Path) -> Path:
    out_path = out_dir / f"batch_{idx:02d}.mp4"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path
    r = (37 * idx + 50) % 200 + 30
    g = (73 * idx + 90) % 200 + 30
    b = (113 * idx + 40) % 200 + 30
    freq = 180 + (idx * 37) % 600
    hex_c = f"0x{r:02x}{g:02x}{b:02x}"
    box_c = f"0x{(255-r):02x}{(255-g):02x}{(255-b):02x}"
    _run_ffmpeg([
        "-f", "lavfi", "-i",
        f"color=c={hex_c}:size=640x360:rate=24:duration=12,drawbox=x=mod(t*{60+idx*11}\\,480):y={(idx*23)%220}:w=140:h=100:color={box_c}@0.9:t=fill",
        "-f", "lavfi", "-t", "12", "-i",
        f"aevalsrc=0.25*sin(2*PI*{freq}*t*(1+0.25*floor(mod(t\\,3)))):s=32000",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-shortest", str(out_path),
    ])
    return out_path


def _make_variant(src: Path, out: Path, args: List[str]) -> Path:
    if out.exists() and out.stat().st_size > 5_000:
        return out
    _run_ffmpeg(["-i", str(src), *args, str(out)])
    return out


def build_corpus() -> Dict[str, Any]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    base_dir = CORPUS_DIR / "base"
    var_dir = CORPUS_DIR / "variants"
    batch_dir = CORPUS_DIR / "batch"
    base_dir.mkdir(exist_ok=True)
    var_dir.mkdir(exist_ok=True)
    batch_dir.mkdir(exist_ok=True)

    bases: Dict[str, Path] = {}
    for spec in BASE_SCRIPTS:
        bases[spec["id"]] = _build_base_video(spec, base_dir)

    b0 = bases["base_00"]
    b1 = bases["base_01"]
    b4 = bases["base_04"]
    b5 = bases["base_05"]

    pairs: List[Dict[str, Any]] = []

    def add_pair(scenario: str, ref: Path, target: Path, expected_match: bool,
                 gt_ref_start: float | None = None, gt_ref_end: float | None = None,
                 notes: str = "") -> None:
        pairs.append({
            "scenario": scenario,
            "ref": str(ref),
            "target": str(target),
            "expected_match": expected_match,
            "gt_ref_start": gt_ref_start,
            "gt_ref_end": gt_ref_end,
            "notes": notes,
        })

    # 1. Identical
    v_ident_0 = var_dir / "b0_identical.mp4"
    if not v_ident_0.exists():
        shutil.copy2(b0, v_ident_0)
    add_pair("identical", b0, v_ident_0, True, 0.0, 24.0, "exact copy base_00")

    v_ident_4 = var_dir / "b4_identical.mp4"
    if not v_ident_4.exists():
        shutil.copy2(b4, v_ident_4)
    add_pair("identical", b4, v_ident_4, True, 0.0, 24.0, "exact copy base_04")

    # 2. Different resolution, codec & compression quality
    v_360p = _make_variant(b0, var_dir / "b0_360p_crf38.mp4", [
        "-vf", "scale=640:360", "-c:v", "libx264", "-crf", "38", "-c:a", "aac", "-b:a", "48k",
    ])
    add_pair("transcode_quality", b0, v_360p, True, 0.0, 24.0, "360p CRF38 48kbps")

    v_vp9 = _make_variant(b1, var_dir / "b1_vp9_480p.webm", [
        "-vf", "scale=854:480", "-c:v", "libvpx-vp9", "-crf", "36", "-b:v", "0", "-deadline", "realtime", "-cpu-used", "8",
        "-c:a", "libopus", "-b:a", "48k",
    ])
    add_pair("transcode_quality", b1, v_vp9, True, 0.0, 24.0, "480p WebM VP9")

    # 3. Crop, scale, black borders (letterbox) & watermark
    v_crop_wm = _make_variant(b0, var_dir / "b0_crop_border_wm.mp4", [
        "-vf",
        "crop=iw*0.85:ih*0.85:iw*0.075:ih*0.075,"
        "scale=960:540,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,"
        "drawbox=x=980:y=40:w=220:h=70:color=white@0.85:t=fill,"
        "drawbox=x=990:y=50:w=40:h=50:color=red@0.9:t=fill",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy",
    ])
    add_pair("crop_scale_border_watermark", b0, v_crop_wm, True, 0.0, 24.0, "15% crop + letterbox + corner logo")

    v_crop_b4 = _make_variant(b4, var_dir / "b4_crop_wm.mp4", [
        "-vf", "crop=iw*0.82:ih*0.82:iw*0.09:ih*0.09,pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,drawbox=x=40:y=40:w=180:h=60:color=yellow@0.8:t=fill",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy",
    ])
    add_pair("crop_scale_border_watermark", b4, v_crop_b4, True, 0.0, 24.0, "18% crop + pillar/letterbox + logo")

    # 4. Burned-in subtitle & banner overlay
    v_sub = _make_variant(b0, var_dir / "b0_subtitle_overlay.mp4", [
        "-vf",
        "drawbox=x=0:y=600:w=1280:h=90:color=black@0.75:t=fill,"
        "drawbox=x=160:y=625:w=960:h=35:color=white@0.95:t=fill,"
        "drawbox=x=0:y=0:w=1280:h=54:color=0x003366@0.85:t=fill",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy",
    ])
    add_pair("subtitle_overlay", b0, v_sub, True, 0.0, 24.0, "bottom subtitle bar + top banner")

    # 5. Brightness, color, contrast & grayscale filter
    v_color = _make_variant(b0, var_dir / "b0_color_bright.mp4", [
        "-vf", "eq=brightness=0.22:contrast=1.35:saturation=0.45,hue=h=25",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy",
    ])
    add_pair("color_brightness_filter", b0, v_color, True, 0.0, 24.0, "brightness+contrast+desat+hue")

    v_gray = _make_variant(b1, var_dir / "b1_grayscale.mp4", [
        "-vf", "hue=s=0,eq=brightness=-0.12:contrast=1.2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy",
    ])
    add_pair("color_brightness_filter", b1, v_gray, True, 0.0, 24.0, "grayscale + darker")

    # 6. Clip excerpt (sub-clip from middle)
    v_clip0 = _make_variant(b0, var_dir / "b0_clip_6_15.mp4", [
        "-ss", "6", "-t", "9", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-c:a", "aac",
    ])
    add_pair("clip_excerpt", b0, v_clip0, True, 6.0, 15.0, "9s excerpt [6s..15s] of 24s")

    v_clip1 = _make_variant(b1, var_dir / "b1_clip_8_16.mp4", [
        "-ss", "8", "-t", "8", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-c:a", "aac",
    ])
    add_pair("clip_excerpt", b1, v_clip1, True, 8.0, 16.0, "8s excerpt [8s..16s] of 24s")

    # 7. Playback speed & FPS change
    v_fast = _make_variant(b0, var_dir / "b0_speed_125x_60fps.mp4", [
        "-vf", "setpts=0.8*PTS,fps=60", "-af", "atempo=1.25",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac",
    ])
    add_pair("speed_fps_change", b0, v_fast, True, 0.0, 24.0, "1.25x speed + 60fps")

    v_slow = _make_variant(b1, var_dir / "b1_speed_080x_15fps.mp4", [
        "-vf", "setpts=1.25*PTS,fps=15", "-af", "atempo=0.80",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac",
    ])
    add_pair("speed_fps_change", b1, v_slow, True, 0.0, 24.0, "0.80x speed + 15fps")

    # 8. Partial overlap mashup (45% b0 + 55% b5)
    mashup_path = var_dir / "mashup_b0_b5.mp4"
    if not mashup_path.exists():
        part_a = var_dir / "_part_a.mp4"
        part_b = var_dir / "_part_b.mp4"
        _make_variant(b0, part_a, ["-ss", "4", "-t", "11", "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac"])
        _make_variant(b5, part_b, ["-ss", "0", "-t", "13", "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac"])
        _run_ffmpeg([
            "-i", str(part_a), "-i", str(part_b),
            "-filter_complex", "[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]",
            "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", str(mashup_path),
        ])
        part_a.unlink(missing_ok=True)
        part_b.unlink(missing_ok=True)
    add_pair("partial_overlap_mashup", b0, mashup_path, True, 4.0, 15.0, "11s b0 + 13s b5 mashup")

    # Replaced audio mashup (video of b0, audio of b5)
    v_re_audio = var_dir / "b0_replaced_audio.mp4"
    if not v_re_audio.exists():
        _run_ffmpeg([
            "-i", str(b0), "-i", str(b5),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest",
            str(v_re_audio),
        ])
    add_pair("partial_overlap_mashup", b0, v_re_audio, True, 0.0, 24.0, "same visual b0, replaced audio b5")

    # 9. Hard negatives & unrelated videos (expected_match = False)
    add_pair("hard_negatives", b0, bases["base_06_hardneg_visual"], False, None, None, "similar testsrc/mandelbrot style + same TTS voice, different content")
    add_pair("hard_negatives", b4, bases["base_07_hardneg_palette"], False, None, None, "similar dark palette, different shapes & audio")
    add_pair("hard_negatives", b0, b1, False, None, None, "unrelated speech videos")
    add_pair("hard_negatives", b1, bases["base_02"], False, None, None, "unrelated speech videos")
    add_pair("hard_negatives", bases["base_02"], bases["base_03"], False, None, None, "unrelated speech videos")
    add_pair("hard_negatives", b4, b5, False, None, None, "unrelated non-speech videos")
    add_pair("hard_negatives", b0, b4, False, None, None, "unrelated speech vs non-speech")

    # 10. Batch scale corpus (30 videos: 8 base + 3 variants of b0 + 19 fillers)
    batch_videos: List[str] = [str(p) for p in bases.values()]
    batch_videos.extend([str(v_360p), str(v_crop_wm), str(v_clip0)])
    for i in range(19):
        batch_videos.append(str(_build_batch_filler(i, batch_dir)))

    manifest = {
        "base_videos": {k: str(v) for k, v in bases.items()},
        "pairs": pairs,
        "batch_corpus": batch_videos,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_corpus()
    print(f"Built corpus: {len(m['base_videos'])} base, {len(m['pairs'])} pairs, {len(m['batch_corpus'])} batch videos")
