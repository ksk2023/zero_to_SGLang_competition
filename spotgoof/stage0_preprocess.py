"""Stage 0: Lightweight CPU visual prior preprocessing powered by FFmpeg/FFprobe.

Zero heavy Python CV dependencies required: works out of the box on both local dev
machines and offline AMD ROCm containers using standard ffmpeg/ffprobe.
"""

from __future__ import annotations

import base64
import json
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class VideoMeta:
    video_path: str
    video_id: str
    width: int
    height: int
    fps: float
    duration_sec: float
    nb_frames: int


@dataclass
class ShotSegment:
    shot_id: int
    t_start: float
    t_end: float
    anchor_sec: float


@dataclass
class AnomalyWindow:
    t_start: float
    t_end: float
    peak_sec: float
    motion_spike_score: float
    reason: str = "CPU 帧差突变峰值窗口"


@dataclass
class ExtractedFrame:
    timestamp_sec: float
    path: str


@dataclass
class Stage0Bundle:
    meta: VideoMeta
    shots: List[ShotSegment]
    anomaly_windows: List[AnomalyWindow]
    global_frames: List[ExtractedFrame]
    work_dir: str
    preprocess_sec: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


def probe_video(video_path: str | Path) -> VideoMeta:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    info = json.loads(out)
    vstream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"),
        {},
    )
    width = int(vstream.get("width", 1280))
    height = int(vstream.get("height", 720))

    fps_str = vstream.get("r_frame_rate") or vstream.get("avg_frame_rate") or "24/1"
    try:
        num, den = fps_str.split("/")
        fps = float(num) / max(float(den), 1.0)
    except Exception:
        fps = 24.0

    duration = float(info.get("format", {}).get("duration") or vstream.get("duration") or 0.0)
    nb_frames_raw = vstream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else max(1, int(round(duration * fps)))

    return VideoMeta(
        video_path=str(path.resolve()),
        video_id=path.stem,
        width=width,
        height=height,
        fps=round(fps, 3),
        duration_sec=round(duration, 3),
        nb_frames=nb_frames,
    )


def detect_shots(meta: VideoMeta, scene_threshold: float = 0.32) -> List[ShotSegment]:
    """Detect shot boundaries using FFmpeg scene change filter."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        meta.video_path,
        "-vf",
        f"select='gt(scene,{scene_threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    cut_times: List[float] = []
    for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr):
        t = float(match.group(1))
        if 0.35 < t < max(0.4, meta.duration_sec - 0.35):
            if not cut_times or (t - cut_times[-1]) >= 0.45:
                cut_times.append(round(t, 2))

    boundaries = [0.0] + cut_times + [meta.duration_sec]
    shots: List[ShotSegment] = []
    for idx in range(len(boundaries) - 1):
        s = round(boundaries[idx], 2)
        e = round(boundaries[idx + 1], 2)
        if e - s < 0.15 and len(boundaries) > 2:
            continue
        shots.append(
            ShotSegment(
                shot_id=len(shots) + 1,
                t_start=s,
                t_end=e,
                anchor_sec=round((s + e) / 2.0, 2),
            )
        )
    if not shots:
        shots.append(
            ShotSegment(
                shot_id=1,
                t_start=0.0,
                t_end=meta.duration_sec,
                anchor_sec=round(meta.duration_sec / 2.0, 2),
            )
        )
    return shots


def detect_motion_anomaly_windows(
    meta: VideoMeta,
    top_k: int = 3,
    window_sec: float = 1.5,
    sample_fps: int = 6,
) -> List[AnomalyWindow]:
    """Compute lightweight grayscale frame-difference spike curve via FFmpeg rawvideo pipe."""
    w, h = 64, 36
    frame_bytes = w * h
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        meta.video_path,
        "-vf",
        f"fps={sample_fps},scale={w}:{h},format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw = proc.stdout
    n_frames = len(raw) // frame_bytes
    if n_frames < 3:
        mid = round(meta.duration_sec / 2.0, 2)
        return [
            AnomalyWindow(
                t_start=max(0.0, round(mid - window_sec / 2.0, 2)),
                t_end=min(meta.duration_sec, round(mid + window_sec / 2.0, 2)),
                peak_sec=mid,
                motion_spike_score=1.0,
                reason="短视频默认中心观察窗口",
            )
        ]

    # Adjacent frame MAE + second-order spike (captures sudden local flicker / pop-in)
    diffs: List[float] = []
    for i in range(1, n_frames):
        f_prev = raw[(i - 1) * frame_bytes : i * frame_bytes]
        f_curr = raw[i * frame_bytes : (i + 1) * frame_bytes]
        mae = sum(abs(a - b) for a, b in zip(f_prev, f_curr)) / frame_bytes
        diffs.append(mae)

    mean_d = sum(diffs) / max(len(diffs), 1)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(len(diffs), 1)
    std_d = math.sqrt(var_d) + 1e-6

    scored: List[Tuple[float, float]] = []
    for i, d in enumerate(diffs):
        t_sec = (i + 1) / float(sample_fps)
        if t_sec < 0.25 or t_sec > max(0.3, meta.duration_sec - 0.2):
            continue
        # Combine z-score and local second derivative spike
        prev_d = diffs[i - 1] if i > 0 else d
        next_d = diffs[i + 1] if i + 1 < len(diffs) else d
        local_jump = max(0.0, d - 0.5 * (prev_d + next_d))
        z = (d - mean_d) / std_d + 0.5 * (local_jump / std_d)
        scored.append((z, t_sec))

    scored.sort(key=lambda x: x[0], reverse=True)

    selected: List[AnomalyWindow] = []
    min_gap = max(0.9, window_sec * 0.75)
    for score, peak_sec in scored:
        if any(abs(peak_sec - w_item.peak_sec) < min_gap for w_item in selected):
            continue
        half = window_sec / 2.0
        s = max(0.0, round(peak_sec - half, 2))
        e = min(meta.duration_sec, round(peak_sec + half, 2))
        if e - s < 0.4:
            continue
        selected.append(
            AnomalyWindow(
                t_start=s,
                t_end=e,
                peak_sec=round(peak_sec, 2),
                motion_spike_score=round(max(0.0, score), 3),
                reason=f"帧差突变 z-score={score:.2f}（疑似瞬时穿模/闪烁/镜头跳变）",
            )
        )
        if len(selected) >= top_k:
            break

    if not selected:
        mid = round(meta.duration_sec / 2.0, 2)
        selected.append(
            AnomalyWindow(
                t_start=max(0.0, round(mid - window_sec / 2.0, 2)),
                t_end=min(meta.duration_sec, round(mid + window_sec / 2.0, 2)),
                peak_sec=mid,
                motion_spike_score=0.5,
                reason="兜底中心时间窗",
            )
        )

    selected.sort(key=lambda x: x.t_start)
    return selected


def extract_frame_at(
    video_path: str,
    timestamp_sec: float,
    out_path: str | Path,
    max_side: int = 768,
) -> str:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"scale='if(gte(iw,ih),min({max_side},iw),-2)':'if(gte(iw,ih),-2,min({max_side},ih))'"
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, timestamp_sec):.3f}",
        "-i",
        video_path,
        "-frames:v",
        "1",
        "-vf",
        vf,
        "-q:v",
        "3",
        str(out_p),
    ]
    subprocess.run(cmd, check=True)
    return str(out_p)


def extract_uniform_keyframes(
    meta: VideoMeta,
    num_frames: int,
    out_dir: str | Path,
    max_side: int = 768,
    prefix: str = "global",
) -> List[ExtractedFrame]:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    n = max(2, num_frames)
    margin = min(0.15, meta.duration_sec * 0.05)
    usable = max(0.05, meta.duration_sec - 2 * margin)

    frames: List[ExtractedFrame] = []
    for i in range(n):
        ts = margin + usable * (i / max(n - 1, 1))
        ts = round(min(max(0.0, ts), max(0.0, meta.duration_sec - 0.05)), 2)
        fpath = out_root / f"{prefix}_{i:02d}_{ts:.2f}s.jpg"
        extract_frame_at(meta.video_path, ts, fpath, max_side=max_side)
        frames.append(ExtractedFrame(timestamp_sec=ts, path=str(fpath)))
    return frames


def build_contact_sheet(
    meta: VideoMeta,
    t_start: float,
    t_end: float,
    out_path: str | Path,
    grid: Tuple[int, int] = (3, 3),
    cell_width: int = 384,
) -> str:
    """Create a high-density temporal contact sheet (grid_cols x grid_rows) for a suspect window."""
    cols, rows = grid
    total_cells = max(2, cols * rows)
    span = max(0.3, t_end - t_start)
    fps = total_cells / span
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Try with timestamp overlay first; fallback cleanly if drawtext/freetype is unavailable
    vf_with_text = (
        f"fps={fps:.4f},"
        f"scale={cell_width}:-2,"
        f"drawtext=text='%{{pts\\:flt\\:{t_start:.2f}}}s':x=8:y=8:fontsize=20:"
        f"fontcolor=yellow:box=1:boxcolor=black@0.65,"
        f"tile={cols}x{rows}:padding=4:margin=4:color=black"
    )
    vf_plain = (
        f"fps={fps:.4f},"
        f"scale={cell_width}:-2,"
        f"tile={cols}x{rows}:padding=4:margin=4:color=black"
    )

    for vf in (vf_with_text, vf_plain):
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, t_start):.3f}",
            "-t",
            f"{span:.3f}",
            "-i",
            meta.video_path,
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-q:v",
            "2",
            str(out_p),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and out_p.exists() and out_p.stat().st_size > 0:
            return str(out_p)

    # Final fallback: single mid-frame
    extract_frame_at(meta.video_path, (t_start + t_end) / 2.0, out_p, max_side=cell_width * 2)
    return str(out_p)


def build_roi_zoom_crop(
    meta: VideoMeta,
    timestamp_sec: float,
    bbox_1000: List[int],
    out_path: str | Path,
    zoom_scale: float = 2.0,
    pad_ratio: float = 0.08,
) -> str:
    """Crop full-resolution ROI around bbox_1000 and upscale for fine-grained inspection."""
    x1, y1, x2, y2 = bbox_1000
    bw = max(60, x2 - x1)
    bh = max(60, y2 - y1)
    px1 = max(0, int((x1 - bw * pad_ratio) / 1000.0 * meta.width))
    py1 = max(0, int((y1 - bh * pad_ratio) / 1000.0 * meta.height))
    px2 = min(meta.width, int((x2 + bw * pad_ratio) / 1000.0 * meta.width))
    py2 = min(meta.height, int((y2 + bh * pad_ratio) / 1000.0 * meta.height))
    cw = max(32, (px2 - px1) // 2 * 2)
    ch = max(32, (py2 - py1) // 2 * 2)
    tw = min(1024, max(256, int(cw * zoom_scale) // 2 * 2))
    th = min(1024, max(256, int(ch * zoom_scale) // 2 * 2))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, timestamp_sec):.3f}",
        "-i",
        meta.video_path,
        "-frames:v",
        "1",
        "-vf",
        f"crop={cw}:{ch}:{px1}:{py1},scale={tw}:{th}:flags=lanczos",
        "-q:v",
        "2",
        str(out_p),
    ]
    subprocess.run(cmd, check=True)
    return str(out_p)


def encode_image_data_url(image_path: str | Path) -> str:
    data = Path(image_path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def run_stage0(
    video_path: str | Path,
    work_dir: str | Path,
    num_global_frames: int = 10,
    max_image_side: int = 768,
    scene_threshold: float = 0.32,
    top_k_anomaly_windows: int = 3,
    anomaly_window_sec: float = 1.5,
) -> Stage0Bundle:
    import time

    t0 = time.perf_counter()
    meta = probe_video(video_path)
    wd = Path(work_dir) / meta.video_id
    wd.mkdir(parents=True, exist_ok=True)

    shots = detect_shots(meta, scene_threshold=scene_threshold)
    anomaly_windows = detect_motion_anomaly_windows(
        meta,
        top_k=top_k_anomaly_windows,
        window_sec=anomaly_window_sec,
    )
    global_frames = extract_uniform_keyframes(
        meta,
        num_frames=num_global_frames,
        out_dir=wd / "global_frames",
        max_side=max_image_side,
        prefix="global",
    )

    elapsed = round(time.perf_counter() - t0, 3)
    return Stage0Bundle(
        meta=meta,
        shots=shots,
        anomaly_windows=anomaly_windows,
        global_frames=global_frames,
        work_dir=str(wd),
        preprocess_sec=elapsed,
    )
