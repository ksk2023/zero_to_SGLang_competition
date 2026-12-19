"""Visualization generators: annotated PiP tracking video & 3:4 Xiaohongshu report card.

100% offline, zero external CDN or heavy Python dependencies.
"""

from __future__ import annotations

import html
import math
import subprocess
from pathlib import Path
from typing import List, Tuple

from spotgoof.schemas import DetectionReport, GoofEvent
from spotgoof.stage0_preprocess import (
    VideoMeta,
    build_roi_zoom_crop,
    encode_image_data_url,
    extract_frame_at,
)


def _bbox_to_pixels(
    bbox_1000: List[int], width: int, height: int
) -> Tuple[int, int, int, int]:
    x1 = max(0, min(width - 2, int(round(bbox_1000[0] / 1000.0 * width))))
    y1 = max(0, min(height - 2, int(round(bbox_1000[1] / 1000.0 * height))))
    x2 = max(x1 + 20, min(width, int(round(bbox_1000[2] / 1000.0 * width))))
    y2 = max(y1 + 20, min(height, int(round(bbox_1000[3] / 1000.0 * height))))
    return x1, y1, (x2 - x1) // 2 * 2, (y2 - y1) // 2 * 2


def render_annotated_video(
    report: DetectionReport,
    out_mp4: str | Path,
) -> str:
    """Render video with red tracking boxes and top-right 2x magnifier PiP during goof intervals."""
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    src = report.video_path

    if not report.goof_events:
        # No goof detected: copy cleanly
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            src,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "copy",
            str(out_p),
        ]
        subprocess.run(cmd, check=True)
        return str(out_p)

    # Build FFmpeg filter_complex:
    # 1. Draw red bounding box on base stream during each goof interval
    # 2. Overlay top-right 2x zoomed magnifier PiP for the highest-confidence goof
    draw_filters: List[str] = []
    for ev in report.goof_events[:5]:
        x, y, bw, bh = _bbox_to_pixels(ev.bbox_1000, report.width, report.height)
        enable = f"between(t,{ev.t_start:.2f},{ev.t_end:.2f})"
        draw_filters.append(
            f"drawbox=x={x}:y={y}:w={bw}:h={bh}:color=red@0.92:t=4:enable='{enable}'"
        )

    top_ev = max(report.goof_events, key=lambda e: e.confidence)
    tx, ty, tbw, tbh = _bbox_to_pixels(top_ev.bbox_1000, report.width, report.height)
    pip_w = max(140, min(int(report.width * 0.34), 380)) // 2 * 2
    pip_h = max(100, min(int(pip_w * tbh / max(1, tbw)), int(report.height * 0.38))) // 2 * 2
    top_enable = f"between(t,{top_ev.t_start:.2f},{top_ev.t_end:.2f})"

    base_chain = ",".join(draw_filters)
    filter_complex = (
        f"[0:v]split=2[main_in][pip_in];"
        f"[main_in]{base_chain}[boxed];"
        f"[pip_in]crop={tbw}:{tbh}:{tx}:{ty},"
        f"scale={pip_w}:{pip_h}:flags=lanczos,"
        f"pad=iw+8:ih+8:4:4:color=red[pip];"
        f"[boxed][pip]overlay=W-w-16:16:enable='{top_enable}'[vout]"
    )

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        src,
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(out_p),
    ]
    subprocess.run(cmd, check=True)
    return str(out_p)


def _render_radar_svg(dimension_scores: dict[str, int]) -> str:
    labels = list(dimension_scores.keys()) or ["结构", "物理", "连贯", "纹理"]
    values = [max(0, min(100, int(dimension_scores.get(k, 80)))) for k in labels]
    cx, cy, radius = 150.0, 125.0, 78.0
    n = len(labels)

    def pt(idx: int, frac: float) -> Tuple[float, float]:
        ang = -math.pi / 2.0 + 2.0 * math.pi * idx / n
        return cx + radius * frac * math.cos(ang), cy + radius * frac * math.sin(ang)

    rings = []
    for f in (0.33, 0.66, 1.0):
        pts = " ".join(f"{pt(i, f)[0]:.1f},{pt(i, f)[1]:.1f}" for i in range(n))
        rings.append(
            f'<polygon points="{pts}" fill="none" stroke="rgba(148,163,184,0.28)" stroke-width="1"/>'
        )

    axes = []
    text_nodes = []
    for i, lbl in enumerate(labels):
        ex, ey = pt(i, 1.0)
        lx, ly = pt(i, 1.24)
        axes.append(
            f'<line x1="{cx}" y1="{cy}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="rgba(148,163,184,0.25)" stroke-width="1"/>'
        )
        text_nodes.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#e2e8f0" font-size="11" text-anchor="middle" dominant-baseline="middle">'
            f"{html.escape(lbl)} ({values[i]})</text>"
        )

    val_pts = " ".join(f"{pt(i, values[i] / 100.0)[0]:.1f},{pt(i, values[i] / 100.0)[1]:.1f}" for i in range(n))
    poly = (
        f'<polygon points="{val_pts}" fill="rgba(244,63,94,0.32)" stroke="#fb7185" stroke-width="2.5"/>'
    )
    return (
        '<svg viewBox="0 0 300 250" width="280" height="230" xmlns="http://www.w3.org/2000/svg">'
        + "".join(rings)
        + "".join(axes)
        + poly
        + "".join(text_nodes)
        + "</svg>"
    )


def render_report_card_html(
    report: DetectionReport,
    out_html: str | Path,
) -> str:
    """Generate a self-contained offline 3:4 Xiaohongshu AI Goof Inspection Report Card."""
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_p.parent / "_card_assets"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    meta = VideoMeta(
        video_path=report.video_path,
        video_id=report.video_id,
        width=report.width,
        height=report.height,
        fps=report.fps,
        duration_sec=report.duration_sec,
        nb_frames=max(1, int(report.duration_sec * report.fps)),
    )

    event_cards_html: List[str] = []
    for idx, ev in enumerate(report.goof_events[:3]):
        full_jpg = tmp_dir / f"ev_{idx}_full.jpg"
        roi_jpg = tmp_dir / f"ev_{idx}_roi.jpg"
        extract_frame_at(report.video_path, ev.keyframe_sec, full_jpg, max_side=640)
        build_roi_zoom_crop(meta, ev.keyframe_sec, ev.bbox_1000, roi_jpg, zoom_scale=2.0)

        full_uri = encode_image_data_url(full_jpg)
        roi_uri = encode_image_data_url(roi_jpg)
        x1, y1, x2, y2 = ev.bbox_1000
        box_style = (
            f"left:{x1/10.0:.1f}%;top:{y1/10.0:.1f}%;"
            f"width:{(x2-x1)/10.0:.1f}%;height:{(y2-y1)/10.0:.1f}%;"
        )
        pro_desc = html.escape(ev.description)
        sarcastic = html.escape(ev.sarcastic_comment or ev.description)
        critic_note = ""
        if ev.rebuttal:
            critic_note = (
                f'<div class="critic"><b>对抗核验：</b>{html.escape(ev.rebuttal)}</div>'
            )

        event_cards_html.append(
            f"""
            <div class="event-card">
              <div class="event-head">
                <span class="badge">{html.escape(ev.level)} · {html.escape(ev.sub_type)}</span>
                <span class="time">{ev.t_start:.2f}s – {ev.t_end:.2f}s</span>
                <span class="conf">置信度 {ev.confidence*100:.0f}%</span>
              </div>
              <div class="img-pair">
                <div class="img-box">
                  <img src="{full_uri}" alt="原帧"/>
                  <div class="red-box" style="{box_style}"></div>
                  <div class="img-cap">原帧定位 t={ev.keyframe_sec:.2f}s</div>
                </div>
                <div class="img-box">
                  <img src="{roi_uri}" alt="2x放大"/>
                  <div class="img-cap">2× 显微镜局部放大</div>
                </div>
              </div>
              <p class="desc mode-pro">{pro_desc}</p>
              <p class="desc mode-sarcastic" style="display:none;">“{sarcastic}”</p>
              {critic_note}
            </div>
            """
        )

    if not event_cards_html:
        event_cards_html.append(
            '<div class="clean-pass">✅ 经 SpotGoof-Agent 四阶核验，本视频未检出明显视觉或物理穿帮！</div>'
        )

    radar_svg = _render_radar_svg(report.dimension_scores)
    grade = (
        "S 级 · 完美过审"
        if report.overall_score_100 >= 90
        else ("A 级 · 轻微瑕疵" if report.overall_score_100 >= 78 else "B 级 · 明显穿帮")
    )
    lat = report.metrics.get("e2e_latency_sec", 0.0)
    cache_pct = report.metrics.get("cache_hit_rate", 0.0) * 100.0

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>SpotGoof-Agent AI 穿帮鉴定报告 · {html.escape(report.video_id)}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0b1120;
    color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 24px 12px;
  }}
  .toolbar {{
    width: 600px;
    display: flex;
    justify-content: space-between;
    margin-bottom: 12px;
  }}
  .btn {{
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px 14px;
    cursor: pointer;
    font-size: 13px;
  }}
  .btn.active {{ background: #e11d48; border-color: #fb7185; }}
  .card {{
    width: 600px;
    min-height: 800px;
    background: linear-gradient(160deg, #0f172a 0%, #171f36 55%, #1e1326 100%);
    border: 1px solid rgba(251,113,133,0.35);
    border-radius: 20px;
    padding: 24px;
    box-shadow: 0 24px 60px rgba(0,0,0,0.55);
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(148,163,184,0.2);
    padding-bottom: 14px;
    margin-bottom: 16px;
  }}
  .brand {{ font-size: 20px; font-weight: 800; letter-spacing: 0.4px; color: #fb7185; }}
  .sub {{ font-size: 12px; color: #94a3b8; margin-top: 3px; }}
  .score-box {{ text-align: right; }}
  .score-num {{ font-size: 32px; font-weight: 900; color: #fda4af; line-height: 1; }}
  .score-grade {{ font-size: 12px; color: #cbd5e1; margin-top: 4px; }}
  .summary-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(15,23,42,0.55);
    border-radius: 14px;
    padding: 10px 14px;
    margin-bottom: 16px;
  }}
  .meta-list {{ font-size: 12.5px; line-height: 1.9; color: #cbd5e1; }}
  .meta-list b {{ color: #f8fafc; }}
  .event-card {{
    background: rgba(30,41,59,0.55);
    border: 1px solid rgba(148,163,184,0.2);
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 12px;
  }}
  .event-head {{ display: flex; gap: 8px; align-items: center; margin-bottom: 10px; font-size: 12px; }}
  .badge {{ background: #be123c; color: #fff; padding: 2px 8px; border-radius: 999px; font-weight: 700; }}
  .time {{ color: #fde047; font-weight: 700; }}
  .conf {{ margin-left: auto; color: #94a3b8; }}
  .img-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 8px; }}
  .img-box {{ position: relative; border-radius: 10px; overflow: hidden; border: 1px solid #334155; background: #020617; }}
  .img-box img {{ width: 100%; height: 150px; object-fit: cover; display: block; }}
  .red-box {{ position: absolute; border: 2.5px solid #ef4444; box-shadow: 0 0 0 1px rgba(0,0,0,0.6); pointer-events: none; }}
  .img-cap {{ font-size: 11px; color: #cbd5e1; text-align: center; padding: 4px; background: rgba(2,6,23,0.8); }}
  .desc {{ font-size: 13.5px; line-height: 1.55; color: #f1f5f9; }}
  .critic {{ font-size: 11.5px; color: #93c5fd; margin-top: 6px; padding-top: 6px; border-top: 1px dashed rgba(148,163,184,0.25); }}
  .clean-pass {{ text-align: center; padding: 30px; font-size: 15px; color: #4ade80; background: rgba(20,83,45,0.25); border-radius: 14px; }}
  .footer {{
    margin-top: 14px;
    padding-top: 10px;
    border-top: 1px solid rgba(148,163,184,0.2);
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #94a3b8;
  }}
</style>
</head>
<body>
  <div class="toolbar">
    <div>
      <button id="btn-pro" class="btn active" onclick="setMode('pro')">专业质检模式</button>
      <button id="btn-sarc" class="btn" onclick="setMode('sarcastic')">毒舌吐槽模式</button>
    </div>
    <span style="font-size:12px;color:#94a3b8;align-self:center;">小红书 3:4 竖版鉴定卡（离线可截图）</span>
  </div>
  <div class="card">
    <div class="header">
      <div>
        <div class="brand">🔬 SpotGoof-Agent · AI 穿帮鉴定报告</div>
        <div class="sub">Datawhale × SGLang 黑客松 · 免微调多阶段视觉智能体</div>
      </div>
      <div class="score-box">
        <div class="score-num">{report.overall_score_100}</div>
        <div class="score-grade">{grade}</div>
      </div>
    </div>
    <div class="summary-row">
      <div class="meta-list">
        <div><b>检出视频：</b>{html.escape(report.video_id)}</div>
        <div><b>规格参数：</b>{report.width}×{report.height} · {report.fps:.1f}fps · {report.duration_sec:.2f}s</div>
        <div><b>运行模式：</b>{html.escape(report.exp_mode)}</div>
        <div><b>检出穿帮：</b>{len(report.goof_events)} 处</div>
        <div><b>端到端耗时：</b>{lat:.2f}s（Radix 命中 {cache_pct:.1f}%）</div>
      </div>
      <div>{radar_svg}</div>
    </div>
    {''.join(event_cards_html)}
    <div class="footer">
      <span>Powered by SGLang RadixAttention + XGrammar</span>
      <span>#AI显微镜抓穿帮 #AI短剧质检</span>
    </div>
  </div>
<script>
function setMode(m) {{
  document.querySelectorAll('.mode-pro').forEach(el => el.style.display = m === 'pro' ? 'block' : 'none');
  document.querySelectorAll('.mode-sarcastic').forEach(el => el.style.display = m === 'sarcastic' ? 'block' : 'none');
  document.getElementById('btn-pro').classList.toggle('active', m === 'pro');
  document.getElementById('btn-sarc').classList.toggle('active', m === 'sarcastic');
}}
</script>
</body>
</html>
"""
    out_p.write_text(html_doc, encoding="utf-8")
    return str(out_p)
