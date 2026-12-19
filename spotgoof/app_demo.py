"""Zero-external-CDN Offline Web QC Console for SpotGoof-Agent (1.16/1.17 Hackathon Demo).

Launch:
  python3 -m spotgoof.app_demo --config configs/model_sglang_w7900d.yaml --port 7860
Dry-run (no GPU needed):
  python3 -m spotgoof.app_demo --config configs/model_local_dev.yaml --port 7860 --mock
"""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from spotgoof.config import load_config
from spotgoof.pipeline import SpotGoofPipeline
from spotgoof.visualizer import render_annotated_video, render_report_card_html

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_OUT_ROOT = REPO_ROOT / "outputs" / "demo_runs"


def discover_local_videos() -> List[str]:
    vids: List[str] = []
    for folder in (REPO_ROOT / "图片和附件", REPO_ROOT / "datasets"):
        if folder.exists():
            for p in sorted(folder.rglob("*.mp4")):
                vids.append(str(p.relative_to(REPO_ROOT)))
    return vids


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>SpotGoof-Agent 离线视频穿帮质检台</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background: #0b1120; color: #f8fafc; }
  header { padding: 18px 28px; background: #0f172a; border-bottom: 1px solid #1e293b; display: flex; justify-content: space-between; align-items: center; }
  h1 { margin: 0; font-size: 20px; color: #fb7185; }
  .pill { background: #1e293b; color: #93c5fd; padding: 4px 10px; border-radius: 999px; font-size: 12px; }
  main { max-width: 1180px; margin: 24px auto; padding: 0 20px; }
  .panel { background: #111827; border: 1px solid #1f2937; border-radius: 14px; padding: 18px; margin-bottom: 18px; }
  .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
  select, button { background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 9px 14px; font-size: 14px; }
  button.primary { background: #e11d48; border-color: #fb7185; font-weight: 700; cursor: pointer; }
  button.primary:disabled { opacity: 0.5; cursor: wait; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  video { width: 100%; border-radius: 10px; background: #000; max-height: 360px; }
  .metric-row { display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0; }
  .metric { background: #1e293b; padding: 10px 14px; border-radius: 10px; min-width: 140px; }
  .metric .k { font-size: 11px; color: #94a3b8; }
  .metric .v { font-size: 18px; font-weight: 800; color: #fde047; margin-top: 2px; }
  pre { background: #020617; border: 1px solid #1e293b; padding: 12px; border-radius: 10px; overflow-x: auto; font-size: 12px; max-height: 340px; }
  a.link-btn { display: inline-block; margin-top: 8px; color: #fda4af; text-decoration: none; font-weight: 700; }
  #status { font-size: 13px; color: #93c5fd; margin-top: 10px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>🔬 SpotGoof-Agent · 离线视频穿帮质检台</h1>
    <div style="font-size:12px;color:#94a3b8;margin-top:4px;">Datawhale × SGLang 黑客松 · 单卡 AMD W7900D 离线可运行版</div>
  </div>
  <span class="pill" id="mode-pill">Loading...</span>
</header>
<main>
  <div class="panel">
    <div class="controls">
      <label>选择离线视频：
        <select id="video-select"></select>
      </label>
      <label>运行策略：
        <select id="exp-select">
          <option value="compare">对比模式：Exp-0 单模型 vs Exp-4 SpotGoof-Agent</option>
          <option value="exp4_sglang_opt">Exp-4：SpotGoof-Agent（SGLang 加速全功能）</option>
          <option value="exp0_baseline">Exp-0：单模型 Direct VLM Baseline</option>
        </select>
      </label>
      <button class="primary" id="run-btn" onclick="runInspect()">开始穿帮质检</button>
    </div>
    <div id="status">就绪：请选择视频并点击“开始穿帮质检”。</div>
  </div>
  <div id="result-area" style="display:none;">
    <div class="panel">
      <h3 style="margin-top:0;">核心指标对比</h3>
      <div class="metric-row" id="metrics"></div>
      <div id="card-links"></div>
    </div>
    <div class="grid2">
      <div class="panel">
        <h3 style="margin-top:0;">追踪红框 + 2× 放大镜合成视频</h3>
        <video id="out-video" controls></video>
      </div>
      <div class="panel">
        <h3 style="margin-top:0;">结构化穿帮证据报告 (XGrammar JSON)</h3>
        <pre id="out-json"></pre>
      </div>
    </div>
  </div>
</main>
<script>
async function init() {
  const res = await fetch('/api/info');
  const data = await res.json();
  document.getElementById('mode-pill').textContent = data.mock ? 'Mock 离线联调模式' : ('SGLang 实机模式 · ' + data.model_name);
  const sel = document.getElementById('video-select');
  data.videos.forEach(v => {
    const opt = document.createElement('option');
    opt.value = v;
    opt.textContent = v;
    sel.appendChild(opt);
  });
}
async function runInspect() {
  const btn = document.getElementById('run-btn');
  const status = document.getElementById('status');
  btn.disabled = true;
  status.textContent = '正在执行 Stage 0 预处理与 SGLang 多阶段并发质检，请稍候...';
  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        video: document.getElementById('video-select').value,
        mode: document.getElementById('exp-select').value
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || '请求失败');
    document.getElementById('result-area').style.display = 'block';
    const primary = data.agent_report || data.baseline_report;
    const m = primary.metrics || {};
    let mHtml = `
      <div class="metric"><div class="k">综合健康分</div><div class="v">${primary.overall_score_100} / 100</div></div>
      <div class="metric"><div class="k">检出穿帮数</div><div class="v">${primary.goof_events.length} 处</div></div>
      <div class="metric"><div class="k">端到端耗时</div><div class="v">${(m.e2e_latency_sec||0).toFixed(2)}s</div></div>
      <div class="metric"><div class="k">Radix 缓存命中</div><div class="v">${((m.cache_hit_rate||0)*100).toFixed(1)}%</div></div>
    `;
    if (data.baseline_report && data.agent_report) {
      mHtml += `
        <div class="metric"><div class="k">单模型检出数</div><div class="v">${data.baseline_report.goof_events.length} 处</div></div>
        <div class="metric"><div class="k">单模型耗时</div><div class="v">${(data.baseline_report.metrics.e2e_latency_sec||0).toFixed(2)}s</div></div>
      `;
    }
    document.getElementById('metrics').innerHTML = mHtml;
    document.getElementById('card-links').innerHTML = data.card_url
      ? `<a class="link-btn" href="${data.card_url}" target="_blank">📄 打开小红书 3:4 竖版《AI 穿帮鉴定报告卡》↗</a>`
      : '';
    if (data.video_url) {
      const v = document.getElementById('out-video');
      v.src = data.video_url + '?t=' + Date.now();
      v.load();
    }
    document.getElementById('out-json').textContent = JSON.stringify(data, null, 2);
    status.textContent = '质检完成！';
  } catch (e) {
    status.textContent = '执行出错：' + e.message;
  } finally {
    btn.disabled = false;
  }
}
init();
</script>
</body>
</html>
"""


def make_handler(config_path: str, mock: bool):
    base_cfg = load_config(config_path)

    class DemoHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/info":
                self._send_json(
                    200,
                    {
                        "mock": mock,
                        "model_name": base_cfg.backend.model_name,
                        "videos": discover_local_videos(),
                    },
                )
                return

            if parsed.path.startswith("/files/"):
                rel = urllib.parse.unquote(parsed.path[len("/files/") :])
                target = (DEMO_OUT_ROOT / rel).resolve()
                if not str(target).startswith(str(DEMO_OUT_ROOT.resolve())) or not target.exists():
                    self.send_error(404)
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/analyze":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                video_rel = req.get("video", "")
                mode = req.get("mode", "exp4_sglang_opt")
                video_path = (REPO_ROOT / video_rel).resolve()
                if not str(video_path).startswith(str(REPO_ROOT.resolve())) or not video_path.exists():
                    self._send_json(400, {"error": f"Invalid video path: {video_rel}"})
                    return

                DEMO_OUT_ROOT.mkdir(parents=True, exist_ok=True)
                result: Dict[str, Any] = {}

                if mode in ("compare", "exp0_baseline"):
                    cfg0 = load_config(config_path, exp_preset="exp0_baseline")
                    rep0 = asyncio.run(
                        SpotGoofPipeline(cfg0, exp_mode="exp0_baseline", mock=mock).analyze_video(video_path)
                    )
                    result["baseline_report"] = rep0.to_dict()

                primary_rep = None
                if mode in ("compare", "exp4_sglang_opt"):
                    cfg4 = load_config(config_path, exp_preset="exp4_sglang_opt")
                    rep4 = asyncio.run(
                        SpotGoofPipeline(cfg4, exp_mode="exp4_sglang_opt", mock=mock).analyze_video(video_path)
                    )
                    result["agent_report"] = rep4.to_dict()
                    primary_rep = rep4
                else:
                    cfg0 = load_config(config_path, exp_preset="exp0_baseline")
                    primary_rep = asyncio.run(
                        SpotGoofPipeline(cfg0, exp_mode="exp0_baseline", mock=mock).analyze_video(video_path)
                    )

                vis_dir = DEMO_OUT_ROOT / primary_rep.video_id
                vis_dir.mkdir(parents=True, exist_ok=True)
                mp4_out = render_annotated_video(primary_rep, vis_dir / "annotated.mp4")
                card_out = render_report_card_html(primary_rep, vis_dir / "xhs_card.html")

                result["video_url"] = "/files/" + urllib.parse.quote(
                    str(Path(mp4_out).relative_to(DEMO_OUT_ROOT))
                )
                result["card_url"] = "/files/" + urllib.parse.quote(
                    str(Path(card_out).relative_to(DEMO_OUT_ROOT))
                )
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return DemoHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="SpotGoof-Agent Offline Web QC Console.")
    parser.add_argument("--config", default="configs/model_local_dev.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.config, args.mock))
    print(f"[SpotGoof] Offline Web QC Console running at http://{args.host}:{args.port} (mock={args.mock})")
    server.serve_forever()


if __name__ == "__main__":
    main()
