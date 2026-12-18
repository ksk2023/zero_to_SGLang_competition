import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

VIDEOS_BASE_URL = "https://ai-generated-videos-icl.s3.us-east-1.amazonaws.com/"
ANNOTATIONS_URL = "https://geneva-annotations.s3.us-east-1.amazonaws.com/AnnotatedVideos.json"

OUTPUT_DIR = Path("geneva_videos")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0"})


def load_annotations():
    r = session.get(ANNOTATIONS_URL, timeout=60)
    r.raise_for_status()
    return r.json()


def expected_size(url, retries=3):
    """HEAD 拿真实大小，用于完成判定"""
    for i in range(retries):
        try:
            h = session.head(url, timeout=30)
            if h.status_code == 200:
                return int(h.headers.get("Content-Length", 0))
            return 0
        except Exception:
            if i == retries - 1:
                return 0
            time.sleep(1)
    return 0


def download_one(video_id, head_size):
    dest = OUTPUT_DIR / video_id
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = VIDEOS_BASE_URL + video_id  # 不要加斜杠，前缀已带 /

    if dest.exists():
        if head_size and dest.stat().st_size == head_size:
            return video_id, "skip"
        if not head_size and dest.stat().st_size > 1024:
            return video_id, "skip"

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            headers = {}
            mode = "wb"
            start = 0
            if tmp.exists():
                start = tmp.stat().st_size
                headers["Range"] = f"bytes={start}-"
                mode = "ab"
            with session.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code == 404:
                    return video_id, "404"
                r.raise_for_status()
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(256 * 1024):
                        if chunk:
                            f.write(chunk)
            if head_size and tmp.stat().st_size != head_size:
                # 大小不对，删掉重下
                tmp.unlink()
                continue
            tmp.rename(dest)
            return video_id, "ok"
        except Exception:
            time.sleep(min(2 ** attempt, 8))
    return video_id, "fail"


annos = load_annotations()
print(f"标注条数: {len(annos)}")

# 关键：按 videoID 去重，避免重复下载
video_ids = sorted({e["videoID"] for e in annos if e.get("videoID")})
print(f"去重后视频数: {len(video_ids)}")

# 可选：先估算总体积
total_bytes = sum(expected_size(VIDEOS_BASE_URL + v) for v in video_ids[:50])
est_gb = total_bytes / 50 * len(video_ids) / (1024 ** 3)
print(f"按前 50 个平均估算总大小: 约 {est_gb:.1f} GB")

ok = skip = fail = 0
failed_list = []
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(download_one, v, None): v for v in video_ids}
    for i, fut in enumerate(as_completed(futs), 1):
        vid, status = fut.result()
        if status == "ok":
            ok += 1
        elif status == "skip":
            skip += 1
        else:
            fail += 1
            failed_list.append(vid)
        if i % 200 == 0 or i == len(video_ids):
            print(f"[{i}/{len(video_ids)}] ok={ok} skip={skip} fail={fail}")

print(f"完成: ok={ok} skip={skip} fail={fail}")
if failed_list:
    Path("failed_videos.txt").write_text("\n".join(failed_list), encoding="utf-8")
    print(f"失败列表已写入 failed_videos.txt（共 {len(failed_list)} 个），重跑脚本会自动续传")