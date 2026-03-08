import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "av"], check=True)

# Force reload torchvision.io after installing av
import importlib
import torchvision.io.video as _v
importlib.reload(_v)

print("av installed successfully:", __import__("av").__version__)

"""
Video Frame Extractor — OpenCV + PyTorch
Downloads a video, extracts evenly-spaced frames as PyTorch tensors,
saves them as PNGs, and generates a self-contained HTML viewer.

Requirements:
    pip install torch torchvision opencv-python Pillow
"""

import urllib.request, os, base64
import cv2
import numpy as np
import torch
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
VIDEO_URL = "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerFun.mp4"
VIDEO_PATH  = "sample.mp4"
OUTPUT_DIR  = Path("extracted_frames")
NUM_FRAMES  = 12       # total evenly-spaced frames to extract
DISPLAY_N   = 5        # how many to show in the HTML viewer
OUTPUT_HTML = "frame_viewer.html"
# ─────────────────────────────────────────────────────────────────────────────


def download_video(url: str, dest: str) -> None:
    """Download with requests (handles redirects) + browser headers."""
    import requests
    MIN_SIZE = 100_000  # anything under 100 KB is likely an error page

    if os.path.exists(dest) and os.path.getsize(dest) > MIN_SIZE:
        print(f"Found existing file: {dest}  ({os.path.getsize(dest):,} bytes)")
        return

    print(f"Downloading → {dest}")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/124.0 Safari/537.36",
        "Referer": "https://file-examples.com/",
        "Accept": "*/*",
    }
    resp = requests.get(url, headers=headers, allow_redirects=True, timeout=30)
    resp.raise_for_status()

    content_type = resp.headers.get("Content-Type", "")
    if "video" not in content_type and "octet" not in content_type:
        print(f"  ⚠ Unexpected Content-Type: {content_type}")
        print(f"  First 200 bytes: {resp.content[:200]}")
        raise RuntimeError("Downloaded content doesn't look like a video file.")

    with open(dest, "wb") as f:
        f.write(resp.content)
    print(f"Download complete  ({os.path.getsize(dest):,} bytes)")


def extract_frames(video_path: str, num_frames: int) -> list:
    """
    Read video with OpenCV, convert each frame to a PyTorch tensor,
    pick num_frames evenly-spaced positions, save as PNG.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open: {video_path}")

    T   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"  Total frames : {T}")
    print(f"  Resolution   : {W}×{H} px")
    print(f"  FPS          : {fps:.2f}")

    # Evenly-spaced indices
    indices = torch.linspace(0, T - 1, steps=num_frames).long().tolist()
    print(f"\nExtracting {num_frames} frames at indices: {indices}")

    saved_paths = []
    for rank, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, bgr = cap.read()
        if not ret:
            print(f"  ⚠ Could not read frame {idx}, skipping")
            continue

        # OpenCV gives BGR → convert to RGB
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # ── PyTorch tensor: [H, W, C] uint8 → [C, H, W] float32 ──
        tensor = torch.from_numpy(rgb)              # [H, W, C]
        tensor = tensor.permute(2, 0, 1).float() / 255.0  # [C, H, W]

        # Save via PIL (no torchvision dependency)
        from PIL import Image
        pil_img = Image.fromarray((tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        path = OUTPUT_DIR / f"frame_{rank:02d}_idx{idx:05d}.png"
        pil_img.save(str(path))
        saved_paths.append(path)
        print(f"  Saved {path.name}  — tensor shape {tuple(tensor.shape)}")

    cap.release()
    return saved_paths


def frames_to_base64(paths: list) -> list:
    return [base64.b64encode(open(p, "rb").read()).decode() for p in paths]


def build_html_viewer(paths: list, display_n: int = 5) -> str:
    show  = paths[:display_n]
    imgs  = frames_to_base64(show)

    cards = ""
    for i, (p, b64) in enumerate(zip(show, imgs)):
        label = p.stem.replace("_", " ").title()
        cards += f"""
        <div class="card" style="animation-delay:{i*0.12}s">
          <div class="badge">Frame {i+1}</div>
          <img src="data:image/png;base64,{b64}" alt="{label}"/>
          <div class="caption">{label}</div>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Frame Extractor · PyTorch + OpenCV</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;500&display=swap');
  *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
  :root{{--bg:#0d0f14;--surface:#13161e;--border:#1f2535;--accent:#5b8dee;--accent2:#e05b8d;--text:#e4e8f2;--muted:#5a6380}}
  body{{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif;min-height:100vh;padding:3rem 2rem}}
  header{{max-width:900px;margin:0 auto 3rem;border-bottom:1px solid var(--border);padding-bottom:1.5rem;
    display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;flex-wrap:wrap}}
  .logo{{font-family:'Space Mono',monospace;font-size:1.6rem;font-weight:700;letter-spacing:-.02em}}
  .logo span{{color:var(--accent)}}.logo em{{color:var(--accent2);font-style:normal}}
  .meta{{font-family:'Space Mono',monospace;font-size:.72rem;color:var(--muted);line-height:1.7;text-align:right}}
  .grid{{max-width:900px;margin:0 auto;display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:1.4rem}}
  @keyframes rise{{from{{opacity:0;transform:translateY(22px)}}to{{opacity:1;transform:translateY(0)}}}}
  .card{{background:var(--surface);border:1px solid var(--border);border-radius:10px;overflow:hidden;
    position:relative;opacity:0;animation:rise .55s cubic-bezier(.22,.68,0,1.2) forwards;
    transition:transform .25s,box-shadow .25s,border-color .25s}}
  .card:hover{{transform:translateY(-5px) scale(1.015);box-shadow:0 16px 40px rgba(91,141,238,.2);border-color:var(--accent)}}
  .card img{{display:block;width:100%;aspect-ratio:16/9;object-fit:cover}}
  .badge{{position:absolute;top:.55rem;left:.55rem;background:rgba(91,141,238,.85);
    font-family:'Space Mono',monospace;font-size:.68rem;font-weight:700;color:#fff;
    padding:.2rem .55rem;border-radius:4px;backdrop-filter:blur(4px);letter-spacing:.05em}}
  .caption{{padding:.7rem 1rem;font-size:.78rem;color:var(--muted);font-family:'Space Mono',monospace;
    border-top:1px solid var(--border);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
  footer{{max-width:900px;margin:3rem auto 0;font-size:.72rem;color:var(--muted);
    font-family:'Space Mono',monospace;text-align:center;border-top:1px solid var(--border);padding-top:1.2rem}}
</style>
</head>
<body>
<header>
  <div class="logo">frame<span>.</span>extract<em>//</em></div>
  <div class="meta">OpenCV decode · PyTorch tensors<br>showing first {display_n} of {NUM_FRAMES} extracted frames</div>
</header>
<div class="grid">{cards}</div>
<footer>cv2.VideoCapture → torch.Tensor → PIL.save · evenly-spaced sampling</footer>
</body></html>"""


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    download_video(VIDEO_URL, VIDEO_PATH)
    saved = extract_frames(VIDEO_PATH, NUM_FRAMES)

    html = build_html_viewer(saved, DISPLAY_N)
    with open(OUTPUT_HTML, "w") as f:
        f.write(html)

    print(f"\n✓  Frames saved → {OUTPUT_DIR}/")
    print(f"✓  HTML viewer  → {OUTPUT_HTML}")
    print(f"   Open {OUTPUT_HTML} in your browser to view the first {DISPLAY_N} frames.")

"""
av installed successfully: 16.1.0
Downloading → sample.mp4
Download complete  (12,917,485 bytes)
  Total frames : 1440
  Resolution   : 1280×720 px
  FPS          : 23.98

Extracting 12 frames at indices: [0, 130, 261, 392, 523, 654, 784, 915, 1046, 1177, 1308, 1439]
  Saved frame_00_idx00000.png  — tensor shape (3, 720, 1280)
  Saved frame_01_idx00130.png  — tensor shape (3, 720, 1280)
  Saved frame_02_idx00261.png  — tensor shape (3, 720, 1280)
  Saved frame_03_idx00392.png  — tensor shape (3, 720, 1280)
  Saved frame_04_idx00523.png  — tensor shape (3, 720, 1280)
  Saved frame_05_idx00654.png  — tensor shape (3, 720, 1280)
  Saved frame_06_idx00784.png  — tensor shape (3, 720, 1280)
  Saved frame_07_idx00915.png  — tensor shape (3, 720, 1280)
  Saved frame_08_idx01046.png  — tensor shape (3, 720, 1280)
  Saved frame_09_idx01177.png  — tensor shape (3, 720, 1280)
  Saved frame_10_idx01308.png  — tensor shape (3, 720, 1280)
  Saved frame_11_idx01439.png  — tensor shape (3, 720, 1280)

✓  Frames saved → extracted_frames/
✓  HTML viewer  → frame_viewer.html
   Open frame_viewer.html in your browser to view the first 5 frames.

"""    