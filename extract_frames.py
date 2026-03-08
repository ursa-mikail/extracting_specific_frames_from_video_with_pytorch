"""
Video Frame Extractor — OpenCV + PyTorch
Extracts evenly-spaced frames from a video and saves them as PNGs.

Requirements:
    pip install torch opencv-python requests
"""

import os, requests, cv2, torch, numpy as np
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
VIDEO_URL  = "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerFun.mp4"
VIDEO_PATH = "sample.mp4"
OUTPUT_DIR = Path("extracted_frames")
NUM_FRAMES = 12
# ─────────────────────────────────────────────────────────────────────────────


def download_video(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 100_000:
        print(f"Using cached: {dest}  ({os.path.getsize(dest):,} bytes)")
        return
    print(f"Downloading → {dest}")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        f.write(resp.content)
    print(f"Done  ({os.path.getsize(dest):,} bytes)")


def extract_frames(video_path, num_frames):
    OUTPUT_DIR.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open: {video_path}")

    T   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Frames: {T}  |  {W}×{H}  |  {fps:.1f} fps")

    indices = torch.linspace(0, T - 1, steps=num_frames).long().tolist()
    print(f"Extracting at indices: {indices}\n")

    for rank, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, bgr = cap.read()
        if not ret:
            print(f"  ⚠ Skipped frame {idx}")
            continue
        rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        path = OUTPUT_DIR / f"frame_{rank:02d}_idx{idx:05d}.png"
        cv2.imwrite(str(path), bgr)   # cv2 writes BGR natively
        print(f"  Saved {path.name}")

    cap.release()
    print(f"\n✓ All frames saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    download_video(VIDEO_URL, VIDEO_PATH)
    extract_frames(VIDEO_PATH, NUM_FRAMES)

"""
Using cached: sample.mp4  (12,917,485 bytes)
Frames: 1440  |  1280×720  |  24.0 fps
Extracting at indices: [0, 130, 261, 392, 523, 654, 784, 915, 1046, 1177, 1308, 1439]

  Saved frame_00_idx00000.png
  Saved frame_01_idx00130.png
  Saved frame_02_idx00261.png
  Saved frame_03_idx00392.png
  Saved frame_04_idx00523.png
  Saved frame_05_idx00654.png
  Saved frame_06_idx00784.png
  Saved frame_07_idx00915.png
  Saved frame_08_idx01046.png
  Saved frame_09_idx01177.png
  Saved frame_10_idx01308.png
  Saved frame_11_idx01439.png

✓ All frames saved to: extracted_frames/

"""    