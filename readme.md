# Video Frame Extractor

Extract evenly-spaced frames from an MP4 video using **OpenCV + PyTorch**. Two versions available.

## Requirements

```bash
pip install torch opencv-python requests Pillow
```

---

## Version 1 — HTML Viewer

Extracts frames and displays the first 5 in a self-contained HTML page.

**Run:**
```bash
python extract_frames_html.py
```

**Output:**
- `extracted_frames/` — 12 PNG files
- `frame_viewer.html` — open in any browser to view the first 5 frames

---

## Version 2 — PNG Folder

Extracts frames and saves them directly as PNGs. No frills.

**Run:**
```bash
python extract_frames.py
```

**Output:**
- `extracted_frames/frame_00_idx00000.png` ... `frame_11_idx#####.png`

---

## Config (top of either script)

| Variable | Default | Description |
|---|---|---|
| `VIDEO_URL` | Google GTV sample | URL to download MP4 from |
| `VIDEO_PATH` | `sample.mp4` | Local filename to save video |
| `OUTPUT_DIR` | `extracted_frames/` | Folder for PNG output |
| `NUM_FRAMES` | `12` | Total frames to extract (evenly spaced) |
| `DISPLAY_N` | `5` | *(HTML version only)* frames shown in viewer |

---

## How it works

1. Downloads the video with a browser `User-Agent` via `requests`
2. Opens it with `cv2.VideoCapture`
3. Uses `torch.linspace` to pick evenly-spaced frame indices
4. Converts each frame `BGR → RGB → PyTorch tensor [C, H, W]`
5. Saves as PNG