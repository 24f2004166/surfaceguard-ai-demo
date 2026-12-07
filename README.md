# SurfaceGuard AI — Gradio Demo

Interactive **Gradio** web application for **SurfaceGuard AI**, a multi-label semantic segmentation pipeline for four steel surface defect types (`defect_a`, `defect_b`, `defect_c`, and `defect_d`) on `128 × 800` inspection images.

- **Live Demo:** https://dheeps06-surfaceguard-ai.hf.space
- **Validation Score:** `0.73458`
- **Public Leaderboard Score:** `0.69718`

## Pipeline Overview
- **Backbones & Attention:** `effnet_b4_v2` (`timm-efficientnet-b4`) and `convnext_small` (`tu-convnext_small`) U-Net models with `scSE` decoder attention (`0.45 / 0.55` soft ensemble when both weights are present).
- **Inference & Post-Processing:** Resizes inputs to `128 × 800`, applies ImageNet normalization, runs optional 4-view Test-Time Augmentation (TTA), and applies per-class hysteresis thresholding (`T_low`, `T_high`, and connected-component `min_area`) to produce color-coded defect overlays and area/probability summaries.

## Repository Contents
- `app.py` — Gradio inference application and hysteresis post-processing.
- `requirements.txt` — Python dependencies for the Gradio app.
- `samples/` — Sample steel surface images for quick testing.

## Run Locally
```bash
pip install -r requirements.txt
# Place convnext_small.pth (and optionally effnet_b4_v2.pth) in the project root
python app.py