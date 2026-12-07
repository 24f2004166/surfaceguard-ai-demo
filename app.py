import os
import cv2
import numpy as np
import torch
import gradio as gr
import segmentation_models_pytorch as smp

IMG_H, IMG_W = 128, 800
DEFECT_TYPES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS_RGB = [
    (255, 60, 60),    # defect_a: Red
    (60, 220, 60),    # defect_b: Green
    (60, 140, 255),   # defect_c: Blue
    (255, 220, 40),   # defect_d: Yellow
]
DEFAULT_PARAMS = {
    "defect_a": (0.30, 0.45, 50),
    "defect_b": (0.25, 0.45, 100),
    "defect_c": (0.25, 0.45, 100),
    "defect_d": (0.35, 0.45, 300),
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(name: str):
    if name == "convnext_small":
        encoder = "tu-convnext_small"
    elif name == "effnet_b4_v2":
        encoder = "timm-efficientnet-b4"
    else:
        raise ValueError(f"Unknown model: {name}")

    return smp.Unet(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        classes=4,
        decoder_attention_type="scse",
    )


def load_models():
    candidates = [
        ("convnext_small", "convnext_small.pth", 0.55),
        ("effnet_b4_v2",   "effnet_b4_v2.pth",   0.45),
    ]
    loaded = []
    for name, path, weight in candidates:
        if os.path.exists(path):
            m = build_model(name).to(DEVICE)
            state = torch.load(path, map_location=DEVICE)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            m.load_state_dict(state, strict=True)
            m.eval()
            loaded.append((name, m, weight))
    if not loaded:
        raise FileNotFoundError("Upload convnext_small.pth (and optionally effnet_b4_v2.pth) to the Space root.")
    total_w = sum(w for _, _, w in loaded)
    return [(name, m, w / total_w) for name, m, w in loaded]


MODELS = load_models()
ACTIVE_MODEL_DESC = " + ".join(f"{n} ({w:.2f})" for n, _, w in MODELS)


def hysteresis_mask(prob_map: np.ndarray, t_low: float, t_high: float, min_area: int) -> np.ndarray:
    low_bin = (prob_map > t_low).astype(np.uint8)
    if low_bin.sum() == 0:
        return low_bin
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(low_bin, connectivity=8)
    out = np.zeros_like(low_bin, dtype=np.uint8)
    for lbl in range(1, n_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            comp = (labels == lbl)
            if prob_map[comp].max() >= t_high:
                out[comp] = 1
    return out


@torch.no_grad()
def predict_defects(image: np.ndarray, use_tta: bool, conf_scale: float):
    if image is None:
        return None, "Please upload a steel surface image."

    orig_h, orig_w = image.shape[:2]
    resized = cv2.resize(image, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    prob = torch.zeros((1, 4, IMG_H, IMG_W), device=DEVICE, dtype=torch.float32)
    for _, m, w in MODELS:
        p0 = torch.sigmoid(m(tensor))
        if use_tta:
            ph  = torch.flip(torch.sigmoid(m(torch.flip(tensor, dims=[3]))), dims=[3])
            pv  = torch.flip(torch.sigmoid(m(torch.flip(tensor, dims=[2]))), dims=[2])
            phv = torch.flip(torch.sigmoid(m(torch.flip(tensor, dims=[2, 3]))), dims=[2, 3])
            p = (p0 + ph + pv + phv) / 4.0
        else:
            p = p0
        prob += w * p

    probs_np = prob.squeeze(0).cpu().numpy()
    overlay = resized.astype(np.float32).copy()
    report_lines = [f"**Active Pipeline:** `{ACTIVE_MODEL_DESC}` | **TTA:** `{'4x' if use_tta else '1x'}`\n"]

    detected_any = False
    for c, dt in enumerate(DEFECT_TYPES):
        tl, th, min_area = DEFAULT_PARAMS[dt]
        tl = float(np.clip(tl * conf_scale, 0.05, 0.90))
        th = float(np.clip(th * conf_scale, tl, 0.95))
        mask = hysteresis_mask(probs_np[c], tl, th, min_area)
        area = int(mask.sum())
        max_p = float(probs_np[c].max())

        if area > 0:
            detected_any = True
            color = np.array(COLORS_RGB[c], dtype=np.float32)
            overlay[mask > 0] = overlay[mask > 0] * 0.45 + color * 0.55
            report_lines.append(f"- **{dt}**: DETECTED | Area = `{area}` px | Peak prob = `{max_p:.3f}`")
        else:
            report_lines.append(f"- **{dt}**: Clean (Peak prob = `{max_p:.3f}`)")

    if not detected_any:
        report_lines.append("\n**Result:** Clean steel surface (no defects above hysteresis threshold).")

    overlay_out = cv2.resize(overlay.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return overlay_out, "\n".join(report_lines)


sample_paths = [
    os.path.join("samples", f)
    for f in sorted(os.listdir("samples"))
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
] if os.path.isdir("samples") else []

demo = gr.Interface(
    fn=predict_defects,
    inputs=[
        gr.Image(type="numpy", label="Steel Surface Image (128 × 800)"),
        gr.Checkbox(value=True, label="Enable 4x Test-Time Augmentation (TTA)"),
        gr.Slider(0.7, 1.3, value=1.0, step=0.05, label="Hysteresis Threshold Multiplier"),
    ],
    outputs=[
        gr.Image(type="numpy", label="Predicted Defect Overlay (Red=a, Green=b, Blue=c, Yellow=d)"),
        gr.Markdown(label="Defect Localization Summary"),
    ],
    title="SurfaceGuard AI — Industrial Steel Defect Segmentation",
    description="Multi-label U-Net segmentation with scSE attention and per-class Hysteresis Thresholding.",
    examples=[[p, True, 1.0] for p in sample_paths] if sample_paths else None,
)

if __name__ == "__main__":
    demo.launch()