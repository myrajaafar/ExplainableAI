#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
demo — "Can we trust a heatmap?"

Upload a rice leaf image (or pick an example) and see, live:

  1. top-3 disease predictions of our two trained models
  2. Grad-CAM++ heatmap + overlay from BOTH models side by side
     (baseline dropout=0.3  vs  no-dropout ablation 0.0)
  3. insertion / deletion faithfulness scores for THIS image,
     computed with the exact metric from the report

Modes
-----
  python demo/app.py render    # headless: fallback screenshots -> demo/screenshots/
  python demo/app.py serve     # Gradio UI on http://127.0.0.1:7860

The same code runs in Colab via demo.ipynb (checkpoints loaded from Google Drive).

Requires: the reference repo cloned at ../ExplainableCropAI (fixed commit,
see README) and the two trained checkpoints in demo/checkpoints/.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # iot/ repository root
REPO = ROOT / "ExplainableCropAI"                      # reference implementation
DATA = ROOT / "data" / "paddy-disease-classification"  # dataset root
sys.path.insert(0, str(REPO))

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments._common import (  # noqa: E402
    PADDY_DISEASE_CLASSES, build_model, load_checkpoint)
from src.data_loader import get_transforms  # noqa: E402


def _stub_if_native_blocked():
    """Windows Smart App Control can block sklearn/nltk native DLLs.

    The faithfulness metric (insertion/deletion) never calls either package —
    they are only imported at module top-level. On machines where the real
    import fails, install no-op stubs so the metric still runs. In Colab the
    real packages import normally and this is a no-op.
    """
    import types
    try:
        import sklearn.metrics  # noqa: F401
    except Exception:
        sk = types.ModuleType("sklearn")
        skm = types.ModuleType("sklearn.metrics")
        for fn in ("precision_score", "recall_score", "f1_score"):
            setattr(skm, fn, lambda *a, **k: 0.0)
        sk.metrics = skm
        sys.modules.setdefault("sklearn", sk)
        sys.modules.setdefault("sklearn.metrics", skm)
        print("[demo] sklearn DLL blocked by Windows App Control -> stubbed "
              "(not used by faithfulness)")
    try:
        import nltk  # noqa: F401
    except Exception:
        nltk_m = types.ModuleType("nltk")
        translate = types.ModuleType("nltk.translate")
        bleu = types.ModuleType("nltk.translate.bleu_score")
        tokenize = types.ModuleType("nltk.tokenize")
        bleu.sentence_bleu = lambda *a, **k: 0.0
        tokenize.word_tokenize = lambda text: text.split()
        translate.bleu_score = bleu
        nltk_m.translate = translate
        nltk_m.tokenize = tokenize
        sys.modules.setdefault("nltk", nltk_m)
        sys.modules.setdefault("nltk.translate", translate)
        sys.modules.setdefault("nltk.translate.bleu_score", bleu)
        sys.modules.setdefault("nltk.tokenize", tokenize)
        print("[demo] nltk DLL blocked by Windows App Control -> stubbed "
              "(not used by faithfulness)")


_stub_if_native_blocked()

from src.evaluation.explanation_metrics import VisualExplanationEvaluator  # noqa: E402
from src.explainers.gradcam_plus import GradCAMPlusPlus  # noqa: E402

INPUT_SIZE = 224
BACKBONE = "convnextv2_tiny"

# The two arms of our single experiment (only the dropout rate differs).
CKPTS = {
    "Baseline (dropout 0.3)": (ROOT / "demo" / "checkpoints" /
                               "drop0.3_baseline_convnextv2_tiny.pth", 0.3),
    "No-dropout (0.0)": (ROOT / "demo" / "checkpoints" /
                         "drop0.0_baseline_convnextv2_tiny.pth", 0.0),
}

# One held-out test image per disease (from experiments/outputs/splits.csv).
EXAMPLES = [
    "train_images/blast/100012.jpg",
    "train_images/brown_spot/100022.jpg",
    "train_images/downy_mildew/100019.jpg",
    "train_images/normal/100018.jpg",
    "train_images/hispa/100003.jpg",
]

_CACHE = {"models": None, "tfm": None}


def load_models():
    """Build both models once and load their trained weights (CPU)."""
    if _CACHE["models"] is not None:
        return _CACHE["models"]
    _CACHE["tfm"] = get_transforms("test", INPUT_SIZE)
    models = {}
    for name, (path, drop) in CKPTS.items():
        if not Path(path).exists():
            print(f"[demo] checkpoint missing, skipping {name}: {path}")
            continue
        m = build_model(BACKBONE, 10, drop_rate=drop, pretrained=False)
        m = load_checkpoint(m, str(path), torch.device("cpu"))
        m.eval()
        models[name] = {"model": m,
                        "evaluator": VisualExplanationEvaluator(model=m)}
        print(f"[demo] loaded {name} <- {Path(path).name}")
    _CACHE["models"] = models
    return models


def analyze(img, bundle):
    """Predict + Grad-CAM++ + insertion/deletion for one image, one model."""
    x = _CACHE["tfm"](img.convert("RGB")).unsqueeze(0)
    model, ev = bundle["model"], bundle["evaluator"]

    with torch.no_grad():
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        probs = torch.softmax(logits, 1)[0]
    top3 = [(PADDY_DISEASE_CLASSES[i], float(probs[i]))
            for i in probs.argsort(descending=True)[:3]]

    g = GradCAMPlusPlus(model).generate(x, None)
    cam = cv2.resize(np.asarray(g["cam"], dtype=np.float32),
                     (INPUT_SIZE, INPUT_SIZE))
    t0 = time.time()
    f = ev.evaluate_faithfulness(x, cam, class_idx=int(g["class_idx"]))
    dt = time.time() - t0

    return {
        "pred": PADDY_DISEASE_CLASSES[int(g["class_idx"])],
        "top3": top3,
        "overlay": Image.fromarray(np.asarray(g["overlay"], dtype=np.uint8)),
        "original": Image.fromarray(np.asarray(g["original_img"],
                                               dtype=np.uint8)),
        "insertion": float(f["insertion_auc"]),
        "deletion": float(f["deletion_auc"]),
        "faith_time_s": dt,
    }


def example_path(rel):
    return DATA / rel


# ----------------------------------------------------------------- render ----
def render():
    """Headless run over the 5 example images -> fallback screenshots."""
    out_dir = ROOT / "demo" / "screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = load_models()
    rows = []
    for rel in EXAMPLES:
        img = Image.open(example_path(rel)).convert("RGB")
        results = {n: analyze(img, b) for n, b in models.items()}

        n = len(results) + 1
        fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6))
        axes[0].imshow(img)
        axes[0].set_title("Input leaf", fontsize=11)
        axes[0].axis("off")
        for ax, (name, r) in zip(axes[1:], results.items()):
            ax.imshow(r["overlay"])
            ax.set_title(f"{name}\n→ {r['pred']}  "
                         f"(ins {r['insertion']:.3f}, del {r['deletion']:.3f})",
                         fontsize=10)
            ax.axis("off")
            rows.append({"image": Path(rel).name, "model": name,
                         "prediction": r["pred"],
                         "insertion_auc": round(r["insertion"], 3),
                         "deletion_auc": round(r["deletion"], 3)})
        cls = rel.split("/")[1]
        fig.suptitle(f"Grad-CAM++ demo — {cls}", fontsize=13, y=1.0)
        fig.tight_layout()
        out = out_dir / f"{Path(rel).stem}_{cls}.png"
        fig.savefig(out, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"[demo] wrote {out}")

    scores = pd.DataFrame(rows)
    scores.to_csv(out_dir / "scores.csv", index=False)
    print(scores.to_string(index=False))
    print(f"[demo] screenshots in {out_dir}")


# ----------------------------------------------------------------- serve ----
def serve():
    """Gradio UI: upload -> predictions + heatmaps + faithfulness."""
    import gradio as gr

    models = load_models()

    def go(img):
        if img is None:
            return "Upload a rice leaf image (or click an example).", []
        results = {n: analyze(img, b) for n, b in models.items()}
        lines = ["### Predictions and faithfulness (live)", ""]
        lines.append("| Model | Top-1 | Top-2 | Top-3 | Insertion ↑ | Deletion ↑ |")
        lines.append("|---|---|---|---|---|---|")
        for name, r in results.items():
            t1, t2, t3 = (f"{c} {p:.1%}" for c, p in r["top3"])
            lines.append(f"| {name} | {t1} | {t2} | {t3} | "
                         f"{r['insertion']:.3f} | {r['deletion']:.3f} |")
        lines.append("")
        lines.append("*Higher = more faithful (`deletion_auc = 1 − area`). "
                     "Same metric and code as the report; scores are "
                     "computed on this image right now.*")
        gallery = [(r["overlay"], f"{n} → {r['pred']}")
                   for n, r in results.items()]
        return "\n".join(lines), gallery

    with gr.Blocks(title="Can we trust a heatmap? — BRIDGE-AI demo") as demo:
        gr.Markdown("# Can we trust a heatmap?\n"
                    "Rice disease prediction + Grad-CAM++ faithfulness "
                    "**live in your browser** — baseline vs no-dropout model")
        with gr.Row():
            inp = gr.Image(type="pil", label="Upload a rice leaf photo")
            with gr.Column():
                out_md = gr.Markdown()
                out_gal = gr.Gallery(label="Grad-CAM++ overlays (both models)",
                                     columns=2, height=320)
        btn = gr.Button("Analyze", variant="primary")
        gr.Examples(examples=[str(example_path(r)) for r in EXAMPLES],
                    inputs=inp, label="Example test leaves")
        btn.click(go, inputs=inp, outputs=[out_md, out_gal])

    demo.launch()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if mode == "render":
        render()
    else:
        serve()
