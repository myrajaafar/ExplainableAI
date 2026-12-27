#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fix the demo.ipynb results table: 6-column header needs 6-cell rows.

The rows packed all three probabilities into one cell, shifting
insertion/deletion under the Top-2/Top-3 headers. Rewrites the app cell
with one probability per column (same fix as demo/app.py).
"""
from pathlib import Path

import nbformat

NB = Path(__file__).resolve().parent / "demo.ipynb"

NEW_SOURCE = '''# 6) The app — run this, then open the public *.gradio.live link
import os, gradio as gr

def go(img):
    if img is None:
        return 'Upload a rice leaf image (or click an example).', []
    results = {n: analyze(img, b) for n, b in models.items()}
    lines = ['### Predictions and faithfulness (live)', '']
    lines.append('| Model | Top-1 | Top-2 | Top-3 | Insertion (higher = better) | Deletion (higher = better) |')
    lines.append('|---|---|---|---|---|---|')
    for name, r in results.items():
        t1, t2, t3 = (f'{c} {p:.1%}' for c, p in r['top3'])
        lines.append(f'| {name} | {t1} | {t2} | {t3} | {r["insertion"]:.3f} | {r["deletion"]:.3f} |')
    lines.append('')
    lines.append('*Higher = more faithful (deletion_auc = 1 - area under the deletion curve). '
                 'Same metric and code as the report; computed on this image right now.*')
    gallery = [(r['overlay'], f'{n} -> {r["pred"]}') for n, r in results.items()]
    return chr(10).join(lines), gallery

with gr.Blocks(title='Can we trust a heatmap? - BRIDGE-AI demo') as app:
    gr.Markdown('# Can we trust a heatmap?' + chr(10) +
                'Rice disease prediction + Grad-CAM++ faithfulness **live in your browser** '
                '- baseline vs no-dropout model')
    with gr.Row():
        inp = gr.Image(type='pil', label='Upload a rice leaf photo')
        with gr.Column():
            out_md = gr.Markdown()
            out_gal = gr.Gallery(label='Grad-CAM++ overlays (both models)', columns=2, height=320)
    btn = gr.Button('Analyze', variant='primary')
    ex = [p for p in EXAMPLES if os.path.exists(p)]
    if ex:
        gr.Examples(examples=ex, inputs=inp, label='Example test leaves')
    btn.click(go, inputs=inp, outputs=[out_md, out_gal])

app.launch(share=True)
'''

nb = nbformat.read(str(NB), as_version=4)
hits = 0
for cell in nb.cells:
    if cell.cell_type == "code" and "gr.Blocks" in cell.source:
        cell.source = NEW_SOURCE
        hits += 1
if hits != 1:
    raise SystemExit(f"expected exactly 1 app cell, found {hits}")
nbformat.validate(nb)
nbformat.write(nb, str(NB))
print("demo.ipynb app cell rewritten; nbformat valid")
