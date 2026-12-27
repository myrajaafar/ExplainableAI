# DEMO.md — how to run the live demo

**Project:** *Can we trust a heatmap? Auditing the explanations of ExplainableCropAI*
**What the demo shows:** upload a rice leaf → top-3 prediction + Grad-CAM++ heatmap from
**both** trained models (baseline dropout 0.3 vs no-dropout 0.0) + **live insertion/deletion
faithfulness scores** computed with the exact metric from the report.

> This `demo/` folder is intentionally **not** in the GitHub repo (repo stays at 40 files).
> Upload `demo.ipynb` to Google Drive and run it in Colab.

---

## 0. Files

| File | What it is |
|---|---|
| `demo/demo.ipynb` | **The demo** — run in Colab, produces a public `*.gradio.live` link |
| `demo/app.py` | Same logic as a local script (`render` = screenshots, `serve` = UI) |
| `demo/screenshots/` | Pre-generated fallback PNGs + `scores.csv` (made by `app.py render`) |
| `demo/checkpoints/` | Our two trained models (extracted from `runs_backup.zip`, 106 MB each) |

---

## 1. Before the presentation (once)

1. **Google Drive** must contain:
   - `MyDrive/bridge_ai/runs_backup/drop0.3/baseline_convnextv2_tiny.pth`
   - `MyDrive/bridge_ai/runs_backup/drop0.0/baseline_convnextv2_tiny.pth`
   - `MyDrive/bridge_ai/paddy-disease-classification.zip` (only for the 5 example leaves)
   - If a `.pth` is missing, the notebook automatically falls back to the paper's
     released checkpoint — the demo still works, just say "released checkpoint" instead.
2. **Upload `demo.ipynb`** to Drive → double-click → *Open with Colab*.
3. **Do one full dress rehearsal**: Runtime → *Change runtime type* → **T4 GPU** →
   Run all. First run takes ~3 min (clone + pip install); later runs are faster.
4. Confirm the `https://xxxx.gradio.live` link opens on **your phone** too.

## 2. Day-of checklist (10 min before your slot)

1. Colab: Runtime → *Restart runtime* (clean state), then **Run all**.
2. Keep the tab in the foreground — free-tier Colab disconnects idle sessions.
3. Copy the share link; open it once to verify.
4. Have `demo/screenshots/` open in another window as the fallback.

## 3. Run-of-show (~4 min inside the 15-min oral)

| Time | Action | Say |
|---|---|---|
| 0:00 | Show the GitHub repo (README → logs → results) | "Every number comes from a committed logged run." |
| 0:45 | Open the Gradio link, click **Example → blast** | "Same model, same metric as the report — running live." |
| 1:30 | Point at the two overlays | "Left: baseline. Right: no-dropout. Same image, both models agree on *blast*." |
| 2:15 | Point at the scores table | "Insertion and deletion are computed right now on this image — higher = more faithful." |
| 2:45 | Upload a **different** leaf (or another example) | "Works on any photo, not just our test set." |
| 3:30 | Tie back to the slide with the CI | "Across 300 images this deletion difference is +0.0225, CI [+0.007, +0.038] — that's the experiment." |

**Expected values** (exact numbers from the local run of the same code — your live
scores will differ slightly per image, that's real inference, not a recording):

| image | model | prediction | insertion | deletion |
|---|---|---|---|---|
| blast 100012 | baseline / no-dropout | blast ✓ / blast ✓ | 0.882 / 0.830 | 0.921 / 0.870 |
| brown_spot 100022 | baseline / no-dropout | brown_spot ✓ / brown_spot ✓ | 0.887 / 0.936 | 0.637 / 0.626 |
| downy_mildew 100019 | baseline / no-dropout | downy_mildew ✓ / downy_mildew ✓ | 0.809 / 0.920 | 0.591 / 0.423 |
| normal 100018 | baseline / no-dropout | normal ✓ / normal ✓ | 0.743 / 0.733 | 0.241 / 0.519 |
| hispa 100003 | baseline / no-dropout | hispa ✓ / hispa ✓ | 0.933 / 0.931 | 0.606 / 0.749 |

Full table: `demo/screenshots/scores.csv`. All 5 predictions are correct.

## 4. Fallback ladder (if something breaks live)

1. **Share link dead** → restart the Colab cell (links die with the runtime) — takes ~20 s.
2. **Colab dead / no internet** → show `demo/screenshots/*.png` (they are real outputs of
   the same code) + `scores.csv`.
3. **Total demo failure** → walk the repo: `README.md` §5 (exact commands) →
   `logs/07_bootstrap.log` (the CI) → `results/` tables. The report already shows the
   heatmaps (slide "What the heatmaps look like").

## 5. Offline local mode (no internet at all)

```powershell
# from the iot/ folder — works on this machine (CPU), already tested
venv-test\Scripts\python.exe demo\app.py render   # regenerate screenshots
venv-test\Scripts\python.exe demo\app.py serve    # local UI at http://127.0.0.1:7860
```

Note: on this PC, Windows App Control blocks sklearn/nltk native DLLs — `app.py`
auto-stubs them (they are not used by the faithfulness metric), so the demo still runs.

## 6. Talking points if the teacher asks

- **"Is it really live?"** — yes: `analyze()` re-runs Grad-CAM++ and 42 forward passes
  per model per image; nothing is precomputed.
- **"Why two models?"** — that's the whole experiment: one setting differs
  (`--drop-rate 0.3` vs `0.0`), everything else identical (README §5.2–5.3).
- **"Which is more faithful?"** — on 300 images: no-dropout is significantly better by
  deletion (+0.0225, CI excludes 0); insertion shows no difference; per-image results
  vary (see the table above) — that's why we bootstrap.
