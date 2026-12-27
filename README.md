# Can We Trust a Heatmap? Auditing the Explanations of ExplainableCropAI

**BRIDGE-AI mini-project — Explainable AI theme · MR-SPI-A2, ISSAT Sousse**
**Members:** Mira Jaafar, Rima Hdaya

We reproduce the paddy-disease classification and Grad-CAM++ explanation pipeline of
[ExplainableCropAI](https://github.com/santoshray02/ExplainableCropAI) (Kumar, Nandan & Kumar), then test **one targeted
change**: does the dropout rate of the classifier affect the *faithfulness* of its heatmaps?

Every number reported below comes from a run whose raw output is committed in [`logs/`](logs/) and whose
transcribed table is in [`results/`](results/) (spec requirement M7).

---

## 1. Repository layout

```
IoT_Project.ipynb        # the full experiment notebook (all runs, all outputs)
logs/                    # raw verbatim outputs of every run (extracted from the notebook)
results/                 # result tables (CSV) transcribed from those logs
article/                 # 4-page IEEE two-column article (.tex + figures)
data_provenance.md       # dataset name, URL, licence, size (spec M2)
requirements.txt         # pinned dependencies
requirements.lock.txt    # exact pip-freeze environment of our runs
```

The reference implementation is **not** vendored; the notebook clones it at a fixed commit (see §3).

---

## 2. Environment

* Python 3.13 (Google Colab, T4 GPU for training; CPU is sufficient for evaluation)
* `requirements.txt` pins the direct dependencies. The exact transitive environment of our runs was
  captured with `pip freeze > requirements.lock.txt` inside the notebook (cell 2) and is committed at
  the repository root as [`requirements.lock.txt`](requirements.lock.txt); `lime==0.2.0.1` and
  `scikit-image==0.25.2` are confirmed from the run logs.

```bash
pip install -r requirements.txt
```

---

## 3. Data and model checkpoint

**Dataset** — see [`data_provenance.md`](data_provenance.md) for the full record (name, URL, licence, size).

```bash
# Kaggle CLI (or browser): download the competition archive
kaggle competitions download -c paddy-disease-classification -p data/
unzip -q data/paddy-disease-classification.zip 'train_images/*' -d data/
```

**Reference code** (fixed commit, cloned by the notebook):

```bash
git clone https://github.com/santoshray02/ExplainableCropAI.git
cd ExplainableCropAI && git checkout 96138f3363e46c5d9d4ee90e70c1443195ffc255 && cd ..
```

**Released checkpoint** (used only for the reproduction check in §5.1, not for our training):

```bash
wget -O ExplainableCropAI/experiments/outputs/baseline_convnextv2_tiny.pth \
  https://github.com/santoshray02/ExplainableCropAI/releases/download/v1.1/convnextv2_tiny_paddy_doctor.pth
# SHA-256 cd0f3da78674441fc0475594f8732a89c68d991bbee5a4477eaceec2eda15d1f
```

**Data split** — we use the authors' leakage-controlled split file `experiments/outputs/splits.csv`
(7,300 train / 1,567 val / 1,540 test; 10,407 images total). **Every number in this repository is
computed on this split**; the test split is never touched during training.

---

## 4. Two patches the notebook applies (and why)

1. **`--drop-rate` CLI argument** — the authors' `run_baselines_ablation.py` hardcodes
   `drop_rate=0.3`. Our ablation needs to train the *same* script with `0.0`, so the notebook
   replaces the constant with `args.drop_rate` and adds the argument (cell 8; `git diff --stat` in
   `logs/00_setup_patch.txt`). This is the **only** behavioural change we make to the training code.
2. **`np.trapz` → `np.trapezoid`** — NumPy 2.0 removed `np.trapz`; pure compatibility fix with no
   effect on values (cell 14; `logs/00_setup_npfix.txt`).

---

## 5. Exact commands reproducing each reported number

All commands run from the `ExplainableCropAI/` directory, seed **42** everywhere, batch size 32,
15 epochs, learning rate 1e-4 (see `run_config.json` in `logs/00_setup_debug_config.txt`).

### 5.1 Reproduction of the reference experiment (spec M4)

```bash
# (a) Evaluate the authors' released checkpoint -> reproduction_gap.csv, row 1
python experiments/run_eval.py \
  --checkpoint experiments/outputs/baseline_convnextv2_tiny.pth \
  --splits-csv experiments/outputs/splits.csv \
  --output-dir runs/released_ckpt_eval
# logged in logs/A1_eval_pretrained_checkpoint.txt: accuracy 97.5, macro-F1 96.9, n_test 1540

# (b) Reproduce the authors' 30-image explanation table (6 methods) -> reproduction_30_images.csv
python experiments/run_explanation_faithfulness.py \
  --checkpoint experiments/outputs/baseline_convnextv2_tiny.pth \
  --methods gradcam gradcampp layercam ig lime shap \
  --max-images 30 --seed 42 --output-dir outputs_repro
# logged in logs/A6_reproduce_30_images.txt / A6b_repro_diff.txt / A8_per_image_diff.txt
```

### 5.2 Baseline training (dropout = 0.3)

```bash
python experiments/run_baselines_ablation.py --mode baselines \
  --backbones convnextv2_tiny --epochs 15 --batch-size 32 --seed 42 \
  --drop-rate 0.3 --splits-csv experiments/outputs/splits.csv \
  --output-dir runs/drop0.3 2>&1 | tee runs/drop0.3/train.log
# logged in logs/02_train_drop0.3.log -> baseline_vs_ablation.csv row "baseline"
```

### 5.3 The one modification: ablation training (dropout = 0.0)

```bash
python experiments/run_baselines_ablation.py --mode baselines \
  --backbones convnextv2_tiny --epochs 15 --batch-size 32 --seed 42 \
  --drop-rate 0.0 --splits-csv experiments/outputs/splits.csv \
  --output-dir runs/drop0.0 2>&1 | tee runs/drop0.0/train.log
# logged in logs/04_train_drop0.0.log -> baseline_vs_ablation.csv row "no_dropout_ablation"
```

> **Baseline vs modification (spec M5–M6):** identical script, split, seed, epochs, batch size and
> learning rate — **the only difference between §5.2 and §5.3 is `--drop-rate`.**

### 5.4 Evaluation and explanation faithfulness (300 test images)

```bash
# headline metrics of the modified model -> eval_drop0.0_headline.csv, per_class_metrics_drop0.0.csv
python experiments/run_eval.py --checkpoint runs/drop0.0/baseline_convnextv2_tiny.pth \
  --splits-csv experiments/outputs/splits.csv --output-dir runs/drop0.0/eval \
  2>&1 | tee runs/drop0.0/eval.log

# insertion/deletion AUC for both models + a repeat run for the noise floor -> faithfulness_300.csv
for D in 0.3 0.0; do
  python experiments/run_explanation_faithfulness.py --checkpoint runs/drop$D/baseline_convnextv2_tiny.pth \
    --methods gradcampp --max-images 300 --seed 42 --output-dir runs/drop$D/faith \
    2>&1 | tee runs/drop$D/faith.log
done
python experiments/run_explanation_faithfulness.py --checkpoint runs/drop0.3/baseline_convnextv2_tiny.pth \
  --methods gradcampp --max-images 300 --seed 42 --output-dir runs/drop0.3/faith_repeat
# logged in logs/06_eval_faithfulness.log
```

### 5.5 Paired bootstrap confidence intervals → `bootstrap_ci.csv`

```python
# notebook cell 29; logged in logs/07_bootstrap.log
def paired(pa, pb, label):
    a = pd.read_csv(pa); b = pd.read_csv(pb)
    a = a[a.method == "gradcampp"]; b = b[b.method == "gradcampp"]
    m = a.merge(b, on="image", suffixes=("_a", "_b"))
    rng = np.random.default_rng(42)
    for k in ["insertion", "deletion"]:
        d = (m[k + "_b"] - m[k + "_a"]).values
        boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"  {k}: mean diff {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")

paired("runs/drop0.3/faith/explanation_per_image.csv",
       "runs/drop0.0/faith/explanation_per_image.csv", "NO-DROPOUT minus BASELINE")
paired("runs/drop0.3/faith/explanation_per_image.csv",
       "runs/drop0.3/faith_repeat/explanation_per_image.csv", "noise floor")
```

### 5.6 Per-disease breakdown → `per_class_deletion_diff.csv`

Notebook cell 31, logged in `logs/08_per_class_breakdown.txt`.

---

## 6. Headline results

| Result | Value | Log |
|---|---|---|
| Reproduction gap (released ckpt vs paper) | 97.5 % acc / 96.9 macro-F1 vs published 97.5 % | `A1_…` |
| Our baseline (drop 0.3), test | **97.7 % acc, 97.6 macro-F1** | `02_train_drop0.3.log` |
| Our ablation (drop 0.0), test | **97.7 % acc, 97.5 macro-F1** | `04_train_drop0.0.log` |
| Faithfulness, 300 images (ins / del) | 0.855 / 0.566 (drop 0.3) vs 0.857 / 0.588 (drop 0.0) | `06_eval_faithfulness.log` |
| Paired bootstrap, deletion Δ | **+0.0225, 95 % CI [+0.0071, +0.0379]** (excludes 0) | `07_bootstrap.log` |
| Paired bootstrap, insertion Δ | +0.0022, 95 % CI [−0.0055, +0.0097] (crosses 0) | `07_bootstrap.log` |
| Noise floor (same run twice) | exactly 0.0000 | `07_bootstrap.log` |

**Reading the metrics:** both insertion and deletion AUC are defined so that **higher = more faithful**
(`deletion_auc = 1 − area under the deletion curve`, `src/evaluation/explanation_metrics.py` lines
117–118 of the reference repo). The paired difference is computed as *drop0.0 − drop0.3*, so the
positive deletion difference means **the no-dropout model's heatmaps are significantly more faithful
by the deletion metric**, while insertion shows no significant difference. Per-disease effects are
mixed (`results/per_class_deletion_diff.csv`): brown spot, bacterial leaf blight and streak get
*worse* without dropout, blast / normal / panicle blight get *better*.

---

## 7. Article

The 4-page IEEE two-column article is in [`article/`](article/). Compile with:

```bash
pdflatex main.tex && pdflatex main.tex   # run twice for references
```

---

## 8. Citation of the reference work

```bibtex
@software{explainablecropai,
  author  = {Kumar, Santosh and Nandan, Durgesh and Kumar, Sumit},
  title   = {ExplainableCropAI: Interpretable Deep Learning for Agricultural Disease
             Diagnosis and Decision Support},
  year    = {2026},
  version = {1.1.0},
  doi     = {10.5281/zenodo.21030214},
  url     = {https://github.com/santoshray02/ExplainableCropAI}
}
```
