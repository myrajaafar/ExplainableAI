# Dataset provenance (spec requirement M2)

## Primary dataset — Paddy Doctor

| Field | Record |
|---|---|
| **Name** | Paddy Doctor — Paddy Disease Classification |
| **URL** | https://www.kaggle.com/competitions/paddy-disease-classification |
| **DOI** | None assigned (Kaggle competition dataset; no DOI minted). The accompanying method paper is cited below. |
| **Licence** | Dataset source: Kaggle competition data (free to use for the competition and research; the images are **not redistributed** in this repository, per the reference authors' practice). |
| **Size** | 10,407 JPEG images (train_images/), 10 classes, ~2,000 × 1,500 px source resolution; `train.csv` (image_id, label, variety, age) = 10,407 rows. Total archive ≈ 1.1 GB uncompressed. |
| **Classes (count)** | normal 1,764 · blast 1,738 · hispa 1,594 · dead_heart 1,442 · tungro 1,088 · brown_spot 965 · downy_mildew 620 · bacterial_leaf_blight 479 · bacterial_leaf_streak 380 · bacterial_panicle_blight 337 |
| **Local copy** | `data/paddy-disease-classification/` (not committed — see `.gitignore`) |

Class counts above are read directly from the committed `train.csv` (10,407 rows).

## Data split used for every reported number

We do **not** create our own split. Every number in this repository uses the reference
implementation's leakage-controlled split file:

* **File:** `ExplainableCropAI/experiments/outputs/splits.csv` (fixed reference commit `96138f3`)
* **Counts:** train 7,300 / val 1,567 / test 1,540 (total 10,407)
* Test-set class counts: normal 266 · blast 249 · hispa 245 · dead_heart 217 · tungro 151 ·
  brown_spot 142 · downy_mildew 96 · bacterial_leaf_blight 74 · bacterial_leaf_streak 51 ·
  bacterial_panicle_blight 49
* The split is fixed in the repository (not regenerated), so baseline and modification are
  evaluated on **identical** data (spec M6).

## Reference work (source code + model)

| Field | Record |
|---|---|
| **Name** | ExplainableCropAI: Interpretable Deep Learning for Agricultural Disease Diagnosis and Decision Support |
| **Authors** | Santosh Kumar, Durgesh Nandan, Sumit Kumar |
| **Code** | https://github.com/santoshray02/ExplainableCropAI (commit `96138f3363e46c5d9d4ee90e70c1443195ffc255`, MIT licence) |
| **Archive DOI** | https://doi.org/10.5281/zenodo.21030214 (v1.1.0, released 2026-10-13, CC-BY-4.0) |
| **Model checkpoint** | `convnextv2_tiny_paddy_doctor.pth`, 111.6 MB, SHA-256 `cd0f3da78674441fc0475594f8732a89c68d991bbee5a4477eaceec2eda15d1f` (GitHub release v1.1) |
| **Status** | Manuscript under review at *The Visual Computer* (per Zenodo record); the repository states submission to a Springer Nature journal. |
