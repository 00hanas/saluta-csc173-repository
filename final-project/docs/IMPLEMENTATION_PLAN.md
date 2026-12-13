# Implementation Plan — GeoGuessr Coach

**Companion docs:** [PROJECT_AUDIT.md](PROJECT_AUDIT.md) · [DEPLOYMENT_PLAN.md](DEPLOYMENT_PLAN.md) · [REQUIREMENTS_CHECKLIST.md](REQUIREMENTS_CHECKLIST.md)

**Guiding rules:** follow the proposal's method; reuse the existing Colab notebook (Steps 1–13); never touch the official test set before final evaluation; report measured results only; keep targets (acc/macro-F1 ≥ 0.70) labelled as targets.

**Where things run:** 🖥️ = Windows laptop (CPU) · ☁️ = Google Colab T4 GPU + Drive

```mermaid
flowchart LR
  P1["1 Setup"] --> P2["2 Dataset"] --> P3["3 EDA + preprocessing"]
  P3 --> P4["4 Frozen baseline"] --> P6["6 Evaluation"]
  P3 --> P5["5 Partial fine-tune"] --> P6
  P6 --> P7["7 Error analysis"]
  P6 --> P8["8 Inference module"] --> P9["9 Web app"] --> P10["10 Test + deploy"]
  P7 --> P11["11 Docs + deliverables"]
  P10 --> P11
```

Priority legend: **[M]** mandatory academic requirement · **[R]** recommended for rigor · **[O]** optional enhancement

---

## Phase 1 — Project organization and environment setup
**Status:** 🟡 Partial (folders exist but are empty; envs exist but nothing is pinned) · **Effort:** ~1.5 h · **Depends on:** —

- [ ] **[M]** Export the Colab notebook (*File → Download .ipynb*) to `notebooks/01_data_preparation.ipynb`. Keep the outputs.
- [ ] **[M]** Copy the Drive `results/*.csv|json` files (6 files) into `results/metadata/`.
- [ ] **[M]** Commit the parent `.gitignore` and add exceptions for small manifests: `!final-project/data/splits/` and `!final-project/data/splits/**`.
- [ ] **[M]** Create `requirements.txt` (training/notebook), pinned to the Colab versions recorded in Step 2.
- [ ] **[R]** Make the notebook paths mirror the repo layout (`data/`, `results/`, `figures/`, `models/`) under a single `PROJECT_ROOT`.
- [ ] **[R]** Add the missing determinism: a seeded DataLoader `generator`, `worker_init_fn`, and the seed written into every results file.
- [ ] Add `.gitkeep` or short `README.md` files so the needed folders appear on GitHub.

**Affected files:** `notebooks/`, `results/metadata/`, `../.gitignore`, `requirements.txt`
**Outputs:** a versioned notebook, pinned deps, and the agreed directory structure (below)
**Acceptance:** `git status` shows the notebook and result files tracked; no file >50 MB is staged; `pip install -r requirements.txt` works in Colab.

### Proposed final directory structure

```text
final-project/
├── README.md                  # NEW  technical report (professor template) — also the GitHub Pages page
├── proposal.md                # KEEP
├── progress.md                # NEW  required development milestone (professor template)
├── presentation-link.md       # NEW  required: video/slides links
├── requirements.txt           # NEW  training + notebook dependencies (pinned)
├── notebooks/
│   ├── 01_data_preparation.ipynb   # EXISTING Colab notebook (Steps 1–14) + extraction, splits, EDA
│   ├── 02_training.ipynb           # NEW  frozen baseline + partial fine-tuning (model selection on val only)
│   └── 03_evaluation.ipynb         # NEW  single test evaluation, comparison, error analysis, latency
├── configs/
│   └── experiment.json        # NEW  final hyper-parameters + class list (single source of truth)
├── data/
│   ├── README.md              # UPDATE  acquisition steps, license, attribution
│   ├── splits/                # NEW (committed)  train.csv / val.csv / test.csv manifests (id, country, sequence, creator_id)
│   ├── metadata/              # ignored  raw OSV-5M CSVs (re-downloadable)
│   └── processed/             # ignored  extracted images (lives on Drive)
├── models/
│   └── README.md              # NEW  where the weights live (HF Hub link), checksum, how to download
├── checkpoints/               # ignored  intermediate training checkpoints (Drive only)
├── results/
│   ├── metadata/              # Drive CSVs from Steps 6–13
│   ├── training_logs/         # per-epoch CSV for each run
│   ├── metrics_baseline.json, metrics_finetuned.json, comparison.csv
│   ├── per_class_report.csv, test_predictions.csv, latency.json
│   └── experiment_log.md      # NEW  dated log of every run (required "experiment log")
├── figures/                   # PNGs used by README (curves, confusion matrices, sample grids, errors)
├── app/                       # = the Hugging Face Space contents
│   ├── app.py                 # Gradio UI (game + upload + about)
│   ├── inference.py           # model definition, loading, preprocessing, predict()
│   ├── game.py                # round logic and scoring (pure Python, testable)
│   ├── requirements.txt       # CPU-only runtime deps
│   ├── README.md              # Space card (YAML header + attribution)
│   ├── assets/                # style.css, flags/*.svg, logo
│   ├── image_pool/            # ~150–250 held-out test images, opaque filenames + pool.csv
│   └── tests/                 # test_inference.py, test_game.py
├── demo/                      # NEW  short GIF/screenshots for README (video itself linked, not committed)
└── docs/                      # planning docs (this folder); stays as engineering notes
```

**Changes explained:**
- **Added:** `progress.md`, `presentation-link.md`, `requirements.txt` (professor's required layout), `data/splits/` (reproducibility), `results/experiment_log.md` (required experiment log), `demo/`, and the app sub-files.
- **Notebooks split into three** so the expensive data step runs once, training can be re-run on its own, and the test evaluation stays physically separate from model selection.
- **Kept:** `configs/` (one JSON). `checkpoints/` stays local/Drive-only and ignored.
- **Removed:** nothing. The stub notebook outside `final-project/` is left untouched.

---

## Phase 2 — Dataset preparation and verification ☁️
**Status:** 🟡 Metadata done; images ❌ · **Effort:** ~4–6 h (mostly download/extract wall time) · **Depends on:** Phase 1

- [ ] **[M]** Finish Step 14: count creator overlap between train and test per country, and the share of test images from shared creators. Save `results/metadata/creator_overlap.csv`.
- [ ] **[M]** Probe **one** train archive (e.g., `images/train/00.zip`, ~2.5 GB). List its file names, join them to `train.csv` by `id`, and measure (a) the per-country counts inside it and (b) whether archive *k* matches CSV row block *k* (this tests the Step 13 hypothesis).
- [ ] **[M]** Choose the archives using that evidence. Download one at a time with `hf_hub_download`, extract **only** the selected-country ids with `zipfile` (no full extraction), and delete the zip. Stop when every class reaches its quota. *(If images are spread evenly, PH ≈ 100 per archive, so ~12 archives (~30 GB of streamed downloads, never stored at once). If they are clustered, it will be far fewer.)*
- [ ] **[M]** Download the 5 test archives (9.4 GB total) and extract the selected countries only.
- [ ] **[M]** Integrity check: open every image with PIL (`verify()` then `load()`), record size and mode, and drop corrupt files into `results/metadata/dropped_images.csv`.
- [ ] **[M]** Build the subset (seed 42):
  - Train + val: up to **1,200 per class** from the official train set → **1,000 train / 200 val**, split with `StratifiedGroupKFold` (or per-class `GroupShuffleSplit`) grouped by `sequence`.
  - **[R]** Cap images per `sequence` (e.g., ≤5) and per `creator_id` (cap decided from Step 14 evidence) so that single cameras don't dominate.
  - Test: from the official test set only, balanced, **up to 500 per class**, ≤3 images per sequence.
  - Demo pool: up to 40 per class from official test images (see Phase 9).
- [ ] **[M]** Assert: no `id` and no `sequence` shared between train and val; no test `id` appears in train/val; class counts are as intended.
- [ ] Save the manifests to `data/splits/{train,val,test,demo_pool}.csv` and resized images (shorter side 256 px, JPEG q=90) to `Drive/.../data/processed/{split}/{country}/{id}.jpg`.
- [ ] **[M]** Confirm the final class list and record it in `configs/experiment.json`. If a class falls short, apply the proposal's rule (replace it with a comparable country, or use class weights).

**Outputs:** the image subset on Drive (~1 GB), committed manifests, integrity log, creator-overlap table
**Acceptance:** the leakage assertions pass; the manifest counts match the images on disk; the final per-split class counts are printed in the notebook.

---

## Phase 3 — Exploratory data analysis and preprocessing ☁️
**Status:** ❌ · **Effort:** ~2–3 h · **Depends on:** Phase 2

- [ ] **[M]** Class-distribution table and bar chart per split → `figures/class_distribution.png`
- [ ] **[M]** 5×6 sample grid (one row per country) → `figures/sample_grid.png` (with attribution caption)
- [ ] **[R]** Lat/lon scatter of train/val/test points per country (matplotlib only) → `figures/geo_scatter.png`
- [ ] **[R]** Image width/height stats; sequences and creators per class
- [ ] **[M]** Define preprocessing **once** in a shared function and reuse it in the app:
  - Eval/test/app: `CLIPImageProcessor` from `openai/clip-vit-base-patch32` (resize shortest side to 224 → center crop 224 → CLIP mean/std).
  - Train augmentation: `RandomResizedCrop(224, scale=(0.6, 1.0), ratio≈(0.75, 1.33))`, mild `ColorJitter(0.2, 0.2, 0.1)`, then CLIP normalization. **No horizontal flip** (it would reverse driving side and text).
- [ ] Save an augmentation preview → `figures/augmentation_examples.png`

**Acceptance:** figures are saved; the preprocessing code is the same object used by training, evaluation, and the app (verified in Phase 8).

---

## Phase 4 — Frozen CLIP encoder baseline ☁️
**Status:** ❌ · **Effort:** ~2 h (GPU time ~10–20 min) · **Depends on:** Phase 3

- [ ] **[M]** Model: `CLIPVisionModel` (frozen, `eval()`, `requires_grad=False`) → `pooler_output` (768-d) → `Dropout(0.1)` → `Linear(768, C)`.
- [ ] **[M]** Training: AdamW (head lr 1e-3, wd 0.01), cross-entropy, batch 32, max 15 epochs, early stopping (patience 3) on **val macro-F1**, AMP on T4.
- [ ] **[M]** Same DataLoaders and augmentation as Phase 5 (fairness). Precomputing embeddings is *not* used, so that both models see identical augmented inputs.
- [ ] Log per-epoch train/val loss, accuracy, and macro-F1 → `results/training_logs/baseline_seed42.csv`. Save the best head → `checkpoints/baseline_best.pt`.
- [ ] Append a run entry to `results/experiment_log.md` (date, config, best epoch, val metrics, time/epoch).

**Acceptance:** a learning curve exists; best-epoch val metrics are recorded; **no test data loaded**.

---

## Phase 5 — Partial fine-tuning of CLIP ViT-B/32 ☁️
**Status:** ❌ · **Effort:** ~3 h (GPU ~30–60 min) · **Depends on:** Phase 3 (can run right after Phase 4)

- [ ] **[M]** Same architecture. Unfreeze the last *k* encoder blocks + `post_layernorm`. Use parameter groups: encoder lr 1e-5, head lr 1e-3, wd 0.01, max 10 epochs, patience 3, optional linear warm-up.
- [ ] **[M]** Choose *k* ∈ {1, 2} by **val macro-F1 only** (the proposal allows 1–2 blocks). Record both runs.
- [ ] **[R]** If time permits: repeat the chosen configuration and the baseline with seeds {42, 43, 44} and report mean ± std.
- [ ] Save the best model → `checkpoints/finetuned_best.pt`, then export to `models/geocoach-clip-b32/` (`model.safetensors`, `config.json` with classes/k/model_name, `preprocessor_config.json`).
- [ ] Log time per epoch and peak GPU memory.

**Acceptance:** the val-selected configuration is justified in the log; the exported folder reloads and reproduces val accuracy exactly.

---

## Phase 6 — Model evaluation and baseline comparison ☁️
**Status:** ❌ · **Effort:** ~2–3 h · **Depends on:** Phases 4 and 5 (selection frozen)

- [ ] **[M]** Load both selected models and run the **official test subset once**. Save per-image probabilities → `results/test_predictions.csv`.
- [ ] **[M]** Metrics for each model: accuracy, macro-precision, macro-recall, macro-F1, top-2 and top-3 accuracy, per-class P/R/F1 → `results/metrics_*.json`, `results/per_class_report.csv`, `results/comparison.csv`
- [ ] **[M]** Confusion matrices (counts + row-normalized) → `figures/confusion_baseline.png`, `figures/confusion_finetuned.png`
- [ ] **[R]** 95% bootstrap CIs (1,000 resamples) for accuracy and macro-F1; **McNemar's test** for the paired baseline vs. fine-tuned comparison.
- [ ] **[M]** Inference time: GPU and CPU, batch 1, 10 warm-up + median of 100 runs → `results/latency.json`
- [ ] **[M]** Compare the measured results with the proposal's **targets** in a table with columns *target / measured / met?*. Report shortfalls as they are.

**Acceptance:** every number in the README traces to a file in `results/`; the test set was touched only in this phase.

---

## Phase 7 — Error analysis and result visualization ☁️
**Status:** ❌ · **Effort:** ~2–3 h · **Depends on:** Phase 6

- [ ] **[M]** Training/validation curves for both models → `figures/curves_*.png`
- [ ] **[M]** Top confused pairs (expected: PH↔ID). Show a gallery of the most-confident errors and of correct predictions per class → `figures/errors_gallery.png`
- [ ] **[R]** Accuracy by available metadata (e.g., `land_cover`, `drive_side`, urban vs. rural if derivable), only where group sizes allow.
- [ ] **[R]** Confidence analysis: confidence histogram for correct vs. wrong, or a reliability diagram.
- [ ] **[O]** Attention rollout / Grad-CAM-style maps on a few images, explicitly labelled as supporting evidence only.
- [ ] Write the findings as short evidence-based bullet points (input for the README Discussion section).

**Acceptance:** each claim in the Discussion cites a figure or table.

---

## Phase 8 — Model inference pipeline 🖥️
**Status:** ❌ · **Effort:** ~2 h · **Depends on:** Phase 5 export

- [ ] **[M]** `app/inference.py`: a `GeoCoachClassifier` class identical to the notebook's; `load_model(source)` (local folder **or** HF Hub repo id); `predict(pil_image, k=3) -> list[(country, prob)]`; uses the saved `preprocessor_config.json`; `torch.inference_mode()`; CPU by default; model cached once per process.
- [ ] **[M]** Robust input handling: EXIF orientation, RGBA/grayscale → RGB, size limits, clear error messages.
- [ ] **[M]** **Consistency test:** for 20 test images, the app's probabilities match `results/test_predictions.csv` (max abs diff < 1e-4 in fp32).
- [ ] **[R]** Measure CPU latency locally and compare it with the Colab CPU figure.
- [ ] **[O]** Dynamic int8 quantization, adopted **only if** the measured accuracy change on the test predictions is negligible and reported.

**Acceptance:** `pytest app/tests` passes locally on Windows.

---

## Phase 9 — Web application development 🖥️
**Status:** ❌ · **Effort:** ~6–8 h · **Depends on:** Phase 8 (UI work can start earlier with a mock predictor)

Stack: **Gradio `gr.Blocks`** with custom CSS (see [DEPLOYMENT_PLAN.md](DEPLOYMENT_PLAN.md) for the reasoning).

- [ ] **[M]** Landing screen: title, a one-line pitch, "How to play" (3 steps), a **Start** button, and the round count (5 by default).
- [ ] **[M]** Round screen: a random image from `app/image_pool/` (opaque filenames, no metadata exposed), a country picker built from the **model's actual classes** (flag + name buttons/radio), and **Submit guess**.
- [ ] **[M]** Reveal (only after submit): correct country, the user's verdict, AI top-3 with confidence bars, AI verdict, round points, running score (Human vs. AI), and **Next round**.
- [ ] **[M]** Final summary: scores, a per-round table, a winner banner, **Play again** (new random images, no repeats within a game).
- [ ] **[M]** "About the model" tab: architecture, dataset and classes, **measured** metrics loaded from `results/` JSON (never hard-coded), limitations, image attribution (CC-BY-SA 4.0, Mapillary contributors / OSV-5M).
- [ ] **[O]** "Test your own photo" tab: upload → top-k, with a warning that the model can only answer one of the C countries.
- [ ] Visual identity: travel/passport theme (cream paper background, deep-teal and coral accents, a subtle map-grid or dotted-route background, stamp-style score badges), clean font (Inter/Outfit via the Gradio theme), responsive layout, gentle fade/slide on reveal. Bundled SVG flags (no emoji, so Windows renders them).
- [ ] Game logic in `app/game.py` (pure functions + `gr.State`) so it can be unit-tested.

**Acceptance:** a full 5-round game works locally on desktop and at a mobile width; AI predictions never reach the client before submit; no external paid APIs; no login or database.

---

## Phase 10 — Testing and deployment 🖥️ → ☁️
**Status:** ❌ · **Effort:** ~3–4 h · **Depends on:** Phase 9 · **Needs your approval before publishing**

- [ ] **[M]** Unit tests: `test_inference.py` (shapes, probabilities sum to 1, consistency), `test_game.py` (scoring, no repeats, state reset).
- [ ] **[M]** Manual QA checklist: all rounds, play again, a bad upload, slow network, mobile width.
- [ ] **[M]** Upload the weights to an HF **model** repo; deploy `app/` to an HF **Space** (Gradio SDK, CPU basic). Steps are in the deployment plan.
- [ ] **[M]** Smoke-test the live Space: cold-start time, latency, one full game.
- [ ] **[M]** Fallback ready: local run instructions + Colab `share=True` link + recorded demo video.

**Acceptance:** the public Space URL works in an incognito window; the README links to it.

---

## Phase 11 — Research documentation and final deliverables 🖥️
**Status:** ❌ (proposal only) · **Effort:** ~6–8 h · **Depends on:** Phases 6, 7, 10

- [ ] **[M]** `README.md` following the professor's template: Abstract, Introduction, Related Work, Methodology (dataset, splits, preprocessing, architecture, hyper-parameter table), Experiments & Results (measured tables + figures), Demo, Discussion, Ethical Considerations, Conclusion, Installation, References, GitHub Pages link.
- [ ] **[M]** `progress.md` (professor's template), written truthfully with dates. It covers the milestone status as reached; it is not back-filled with invented interim numbers.
- [ ] **[M]** `results/experiment_log.md`: every run, including failed ones.
- [ ] **[M]** AI-use declaration (a README section) disclosing generative-AI assistance, as the syllabus requires.
- [ ] **[M]** Ethics and limitations: geographic/crowd-sourcing bias, 5-country scope, privacy (Mapillary blurring; surveillance/misuse potential of geolocation), license and attribution.
- [ ] **[M]** References: Astruc et al. (CVPR 2024), Radford et al. (CLIP, ICML 2021), Dosovitskiy et al. (ViT, ICLR 2021), Goodfellow et al. (2016), plus the Hugging Face Transformers and Gradio docs. Only works actually used; each one checked.
- [ ] **[M]** Demo video (~5 min, per the template) + `presentation-link.md`; a GIF in `demo/`.
- [ ] **[M]** Enable **GitHub Pages** (master / root) so that `https://00hanas.github.io/saluta-csc173-repository/final-project/` renders the README.
- [ ] **[M]** Submission evidence: repo URL, commit hash, Space URL, video link.

**Acceptance:** every item in [REQUIREMENTS_CHECKLIST.md](REQUIREMENTS_CHECKLIST.md) is ticked; every reported number is traceable to `results/`.

---

## Effort and order summary

| Order | Phase | Priority | Effort | Runs on |
|---|---|---|---|---|
| 1 | Setup | M | 1.5 h | 🖥️ |
| 2 | Dataset | M | 4–6 h | ☁️ |
| 3 | EDA + preprocessing | M | 2–3 h | ☁️ |
| 4 | Frozen baseline | M | 2 h | ☁️ |
| 5 | Partial fine-tuning | M | 3 h | ☁️ |
| 6 | Evaluation | M | 2–3 h | ☁️ |
| 7 | Error analysis | M/R | 2–3 h | ☁️ |
| 8 | Inference module | M | 2 h | 🖥️ |
| 9 | Web app | M (+O upload) | 6–8 h | 🖥️ |
| 10 | Test + deploy | M | 3–4 h | 🖥️/☁️ |
| 11 | Docs + deliverables | M | 6–8 h | 🖥️ |
| | **Total** | | **~34–45 h** | |

**If time is short, drop in this order:** attention maps → upload mode → multi-seed runs → metadata-group analysis. Never drop: baseline comparison, test metrics, confusion matrix, per-class results, limitations, README, demo.
