# Project Audit — GeoGuessr Coach

**Audit date:** 2026-12-12
**Scope:** local workspace `final-project/`, parent folder `CSC173/` (read-only where accessible), remote repo `00hanas/saluta-csc173-repository` (branch `master`), and the professor's repo `jjmmontemayor/csc173-1s-2026` (`final-project/` templates and the course README/syllabus).
**Method:** I listed every file, compared local files with git, read the proposal and the printed Colab notebook (`../geoguessr.ipynb - Colab.pdf`, 21 pages, printed 2026-12-08), and downloaded the professor's templates.

> [!IMPORTANT]
> **Update (after inspecting `../geoguessr.ipynb`):** The Colab notebook actually reaches **Step 15** (including completed Step 14 creator-overlap analysis and Step 15 `SubsetPlan` recording). No images have been downloaded yet and no model has been trained, evaluated, or deployed. Every folder under `final-project/` except `data/` and `docs/` was empty at audit time.

### Step 14 & Step 15 findings from `geoguessr.ipynb`
- **Creator overlap (Step 14):** 95.8%–100.0% of official test images across all five countries come from `creator_id`s that also appear in `train.csv` (PH 97.7%, ID 97.0%, JP 100.0%, BR 95.8%, NO 98.4%).
- **SubsetPlan (Step 15):** `country_codes = ("PH", "ID", "JP", "BR", "NO")`, `pilot_images_per_class = 100`, `final_images_per_class = 1000` (train+val pool, 20% val grouped by `creator_id`), `test_images_per_class = 300`, `max_train_share_per_creator = 0.05` (max 50/creator in final), `max_test_share_per_creator = 0.10` (max 30/creator in test). Grouping validation by `creator_id` is even stronger than `sequence` alone because a sequence belongs to one creator.

---

## 1. Inventory of the local workspace

| Path | Contents found | Status |
|---|---|---|
| `proposal.md` | Full proposal (12.6 KB), same as the committed version (`025053a`) | ✅ Complete |
| `data/README.md` | 2-line placeholder ("Datasets are not stored in Git…") | 🟡 Placeholder |
| `data/metadata/`, `data/processed/` | Empty | ❌ Missing |
| `app/` | Empty | ❌ Missing |
| `checkpoints/` | Empty (and git-ignored) | ❌ Missing |
| `configs/` | Empty | ❌ Missing |
| `docs/` | Empty before this audit | ❌ Missing |
| `figures/` | Empty | ❌ Missing |
| `models/` | Empty | ❌ Missing |
| `notebooks/` | Empty — **the Colab notebook is not in the repo** | ❌ Missing |
| `results/` | Empty — result CSV/JSON files exist only on Google Drive | ❌ Missing |

Git does not track empty folders, so none of these empty folders will show up on GitHub.

### Related material outside `final-project/`

| Path | Finding |
|---|---|
| `../geoguessr.ipynb - Colab.pdf` | PDF printout of the real notebook (Colab ID `1LfMoFXbQgRPxaT9Hhmz2aPufLCKBs73W`). It is the **only local evidence** of the work done. |
| `../geoguessr-coach/geoguessr_coach.ipynb` | Stub: a title cell and a version-print cell. Records the local env: Python 3.13.7, torch 2.15.0+cpu, transformers 5.24.1, scikit-learn 1.9.1, no GPU. |
| `../geoguessr-coach/.venv/` | Local Windows virtual env. It can be reused for local app testing. |
| `../.gitignore` | Sensible rules (ignores `final-project/data/**`, `checkpoints/`, `*.pt`, `*.safetensors`, `*.bin`, `.venv/`), but it is **untracked** (never committed). |
| `../proposalDRAFT.md` | Copy of the professor's proposal template. Not needed. |

### Remote repository (`master`)
It contains only `final-project/proposal.md` under `final-project/`, plus `activities/03`, `activities/05`, and 3 commits. Nothing from the implementation has been pushed.

---

## 2. What the Colab notebook actually did (from the PDF)

| Step | Content | Evidence of execution | Assessment |
|---|---|---|---|
| 1 | Hardware check | Tesla T4 (15.6 GB), 12.7 GB RAM, 120 GB disk, Python 3.13.16 | ✅ |
| 2 | Library versions | torch 2.14.1+cu130, torchvision 0.29.1, transformers 5.24.1, huggingface_hub 1.33.0, pandas 2.2.3, numpy 2.4.6, Pillow 13.0.0, sklearn 1.6.1 | ✅ |
| 3 | Mount Drive, create `MyDrive/geoguessr-coach/{data,checkpoints,models,results,figures}` | Folder listing shown | ✅ |
| 4–6 | Imports, `Config` dataclass, `seed_everything(42)`, `environment.json` | Output shown | ✅ (see issues R1–R3) |
| 7 | Dataset description (markdown) | — | ✅ |
| 8 | HF repo tree: 98 train zips (246.4 GB, ~2.5 GB each), 5 test zips (9.4 GB), `train.csv` 2.915 GB, `test.csv` 0.116 GB | Output shown | ✅ |
| 9 | Downloaded both CSVs anonymously to Colab scratch (temporary) | Output shown | ✅ (files are lost when the session ends) |
| 10 | Column inspection: test 26 cols, train 32 cols; `sequence` exists in both; country = **ISO-2 codes** | Output shown | ✅ |
| 11 | Test metadata QA: 210,122 rows, 0 missing, 0 duplicate ids, 219 countries, 80,950 sequences (median 1, max 114 images) | Output shown | ✅ |
| 12 | Train counts (chunked): 4,894,684 rows, 0 missing, 0 duplicates, 222 countries | Output shown | ✅ |
| 13 | Ordering/photographer analysis: `lon_bin` **not** monotonic (96,667 decreases); per-candidate row ranges | Partial output (columns truncated in PDF) | 🟡 |
| 14 | Creator overlap between train and test | **Only the markdown header is visible — no code output** | ❌ Not done |
| Stage 4+ | Archive download, image extraction, splits, EDA, training, evaluation, game | — | ❌ Not started |

### Measured candidate-country counts (actual values from the notebook output)

| Country | Code | Official train images | Official test images |
|---|---|---:|---:|
| Philippines | PH | 9,872 | 2,440 |
| Indonesia | ID | 36,582 | 2,628 |
| Japan | JP | 209,205 | 2,128 |
| Brazil | BR | 140,599 | 10,425 |
| Norway | NO | 27,940 | 2,771 |

**Finding:** in the **metadata**, all five proposed countries have far more images than the planned ~1,000 train + validation and ≥500 test images per class. The class list can be provisionally confirmed. The final confirmation depends on how many images can actually be extracted from the archives.

Files saved on Drive (not in the repo): `results/candidate_country_counts.csv`, `candidate_ordering_and_creators.csv`, `config.json`, `country_counts_test.csv`, `country_counts_train.csv`, `environment.json`.

---

## 3. Inconsistencies

| # | Between | Inconsistency | Action |
|---|---|---|---|
| C1 | Proposal ↔ implementation | The proposal promises a full pipeline. Only metadata exploration exists. | Follow the implementation plan |
| C2 | Proposal ↔ professor | The syllabus requires `progress.md` (development milestone), `requirements.txt`, `presentation-link.md`, an experiment log, and an AI-use declaration. **None exist.** | Phase 11 |
| C3 | Proposal ↔ current request | The proposal plans a Jupyter-widgets game with Gradio as optional. The request now asks for a deployed web app. | Gradio becomes the primary UI; this is a justified extension of the proposal, not a change of method |
| C4 | Notebook ↔ repo | The notebook and its results live on Google Drive/Colab only. The repo has nothing reproducible. | Export the `.ipynb` and the Drive `results/` files into the repo |
| C5 | Notebook paths | Colab uses `MyDrive/geoguessr-coach`, and the local fallback writes `geoguessr-coach-local/` inside the CWD. Neither matches the repo layout `final-project/`. | Make the paths mirror the repo layout |
| C6 | Proposal text | It says "768-dimensional image feature". That is correct for CLIP ViT-B/32 `pooler_output` (the projected `image_embeds` are 512-d). | State explicitly that the head uses the 768-d pooled output |
| C7 | Template ↔ structure | The professor's README template references `images/` and `demo/`. The repo uses `figures/`. | Use `figures/` consistently, or rename, and keep the README links correct |

---

## 4. Scientific-validity review

| Area | Status | Notes / risk |
|---|---|---|
| Final classes | 🟡 Provisionally supported by metadata | All 5 candidates are viable. Confirm after extraction. |
| Official train/test separation | ✅ Planned correctly | Test images will come only from `images/test/*.zip`. |
| Sequence-aware validation split | ❌ Not implemented | Use `StratifiedGroupKFold` / `GroupShuffleSplit` grouped by `sequence`. |
| **Creator (photographer) overlap** | ❌ Unmeasured (Step 14 empty) | OSV-5M separates sequences, **not creators**. If a few creators dominate a country in both splits, the model may learn camera or vehicle cues. Measure it, report it, and cap images per creator in the training subset if concentration is high. |
| Near-duplicate test frames | ⚠️ Risk | Test sequences can hold up to 114 frames. Cap images per sequence in the evaluation subset (e.g., ≤3) so that a few long sequences don't dominate the metrics. |
| Augmentation | ⚠️ Design risk | **Horizontal flip must not be used.** It reverses driving side and mirrors text, which are real country cues. |
| CLIP preprocessing | ⚠️ Note | The default processor resizes the shortest side to 224 and center-crops 224×224. This discards the left and right edges of ~792×512 images. Use the same processing in training, evaluation, and the app, and document the loss of edge content. |
| Seeds / determinism | 🟡 Partial | `seed_everything` exists. Still missing: a DataLoader `generator`, `worker_init_fn`, and a recorded seed per run. |
| Model selection | ❌ Not defined in code | Use one selection metric on validation (macro-F1) for both models. The test set is evaluated **once**, after selection. |
| Baseline fairness | ❌ Not implemented | The baseline and the fine-tuned model must share the same subset, splits, preprocessing, augmentation, head, epoch budget, early-stopping rule, and seed(s). |
| Metrics | ❌ Not implemented | Accuracy, macro-P/R/F1, top-2/3, confusion matrix, per-class report, inference time, plus bootstrap 95% CIs and McNemar's test for the paired comparison. |
| Targets vs. results | ✅ Proposal is careful | Keep the "≥0.70 acc / macro-F1" targets labelled as **targets**. |

---

## 5. Reproducibility issues

- **R1** — The notebook is not in version control, and results exist only on Drive.
- **R2** — No `requirements.txt`. The versions are known (Step 2 output) but not pinned anywhere.
- **R3** — Metadata CSVs sit in temporary Colab scratch. The split manifests (ids per split) must be saved and committed (they are small) so that the subset can be rebuilt exactly.
- **R4** — `.gitignore` is untracked and ignores **all** of `final-project/data/**`. That rule would also block committing small split manifests. Add an exception (e.g., `!final-project/data/splits/`).
- **R5** — The Colab runtime (Python 3.13, torch 2.14.1+cu130) and the local runtime (Python 3.13.7, torch 2.15.0+cpu) differ slightly. A numerical consistency test between the notebook and app predictions is needed.

## 6. Deployment blockers

- **D1** — No trained model or weights exist.
- **D2** — The full-precision CLIP ViT-B/32 vision tower is ~350 MB, which exceeds GitHub's 100 MB per-file hard limit. The weights must live on the Hugging Face Hub (or another file host), not in GitHub.
- **D3** — No inference module, app, or app requirements.
- **D4** — GitHub Pages cannot run Python. The interactive demo needs a Python host (see `DEPLOYMENT_PLAN.md`).
- **D5** — Image licensing: OSV-5M is CC-BY-SA-4.0 (Mapillary contributors). Any images shown in the demo need attribution and share-alike notices.
- **D6** — Flag emojis don't render on Windows (they appear as letter pairs). Bundle small flag images instead.

## 7. Unnecessary or obsolete items

- `../geoguessr-coach/geoguessr_coach.ipynb` (stub) and `../proposalDRAFT.md` (template copy). These are outside `final-project/`. **Not deleting anything**; just flagging them.
- The empty `checkpoints/` folder is redundant with `models/` if only the best weights are kept. It can stay git-ignored.

## 8. Schedule risk

> [!WARNING]
> The course README lists the final documentation target as **December 4** (to be confirmed) and the final assessment window as **December 7–11, 2026**. Today is **December 12, 2026**. Please confirm your actual (possibly extended) deadline, because it determines whether optional items such as multi-seed runs, saliency maps, and upload mode stay in scope.

## 9. Summary

| Category | Items |
|---|---|
| **Completed** | Proposal; environment inspection; dataset repo inspection; metadata QA; per-country counts (train and test) |
| **Partial** | Archive-ordering analysis (Step 13); config/seed setup; `data/README.md` |
| **Missing** | Creator overlap (Step 14), image acquisition, subset and splits, EDA, baseline, fine-tuning, evaluation, error analysis, inference module, web app, deployment, README report, `progress.md`, `requirements.txt`, `presentation-link.md`, demo video, AI-use declaration, GitHub Pages |
| **Obsolete** | Stub notebook and template copy outside `final-project/` (kept as-is) |
