# CSC173 Deep Computer Vision Project Progress Report
**Student:** Juhanara Saluta, 2023-0167  
**Date:** December 13, 2026  
**Repository:** https://github.com/00hanas/saluta-csc173-repository/tree/master/final-project  

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation (5-Country Primary) | ✅ Completed | 6,500 street-view images extracted from OSV-5M (`4,027 train / 973 val / 1,500 official test`); all leakage assertions passed |
| Training & Evaluation (5-Country Primary) | ✅ Completed | Frozen baseline (`79.33%` acc / `0.7866` F1) vs. fine-tuned `k=1` (**80.40% acc / 0.8007 macro-F1**, `94.47%` top-2, `166.23 ms` CPU latency) |
| 10-Country World Edition Scaling Extension | ✅ Completed | 10,000 images across **10 countries & 6 continents** (`6,346 train / 1,654 val / 2,000 official test`): fine-tuned `k=2` reached **73.60% acc / 0.7342 macro-F1** vs. frozen baseline **70.65%** (**statistically significant McNemar `p = 0.000186`**) |
| Interactive Web Application (`app/app.py`) | ✅ Completed | Soft-Clay editorial Gradio UI with 250 unseen test images (10 countries), Light/Dark mode, 4 game modes, 50/50 lifeline, GeoCoach Field Tips, photo upload mode, and passing `pytest` suite |
| Final Deployment & Demo Video | 🟡 In Progress | Hugging Face Space deployment, 5-min demo video (`docs/DEMO_VIDEO_SCRIPT.md`), and GitHub Pages activation remaining |

## 1. Dataset Progress
Both subsets are extracted from **OpenStreetView-5M (`osv5m/osv5m`, CC-BY-SA-4.0)** with strict creator caps (≤5% per creator in train, ≤10% in test), sequence caps (≤5 train, ≤3 test), creator-grouped `StratifiedGroupKFold` train/val splits (zero creator or sequence overlap), and untouched official test splits.

### A. Primary 5-Country Subset (Matches `proposal.md`)
- **Total images:** **6,500** (`4,027` train / `973` creator-grouped val / `1,500` official test)
- **Classes (5):** Philippines (`PH`: 742/258/300), Indonesia (`ID`: 857/143/300), Japan (`JP`: 774/226/300), Brazil (`BR`: 821/179/300), Norway (`NO`: 833/167/300).

### B. Extended 10-Country World Edition (6 Continents)
- **Total images:** **10,000** (`6,346` train / `1,654` creator-grouped val / `2,000` official test) + **250** held-out official test images (`25/class`) for the web app demo pool.
- **Classes (10):**
  - **Southeast Asia (hard tropical trio):** Philippines (`PH`: 573/227/200), Indonesia (`ID`: 621/179/200), Thailand (`TH`: 593/207/200)
  - **East Asia:** Japan (`JP`: 683/117/200)
  - **South America:** Brazil (`BR`: 642/158/200)
  - **Europe:** Norway (`NO`: 719/81/200), France (`FR`: 588/212/200)
  - **North America:** United States (`US`: 606/194/200)
  - **Oceania:** Australia (`AU`: 632/168/200)
  - **Africa:** South Africa (`ZA`: 689/111/200)
- **Preprocessing applied (shared across both studies and the web app):** `CLIPImageProcessor` (`224×224`, CLIP mean/std) for validation, test, and inference; `RandomResizedCrop(224, scale=(0.6, 1.0))` + mild `ColorJitter(0.2, 0.2, 0.1)` for training. **Horizontal flips were intentionally excluded** to preserve driving side and readable signage.

**Sample data preview:**
![Dataset Sample](figures/sample_grid.png)

## 2. Training Progress

**Training Curves (5-Country Primary Study) & 10-Country Confusion Matrix**
![Training and Validation Curves](figures/training_curves.png)
![10-Country Confusion Matrix](figures/confusion_10countries.png)

**Validation & Official Test Metrics (Seed 42 — Both 5-Country & 10-Country Studies):**
| Experiment / Model | Best Epoch | Val Macro-F1 | Official Test Acc | Official Test Macro-F1 | Top-2 Acc | Top-3 Acc | McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5-Country Frozen Baseline (`k=0`, `n=1,500`) | 8 | 0.8595 | 0.7933 | 0.7866 | 0.9333 | 0.9807 | — |
| **5-Country Fine-Tuned (`k=1`, selected)** | **5** | **0.8694** | **0.8040** | **0.8007** | **0.9447** | **0.9793** | `0.1293` |
| 5-Country Fine-Tuned (`k=2`, not selected) | 4 | 0.8693 | — | — | — | — | — |
| 10-Country Frozen Baseline (`k=0`, `n=2,000`) | 6 | 0.7288 | 0.7065 | 0.7027 | 0.8615 | 0.9255 | — |
| 10-Country Fine-Tuned (`k=1`, not selected) | 9 | 0.7364 | — | — | — | — | — |
| **10-Country Fine-Tuned (`k=2`, selected)** | **9** | **0.7534** | **0.7360** | **0.7342** | **0.8830** | **0.9440** | **`0.000186`** |

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| 259 GB OSV-5M stored as whole `.zip` archives | ✅ Fixed | Probed archive layout and streamed only needed archives one at a time, deleting each zip immediately after extracting target IDs |
| 95.8%–100.0% photographer (`creator_id`) overlap between official train & test | ✅ Mitigated | Grouped validation strictly by `creator_id` and capped per-creator contribution (≤5% train, ≤10% test) and per-sequence count (≤5 train, ≤3 test) |
| `transformers 5.24.1` flattened `CLIPVisionModel` attribute hierarchy (`AttributeError: 'CLIPVisionModel' object has no attribute 'vision_model'`) | ✅ Fixed | Updated `configure_trainable_layers` to use `getattr(self.vision_model, "vision_model", self.vision_model)` for 4.x/5.x compatibility |
| High confusion between visually similar tropical pair (Philippines ↔ Indonesia) | ✅ Analyzed | 133 of 294 5-country errors (45.2%) were PH↔ID swaps; partial fine-tuning (`k=1`) lifted Indonesia recall from `52.33%` to `63.67%` (+11.34 pp) and Top-2 accuracy to `94.47%` |
| 5-country fine-tuning gain (`+1.07 pp`) was not statistically significant (`p = 0.1293`) because frozen CLIP was already strong on 5 classes | ✅ Investigated | Scaled to **10 harder global countries across 6 continents** (`n=2,000` test), where unfreezing 2 blocks (`k=2`) achieved a **statistically significant +2.95 pp accuracy / +3.15 pp macro-F1 gain (`p = 0.000186`)** |

## 4. Next Steps (Before Final Submission)
- [x] Complete 5-country primary study and 10-country World Edition scaling experiment (extraction, training, official test evaluation, error analysis)
- [x] Sync all notebooks, results, figures, split manifests, and the 10-country Gradio app into `final-project/`
- [x] Complete `README.md`, `progress.md`, `results/experiment_log.md`, and `docs/DEMO_VIDEO_SCRIPT.md`
- [ ] Deploy `models/geocoach-clip-b32-10c/` and `app/` to Hugging Face Hub & Spaces
- [ ] Record ~5-minute demo video, update `presentation-link.md`, enable GitHub Pages, and push final commit
