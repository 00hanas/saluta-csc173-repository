# 5-Minute Demo & Video Presentation Flow — GeoGuessr Coach

**Target length:** 4:30 – 5:00 minutes  
**Student:** Juhanara Saluta, 2023-0167 (CSC173 Intelligent Systems, MSU-IIT)  

---

## Pre-Recording Checklist
- [ ] Open two browser tabs side-by-side:
  1. **Tab 1:** Your GitHub `final-project/README.md` (or GitHub Pages site) with all figures loaded.
  2. **Tab 2:** Live **GeoGuessr Coach (10-Country World Edition)** at `http://127.0.0.1:7860` (or your Hugging Face Space URL).
- [ ] Have 1 sample street photo ready on your desktop if you want to demo the **Test Your Own Photo** tab.
- [ ] Check microphone audio and screen resolution (`1080p` / full-screen browser).

---

## Timed Script & Screen Flow

### 0:00 – 0:40 | 1. Introduction & Problem Statement
- **Show:** `README.md` title & Problem Statement.
- **Say:**
  - Introduce yourself and the project: **GeoGuessr Coach — Country-Level Street-View Image Geolocation Using a Fine-Tuned CLIP Vision Transformer**.
  - Explain why street-view geolocation is harder than standard object classification: there is no single foreground object — the model must combine subtle, distributed cues like road markings, scripts, signage, driving side, vegetation, and architecture.
  - Highlight local relevance: including the **Philippines** alongside visually similar Southeast Asian neighbors (**Indonesia**, and **Thailand** in the 10-country edition) tests how well a Vision Transformer handles tropical scenes.

### 0:40 – 1:25 | 2. Dataset, Metadata Audit & Leakage Control
- **Show:** `figures/class_distribution.png` and `figures/sample_grid.png`.
- **Say:**
  - Dataset: **OpenStreetView-5M (OSV-5M)** (5.1M Mapillary images, 259 GB total, CC-BY-SA-4.0). Instead of downloading 259 GB, our notebook probes archives and streams only the needed `.zip` files one at a time.
  - **Key scientific audit finding:** Auditing all 4.89M train and 210k test rows revealed **95.8%–100.0% photographer (`creator_id`) overlap** between the official splits.
  - To prevent camera/vehicle shortcut learning, we capped images per creator (≤5% train, ≤10% test) and per sequence, grouped our validation split strictly by `creator_id`, kept the official test set completely untouched until final evaluation, and **intentionally disabled horizontal flip augmentation** so driving side and readable signage are never mirrored.

### 1:25 – 2:10 | 3. Model Architecture & Fair Comparison
- **Show:** Architecture diagram & `figures/training_curves.png`.
- **Say:**
  - Backbone: pretrained `openai/clip-vit-base-patch32` (`CLIPVisionModel`, 768-dim `pooler_output`) + `Dropout(0.1)` + linear classification head.
  - Controlled comparison under identical splits, preprocessing, and early stopping:
    1. **Frozen CLIP Baseline (`k=0`)** — head-only training (`lr = 1e-3`).
    2. **Partial Fine-Tuning (`k=1` and `k=2`)** — unfreezing the last 1 or 2 transformer blocks + `post_layernorm` (`lr = 1e-5`), selected strictly on **validation macro-F1**.

### 2:10 – 3:05 | 4. Experimental Results, Error Analysis & 10-Country Scaling
- **Show:** `figures/per_class_f1.png`, `figures/confusion_finetuned.png`, `figures/errors_gallery.png`, and `figures/confusion_10countries.png`.
- **Say:**
  - **Primary 5-Country Study (`PH, ID, JP, BR, NO`, `n = 1,500` official test):**
    - Fine-tuned `k=1` achieved **80.40% test accuracy** and **0.8007 macro-F1** (beating the 70% target and the frozen baseline's **79.33% / 0.7866**), with **94.47% top-2 accuracy** and **166 ms** median CPU latency.
    - Biggest gain: **Indonesia recall jumped +11.34 pp** (`52.33% → 63.67%`).
    - Error analysis: **45.2% of all errors (133/294)** were **Philippines ↔ Indonesia** swaps, while **Norway hit 97.0% recall** with zero tropical confusions.
  - **Scaling Extension — 10-Country World Edition (6 Continents, `n = 2,000` official test, chance = 10%):**
    - Fine-tuned `k=2` reached **73.60% accuracy** (`0.7342` macro-F1, `94.40%` top-3) vs. frozen baseline **70.65%** (`0.7027` macro-F1) — a **+2.95 pp** gain with **highly significant exact McNemar `p = 0.000186` (`p < 0.001`)**.
    - Takeaway: as geographic difficulty scales from 5 to 10 countries, partial fine-tuning yields a clearly significant advantage over frozen CLIP features.

### 3:05 – 4:25 | 5. Live Interactive Web App Demo
- **Show:** Switch to **GeoGuessr Coach (10-Country World Edition)** in the browser.
- **Walk through:**
  1. Show the landing screen (10 countries across 6 continents, 4 game modes) and briefly toggle **🌙 Dark Mode / ☀️ Light Mode**.
  2. Click **Start Expedition →** and play **2–3 live rounds**:
     - Point out that the image comes from the held-out official test pool with opaque filenames and that **AI predictions stay hidden** until you lock in your guess.
     - Use the **💡 50/50 Lifeline** on one round to narrow 10 countries down to 5.
     - Lock in your guess and show the single-screen reveal: **Actual Country, Your Guess vs. GeoCoach AI, Top-3 confidence bars, CPU inference time, and the GeoCoach Field Tip**.
  3. Finish (or show the **Back to Home** option) and quickly click **📷 Test Your Own Photo** (showing the 10 supported countries banner) and **📘 About & Limitations** (showing live measured metrics).

### 4:25 – 5:00 | 6. Limitations, Ethics & Conclusion
- **Show:** `README.md` Ethical Considerations & Conclusion (or the app's About tab).
- **Say:**
  - Be candid about limitations: closed-set classifier (5 or 10 trained countries only), `224×224` center-cropping can clip peripheral roadside signs, crowd-sourced Mapillary imagery favors urban roads, and single-seed training.
  - Responsible AI: Mapillary blurs faces/plates; uploaded photos are processed in memory and never stored; country-level granularity avoids fine-grained individual tracking/surveillance risks; full **CC-BY-SA-4.0** attribution to OpenStreetView-5M and Mapillary contributors.
  - Wrap up and thank the instructor/viewer.
