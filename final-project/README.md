# GeoGuessr Coach: Country-Level Street-View Image Geolocation Using a Fine-Tuned CLIP Vision Transformer
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Juhanara Saluta, 2023-0167  
**Semester:** AY 2026–2027 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange)](https://pytorch.org) [![Gradio](https://img.shields.io/badge/UI-Gradio-teal)](https://gradio.app) [![License: CC BY-SA 4.0](https://img.shields.io/badge/Data-CC%20BY--SA%204.0-lightgrey)](https://creativecommons.org/licenses/by-sa/4.0/)

## Abstract
Country-level visual geolocation from street-view imagery requires integrating distributed visual cues—road markings, traffic signs, scripts, driving side, vegetation, and architecture—across geographically diverse scenes. This project investigates partial fine-tuning of a pretrained `CLIP ViT-B/32` image encoder (`openai/clip-vit-base-patch32`) on a balanced, leakage-controlled subset of **OpenStreetView-5M (OSV-5M)** covering five countries: **Philippines (`PH`), Indonesia (`ID`), Japan (`JP`), Brazil (`BR`), and Norway (`NO`)** (`4,027` training, `973` creator-grouped validation, and `1,500` official unseen test images). Under identical preprocessing, non-flipping augmentations, and early-stopping criteria, we compare a frozen-encoder baseline (classification head only) against partial fine-tuning of the last 1–2 transformer blocks. Selected strictly on validation macro-F1 (`0.8694` vs. `0.8595` baseline), the 1-block fine-tuned model achieved **80.40% test accuracy** (`95% CI [78.47%, 82.40%]`), **0.8007 macro-F1**, **94.47% top-2 accuracy**, and **97.93% top-3 accuracy** on the unseen official test set, exceeding both the provisional 0.70 working targets and the frozen baseline (**79.33% accuracy**, **0.7866 macro-F1**), with the largest gain on Indonesia recall (+11.34 percentage points). Error analysis shows that 45.2% of all misclassifications occur between the visually similar tropical pair (Philippines ↔ Indonesia). The trained model runs in 166.23 ms median on CPU and powers **GeoGuessr Coach**, an interactive Human-vs.-AI Gradio web application.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [AI-Use Declaration](#ai-use-declaration)
- [References](#references)
- [GitHub Pages](#github-pages)

## Introduction
### Problem Statement
Determining where a street-level photograph was captured from visual content alone is a recognized computer vision problem with applications in journalism verification, digital forensics, and cultural/geographic analysis [1]. Unlike standard object classification, geolocation relies on weak, indirect cues spread across the scene (road lines, signage, scripts, driving side, architecture, and vegetation) and is complicated by visually similar neighboring countries and uneven crowd-sourced coverage. Including the **Philippines** alongside **Indonesia** provides local relevance and tests how well a vision transformer distinguishes two climatically similar tropical Southeast Asian countries.

### Objectives
- Prepare a balanced, leakage-controlled 5-country subset of OpenStreetView-5M (`PH`, `ID`, `JP`, `BR`, `NO`) preserving the official train/test separation and grouping validation by photographer (`creator_id`).
- Compare a frozen `CLIP ViT-B/32` vision encoder baseline against partial fine-tuning of the last 1–2 transformer blocks under identical data, augmentation, and selection protocols.
- Evaluate both models once on the official test set using accuracy, macro-precision, macro-recall, macro-F1, top-2/top-3 accuracy, confusion matrices, per-country F1, bootstrap 95% confidence intervals, McNemar's test, and GPU/CPU inference latency.
- Scale the evaluation to a **10-country World Edition** (`PH, ID, TH, JP, BR, NO, FR, US, AU, ZA`) across 6 continents and deliver **GeoGuessr Coach**, a lightweight Human-vs.-AI web application powered by the fine-tuned model.

## Related Work
- **OpenStreetView-5M (OSV-5M) [1]:** Introduces a 5.1M crowd-sourced Mapillary street-view benchmark with ≥1 km spatial and sequence-level train/test separation, demonstrating that CLIP-pretrained vision encoders outperform ImageNet-pretrained ResNet-50 and DINOv2 on global geolocation and that unfreezing the final ViT block improves over a frozen encoder.
- **CLIP [2] & Vision Transformers [3]:** Contrastive language-image pretraining equips ViT-B/32 with broad semantic representations of scenes, scripts, and infrastructure that adapt effectively to downstream classification via partial fine-tuning.
- **Project Focus:** Rather than global 225-country coordinate regression, this project conducts a controlled 5-country study with explicit photographer-overlap auditing, creator-grouped validation, paired statistical comparison, and a Human-vs.-AI coaching interface.

## Methodology
### Dataset
- **Source:** OpenStreetView-5M (`osv5m/osv5m`, CC-BY-SA-4.0) [1]. Full metadata audit verified `4,894,684` training rows and `210,122` official test rows with `0` missing country codes and `0` duplicate image IDs.
- **Classes (5):** Philippines (`PH`), Indonesia (`ID`), Japan (`JP`), Brazil (`BR`), Norway (`NO`).
- **Leakage Control & Photographer Caps:** Metadata auditing revealed `95.8%–100.0%` photographer (`creator_id`) overlap between the official train and test splits (PH `97.7%`, ID `97.0%`, JP `100.0%`, BR `95.8%`, NO `98.4%`). To mitigate camera/vehicle shortcut learning, we capped each creator to ≤5% of a training class (max 50 images) and ≤10% of a test class (max 30 images), capped images per sequence (≤5 train, ≤3 test), and split train/val (~80/20 via `StratifiedGroupKFold`) **grouped by `creator_id`** (which also guarantees zero sequence overlap).
- **Final Subset Counts (`data/splits/`):**

| Country | Code | Train | Val (creator-grouped) | Official Test | Demo Pool (from test) |
|---|---|---:|---:|---:|---:|
| Philippines | `PH` | 742 | 258 | 300 | 30 |
| Indonesia | `ID` | 857 | 143 | 300 | 30 |
| Japan | `JP` | 774 | 226 | 300 | 30 |
| Brazil | `BR` | 821 | 179 | 300 | 30 |
| Norway | `NO` | 833 | 167 | 300 | 30 |
| **Total** | | **4,027** | **973** | **1,500** | **150** |

![Dataset Split Distribution](figures/class_distribution.png)

![Sample Street-View Grid](figures/sample_grid.png)

- **Preprocessing & Augmentation:** Validation, test, and app inference share the exact `CLIPImageProcessor` (`224×224`, CLIP mean/std). Training adds `RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.75, 1.33))` and mild `ColorJitter(0.2, 0.2, 0.1)`. **Horizontal flips are intentionally disabled** so driving side and readable signage are never mirrored.

### Architecture
```mermaid
flowchart LR
    A["Street-View Image"] --> B["CLIPImageProcessor<br/>(224x224, CLIP norm;<br/>no horizontal flip)"]
    B --> C["CLIP ViT-B/32 Vision Encoder<br/>(Frozen k=0 vs. last k blocks unfrozen)"]
    C --> D["768-dim pooler_output"]
    D --> E["Dropout(0.1) + Linear(768, 5)"]
    E --> F["Softmax -> Top-k Predictions"]
    F --> G["GeoGuessr Coach Gradio App"]
```

| Parameter | Value |
|-----------|-------|
| Backbone | `openai/clip-vit-base-patch32` (`CLIPVisionModel`, 87.5M params, 768-d `pooler_output`) |
| Classification Head | `Dropout(0.1) -> Linear(768, 5)` (3,845 params) |
| Batch Size | 32 |
| Optimizer & Schedule | AdamW (`weight_decay = 0.01`), `CosineAnnealingLR` |
| Learning Rates | Head `1e-3`; unfrozen encoder blocks + `post_layernorm` `1e-5` |
| Max Epochs & Early Stopping | 15 (baseline) / 10 (fine-tune), patience 3 on `val_macro_f1` |
| Random Seed | `42` (Python, NumPy, PyTorch, DataLoader generator & workers) |

### Training Code Excerpt
```python
class GeoCoachClassifier(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32", num_classes=5, dropout=0.1):
        super().__init__()
        self.vision_model = CLIPVisionModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.vision_model.config.hidden_size, num_classes)

    def forward(self, pixel_values):
        return self.classifier(self.dropout(self.vision_model(pixel_values=pixel_values).pooler_output))
```

## Experiments & Results
### Validation Model Selection (`n = 973` creator-grouped validation images)
| Run | Unfrozen Blocks (`k`) | Best Epoch | Train Macro-F1 | Val Accuracy | Val Macro-F1 | Peak GPU | Avg Sec/Epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_frozen_seed42` | 0 | 8 | 0.8879 | 0.8623 | 0.8595 | — | 74.83 |
| **`finetune_k1_seed42` (Selected)** | **1** | **5** | **0.9086** | **0.8715** | **0.8694** | **0.92 GB** | **33.63** |
| `finetune_k2_seed42` | 2 | 4 | 0.9417 | 0.8726 | 0.8693 | 1.03 GB | 34.49 |

![Training and Validation Curves](figures/training_curves.png)

### Official Test Set Results (`n = 1,500` unseen images; evaluated once)
*(Provisional targets from `proposal.md` are shown separately from measured results; chance accuracy for 5 balanced classes is `0.2000`.)*

| Model | Test Accuracy [95% CI] | Macro-Precision | Macro-Recall | Macro-F1 [95% CI] | Top-2 Acc | Top-3 Acc | GPU / CPU Latency (median) |
|---|---|---:|---:|---|---:|---:|---:|
| *Provisional Target (Proposal)* | *≥0.7000* | — | — | *≥0.7000* | — | — | — |
| Frozen CLIP ViT-B/32 Baseline (`k=0`) | 0.7933 `[0.7733, 0.8140]` | 0.7939 | 0.7933 | 0.7866 `[0.7671, 0.8066]` | 0.9333 | 0.9807 | — |
| **Fine-Tuned CLIP ViT-B/32 (`k=1`)** | **0.8040 `[0.7847, 0.8240]`** | **0.8001** | **0.8040** | **0.8007 `[0.7813, 0.8201]`** | **0.9447** | **0.9793** | **6.09 ms / 166.23 ms** |

- **Provisional Targets Met:** Yes — fine-tuned test accuracy (`0.8040 ≥ 0.70`), macro-F1 (`0.8007 ≥ 0.70`), and fine-tuned > frozen baseline (`+1.07 pp` accuracy, `+1.41 pp` macro-F1, `+1.14 pp` top-2 accuracy).
- **Paired McNemar's Test:** Baseline-only correct = `41`, Fine-tuned-only correct = `57`, exact `p = 0.1293`. While the fine-tuned model improves overall macro-F1 and substantially improves Indonesia recall, the overall paired accuracy difference across `n = 1,500` does not reach `p < 0.05`.

### Per-Country Test Performance (`n = 300` per country)
| Country | Baseline Precision | Baseline Recall | Baseline F1 | Fine-Tuned Precision | Fine-Tuned Recall | Fine-Tuned F1 | Δ F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Philippines (`PH`) | 0.6489 | 0.6900 | 0.6688 | 0.6735 | 0.6600 | 0.6667 | -0.0021 |
| Indonesia (`ID`) | 0.7929 | 0.5233 | 0.6305 | 0.7346 | **0.6367** | **0.6821** | **+0.0516** |
| Japan (`JP`) | 0.8494 | 0.8833 | 0.8660 | 0.8805 | 0.8600 | **0.8702** | +0.0042 |
| Brazil (`BR`) | 0.7790 | 0.9167 | 0.8423 | 0.8221 | 0.8933 | **0.8562** | +0.0139 |
| Norway (`NO`) | 0.8994 | 0.9533 | 0.9256 | 0.8899 | **0.9700** | **0.9282** | +0.0026 |

![Per-Country F1 Comparison](figures/per_class_f1.png)

![Confusion Matrix — Fine-Tuned Model](figures/confusion_finetuned.png)

![Highest-Confidence Misclassifications](figures/errors_gallery.png)

### Scaling Extension: 10-Country World Edition (`final-project-10countries/`)
To test whether partial fine-tuning becomes even more impactful as geographic classification difficulty increases, we ran a controlled 10-country scaling experiment across **6 continents** (`PH, ID, TH, JP, BR, NO, FR, US, AU, ZA`; `6,346` train / `1,654` creator-grouped val / `2,000` unseen official test images; chance = `10.0%`):

| Model (10 Countries, `n = 2,000`) | Val Macro-F1 | Test Accuracy | Macro-Precision | Macro-Recall | Test Macro-F1 | Top-2 Acc | Top-3 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen CLIP ViT-B/32 Baseline (`k=0`) | 0.7288 | 0.7065 | 0.7215 | 0.7065 | 0.7027 | 0.8615 | 0.9255 |
| Fine-Tuned (`k=1`, not selected) | 0.7364 | — | — | — | — | — | — |
| **Fine-Tuned CLIP ViT-B/32 (`k=2`, selected)** | **0.7534** | **0.7360** | **0.7409** | **0.7360** | **0.7342** | **0.8830** | **0.9440** |

- **Statistically Significant Gain:** Exact McNemar's test yields **`p = 0.000186` (`p < 0.001`)**, demonstrating a significant **+2.95 pp accuracy (+3.15 pp macro-F1)** improvement over the frozen baseline (**7.36× above chance**). While frozen CLIP features already perform strongly on 5 countries (`79.33% → 80.40%`), scaling to 10 harder global classes shows a clear, statistically significant advantage from unfreezing the last two transformer blocks (`k=2`).

![10-Country Fine-Tuned Confusion Matrix](figures/confusion_10countries.png)

### Interactive Demo & Presentation
- **Presentation Slides & Recorded Demo Video (Google Drive):** https://drive.google.com/drive/folders/1-2nwnmrTvMnXS-8RA_fG3xEDYkaHIQpL?usp=drive_link *(also in [presentation/README.md](presentation/README.md))*
- **One-Click Cloud Demo (Google Colab + Gradio `share=True`):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/00hanas/saluta-csc173-repository/blob/master/final-project/notebooks/04_launch_demo.ipynb) *(downloads `00hanas/geoguessr-coach-clip-b32-10c` automatically and opens a live public Gradio link)*
- **Model Weights (Hugging Face Hub):** https://huggingface.co/00hanas/geoguessr-coach-clip-b32-10c *(349.88 MB `safetensors`, 10-Country World Edition)*
- **Local Web App:** `python app/app.py` (250 unseen official test images, 4 game modes, 50/50 lifeline, GeoCoach Field Tips, photo upload mode, Soft-Clay Light/Dark themes). *(Note: Hugging Face Gradio Spaces now require a paid PRO subscription (`402 Payment Required`), so we use free Hugging Face Hub model hosting + one-click Colab Gradio + local deployment.)*

## Discussion
- **Strong Pretrained Foundation + Targeted Fine-Tuning Gain:** Frozen CLIP ViT-B/32 features already reach `79.33%` test accuracy (`0.7866` macro-F1), confirming CLIP's strong out-of-the-box scene and script representations. Unfreezing just the last transformer block (`k=1`) improved F1 on 4 of 5 countries and most notably resolved the baseline's severe under-recall on **Indonesia** (lifting ID recall from `52.33%` to `63.67%`, cutting `ID → PH` errors from `95` to `76` and `ID → BR` from `42` to `28`). Unfreezing two blocks (`k=2`) overfit faster (`0.9417` train F1 vs. `0.8693` val F1), validating the choice of `k=1`.
- **Expected Tropical Confusion (Philippines ↔ Indonesia):** Of the `294` total errors made by the fine-tuned model, **`133` (`45.2%`) are PH↔ID swaps** (`ID → PH: 76`, `PH → ID: 57`), followed by tropical-vegetation confusions with Brazil (`ID → BR: 28`, `PH → BR: 24`) and mountainous/temperate `JP → NO` (`22`). By contrast, **Norway** reached `97.0%` recall (`291/300`) with zero confusions against PH, ID, or BR. The high **Top-2 accuracy (`94.47%`)** confirms that when the model misses a tropical image on Top-1, the true country is almost always its second-ranked prediction.
- **Validation-to-Test Gap (~6.9 pp):** Validation macro-F1 (`0.8694`) was higher than official test macro-F1 (`0.8007`). This reflects the stricter spatial separation (≥1 km) and different geographic distribution of OSV-5M's official test split, underscoring why reporting official test scores (never validation scores) is essential.
- **Limitations:** (1) Closed-set 5-country classifier; (2) center-cropping to `224×224` discards peripheral roadside cues (signs, curbs) on wide street-view photos; (3) single-seed (`42`) evaluation due to compute/time constraints; (4) `p = 0.1293` on McNemar's test indicates that larger test sets or multi-seed runs would be needed to establish statistical significance of the +1.07 pp overall accuracy gain.

## Ethical Considerations
- **Geographic & Contributor Bias:** Crowd-sourced Mapillary imagery unevenly covers urban corridors and active contributors; findings apply strictly to these five countries and the OSV-5M distribution.
- **Privacy & Misuse:** Mapillary applies automated face and license-plate blurring, and photos uploaded to the Gradio app are processed in memory only without logging. Because visual geolocation models can be misused for non-consensual tracking or surveillance, restricting predictions to coarse country-level classes mitigates individual-location risk.
- **Licensing & Attribution:** Street-view images originate from OpenStreetView-5M [1] (**Mapillary contributors**, licensed under **CC BY-SA 4.0**). Base CLIP weights are MIT-licensed (OpenAI).

## Conclusion
This project built an end-to-end, leakage-controlled country geolocation pipeline and interactive Human-vs.-AI web application (**GeoGuessr Coach**) using a partially fine-tuned `CLIP ViT-B/32` vision encoder. On `1,500` unseen official OSV-5M test images, unfreezing the final transformer block (`k=1`) achieved **80.40% accuracy**, **0.8007 macro-F1**, and **94.47% top-2 accuracy** at **166.23 ms** median CPU latency. Future directions include: (1) aspect-ratio-preserving or multi-crop inference to retain roadside signage cues, (2) multi-seed training with higher-resolution encoders (`ViT-L/14`), and (3) expanding to more Southeast Asian countries with visual explanation overlays.

## Installation
```powershell
git clone https://github.com/00hanas/saluta-csc173-repository.git
cd saluta-csc173-repository/final-project

# Run the GeoGuessr Coach web app locally
cd app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
- **Model Weights (`349.88 MB`):** Hosted on Hugging Face Hub at https://huggingface.co/00hanas/geoguessr-coach-clip-b32-10c (see [models/README.md](models/README.md) for SHA-256 checksums), or set `$env:MODEL_SOURCE = "00hanas/geoguessr-coach-clip-b32-10c"`.
- **Reproducing Training:** Run [01_data_preparation_outputs.ipynb](notebooks/01_data_preparation_outputs.ipynb), [02_training_outputs.ipynb](notebooks/02_training_outputs.ipynb), and [03_evaluation_outputs.ipynb](notebooks/03_evaluation_outputs.ipynb) in Google Colab (T4 GPU) with dependencies in [requirements.txt](requirements.txt).

## AI-Use Declaration
In accordance with CSC173 academic integrity policies, generative-AI assistance was used for project auditing, structuring the modular Colab notebooks, debugging `transformers 5.x` compatibility, scaffolding the Gradio web application and unit tests, and drafting documentation structure. All experimental design decisions, dataset auditing, Colab execution, model training, evaluation verification, and final technical analysis are verified and owned by the student.

## References
[1] Astruc, G., Dufour, N., Siglidis, I., Aronssohn, C., Bouia, N., Fu, S., Loiseau, R., Nguyen, V. N., Raude, C., Vincent, E., Xu, L., Zhou, H., & Landrieu, L. (2024). *OpenStreetView-5M: The Many Roads to Global Visual Geolocation.* CVPR 2024. https://arxiv.org/abs/2404.18873  
[2] Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021. https://arxiv.org/abs/2103.00020  
[3] Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. https://arxiv.org/abs/2010.11929  
[4] Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning.* MIT Press.

## GitHub Pages
View this project site: https://00hanas.github.io/saluta-csc173-repository/final-project/
