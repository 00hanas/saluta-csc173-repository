---
license: cc-by-sa-4.0
base_model: openai/clip-vit-base-patch32
datasets:
  - osv5m/osv5m
tags:
  - image-classification
  - geolocation
  - clip
  - vit
  - geoguessr
---

# GeoGuessr Coach — Fine-Tuned CLIP ViT-B/32 (10-Country World Edition)

Fine-tuned `openai/clip-vit-base-patch32` vision encoder (last 2 transformer blocks + `post_layernorm` + `Dropout(0.1)` + `Linear(768, 10)`) trained on a balanced, creator-capped, creator-grouped subset of **OpenStreetView-5M (OSV-5M)** spanning 10 countries across 6 continents:

`PH` (Philippines), `ID` (Indonesia), `TH` (Thailand), `JP` (Japan), `BR` (Brazil), `NO` (Norway), `FR` (France), `US` (United States), `AU` (Australia), `ZA` (South Africa).

## Measured Official Test Performance (`n = 2,000`, Chance = 10.0%)
- **Test Accuracy:** `73.60%` (vs. `70.65%` frozen CLIP baseline; **+2.95 pp**, exact McNemar `p = 0.000186`)
- **Test Macro-F1:** `0.7342` (vs. `0.7027` baseline)
- **Top-2 Accuracy:** `88.30%` · **Top-3 Accuracy:** `94.40%`

## Links
- **One-Click Cloud Demo (Colab + Gradio):** https://colab.research.google.com/github/00hanas/saluta-csc173-repository/blob/master/final-project/notebooks/04_launch_demo.ipynb
- **Project Documentation & Code:** https://00hanas.github.io/saluta-csc173-repository/final-project/
- **Author:** Juhanara Saluta (CSC173 Intelligent Systems, MSU-IIT)

## License & Attribution
Base CLIP weights are MIT-licensed (OpenAI). Training images are from OpenStreetView-5M (Astruc et al., CVPR 2024; Mapillary contributors, **CC BY-SA 4.0**).
