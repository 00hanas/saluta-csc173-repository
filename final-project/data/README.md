# Dataset — OpenStreetView-5M (OSV-5M) Subset

Raw images and multi-gigabyte metadata CSVs are **not** stored in Git.

## Source & License
- **Dataset:** OpenStreetView-5M (`osv5m/osv5m`) — https://huggingface.co/datasets/osv5m/osv5m
- **Paper:** Astruc et al., *"OpenStreetView-5M: The Many Roads to Global Visual Geolocation,"* CVPR 2024 (https://arxiv.org/abs/2404.18873)
- **License:** CC-BY-SA-4.0 (images contributed by Mapillary contributors)

## Subset Specification (from `configs/experiment.json`)
- **Classes (5):** Philippines (`PH`), Indonesia (`ID`), Japan (`JP`), Brazil (`BR`), Norway (`NO`)
- **Train + Validation Pool:** 1,000 images per class from official `images/train/` archives, capped at ≤5% (50 images) per `creator_id` and ≤5 images per `sequence`, split ~80/20 into train/val **grouped by `creator_id`** (which also guarantees zero `sequence` overlap).
- **Official Test Subset:** 300 images per class from official `images/test/` archives (never used for training or model selection), capped at ≤10% (30 images) per `creator_id` and ≤3 images per `sequence`.
- **Demo Image Pool:** 30 images per class (150 total) sampled from official test images with opaque filenames for the GeoGuessr Coach game.

## How to Reproduce
1. Run `notebooks/01_data_preparation.ipynb` in Google Colab (with Google Drive mounted).
2. The notebook downloads `train.csv` and `test.csv` to temporary scratch storage, probes archive structure, downloads only the required zip archives one at a time, extracts only the 5 target countries, verifies image integrity with Pillow, builds the splits, and saves:
   - Resized images (256 px shortest side, JPEG quality 90) to Google Drive (`MyDrive/geoguessr-coach/data/processed/`)
   - Reproducible split manifests (`train.csv`, `val.csv`, `test.csv`, `demo_pool.csv`) to `data/splits/`
