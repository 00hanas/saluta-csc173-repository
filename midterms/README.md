# Mobile UI Screen Classification (ViT)

A Vision Transformer (`google/vit-base-patch16-224`) fine-tuned on the Enrico dataset to classify mobile app screenshots into 20 Android UI design-topic categories, served via a FastAPI backend and a React + Vite web application (**SCOPE**).

> **Note:** This system is a design-topic classifier, **not** a usability evaluator. Overall accuracy is approximately **50%**, so all predictions are presented with confidence scores and should be treated as suggestions.

---

## 1. Project Overview

Mobile application interfaces follow recurring structural patterns (such as login screens, lists, galleries, and settings pages). This project fine-tunes a pretrained Vision Transformer (`ViTForImageClassification`) on the Enrico dataset of Android UI screenshots and deploys the resulting model behind an interactive web interface. Users can upload a mobile screenshot, inspect the top-3 predicted design-topic categories with probability scores, and see an explicit uncertainty warning when top-1 confidence falls below 50%.

---

## 2. Problem Statement and Objectives

Automatically categorizing mobile UI screenshots by design topic is challenging due to high visual overlap across screen types (e.g., `settings` vs. `list`, `form` vs. `login`), severe class imbalance in available datasets, and loss of fine-grained text/widget detail when tall mobile screens are downscaled.

The project objectives (as defined in `notebooks/mobile_ui_screen_classification.ipynb`) are:

1. **Prepare and inspect the Enrico dataset**, including integrity checks, known-issue inspection, and application-level splitting to prevent app-level data leakage.
2. **Fine-tune a pretrained Vision Transformer** (`google/vit-base-patch16-224`) for 20-class UI screen classification.
3. **Evaluate classification performance** on a held-out test set using accuracy, weighted/macro precision, recall, F1-score, and confusion matrix analysis.
4. **Develop a demonstration application** consisting of a FastAPI inference service and a React frontend.

---

## 3. Dataset and Class Distribution

The model was trained on the **Enrico** dataset (`1,460` Android screenshots in `screenshots/*.jpg` paired with `design_topics.csv`), spanning **20 design-topic categories**. Integrity checks in the training notebook confirmed `1,460` matched images, `0` missing images, and `0` duplicate `screen_id` entries.

### Class Distribution (`N = 1,460`)

| Category | Screenshots | Unique App Groups |
| :--- | :---: | :---: |
| `list` | 265 | 245 |
| `tutorial` | 163 | 153 |
| `gallery` | 144 | 133 |
| `login` | 141 | 140 |
| `form` | 103 | 99 |
| `settings` | 90 | 90 |
| `menu` | 79 | 78 |
| `bare` | 76 | 74 |
| `modal` | 67 | 55 |
| `profile` | 63 | 62 |
| `news` | 59 | 54 |
| `other` | 52 | 50 |
| `terms` | 39 | 37 |
| `search` | 35 | 35 |
| `mediaplayer` | 32 | 29 |
| `editor` | 18 | 17 |
| `chat` | 11 | 11 |
| `maps` | 9 | 9 |
| `camera` | 8 | 8 |
| `calculator` | 6 | 6 |

### Metadata & Data Quality Notes

- **Class imbalance:** Counts range from `265` (`list`) down to `6` (`calculator`), a ~44.2:1 imbalance ratio.
- **Application metadata:** Out of `1,460` metadata JSON files, `1,164` were non-empty (covering `892` unique application titles) and `296` were empty (assigned unique `unknown_<screen_id>` group IDs).
- **Known dataset issues (`issues.csv`):** `81` flagged anomalies (`wireframe`: 39, `hierarchy`: 32, `screenshot`: 10; severity: `low`: 48, `medium`: 17, `high`: 16). All 1,460 records were retained during training.
- **Repository note:** The raw dataset (`data/`) is excluded via `.gitignore` and is not stored in this repository; training was performed in Google Colab using Google Drive storage.

---

## 4. Data Preprocessing

### Application-Level Dataset Splitting

To prevent screenshots from the same application from appearing in both training and evaluation splits, the notebook uses a two-stage `GroupShuffleSplit` (`random_state=42`) grouped by application title (or `unknown_<screen_id>` when metadata is absent):

1. Separate 20% of groups for testing (`318` samples).
2. Separate 12.5% of the remaining 80% for validation (`132` samples) and training (`1,010` samples).
3. Because three rare classes (`calculator`, `camera`, `chat`) were absent from the initial validation split, three single-screenshot application groups (`Skrill - Fast, secure online payments`, `WFMY Radar`, `Kik`) were moved from training to validation.

| Split | Samples | Share | Classes Present | App Overlap |
| :--- | :---: | :---: | :---: | :---: |
| **Training** | 1,007 | 69.0% | 20 / 20 | 0 |
| **Validation** | 135 | 9.2% | 20 / 20 | 0 |
| **Testing** | 318 | 21.8% | 20 / 20 | 0 |
| **Total** | **1,460** | **100%** | **20** | **0** |

### Image Preprocessing

Both training (`EnricoDataset`) and inference (`ml/classifier.py`) use `ViTImageProcessor` configured via `models/vit_enrico_best/preprocessor_config.json`:

- **Color space:** Convert input image to `RGB`.
- **Resize:** Direct resize to `224 × 224` (`resample: 2`, bilinear) without aspect-ratio padding.
- **Rescale:** Multiply pixel values by `1/255` (`0.00392156862745098`).
- **Normalize:** Channel-wise mean `[0.5, 0.5, 0.5]` and standard deviation `[0.5, 0.5, 0.5]`.
- **Data augmentation:** None applied.

---

## 5. Model Architecture

The classifier uses Hugging Face `ViTForImageClassification` initialized from `google/vit-base-patch16-224` (`models/vit_enrico_best/config.json`):

- **Input resolution & patching:** `224 × 224 × 3` images divided into `16 × 16` patches (`14 × 14 = 196` patch tokens plus `[CLS]` token).
- **Transformer backbone:** `12` hidden layers, `12` attention heads, `768` hidden size, `3072` intermediate MLP size, `gelu` activation, `1e-12` layer norm epsilon, `0.0` hidden and attention dropout.
- **Classification head:** Pretrained 1,000-class ImageNet head replaced with `Linear(in_features=768, out_features=20, bias=True)` (`ignore_mismatched_sizes=True`).
- **Parameter count:** `85,814,036` total parameters (all trainable).

---

## 6. Training Methodology and Hyperparameters

Training was executed in Google Colab on an **NVIDIA Tesla T4** GPU (`PyTorch 2.14.1+cu130`, `transformers 5.22.1`) using fp16 mixed precision (`torch.amp.GradScaler` + `torch.autocast`).

| Hyperparameter | Value |
| :--- | :--- |
| Base model | `google/vit-base-patch16-224` |
| Random seed | `42` |
| Epochs planned | `10` (total runtime ~9.5 min) |
| Batch size | `16` (63 train batches / 9 val batches per epoch) |
| Optimizer | `AdamW` (`lr = 3e-5`) |
| Weight decay | `0.01` (weights with `ndim > 1`), `0.0` (biases & 1D LayerNorm) |
| LR scheduler | Linear warmup (`10%` / 63 of 630 steps) + linear decay to `0` |
| Loss function | Unweighted `nn.CrossEntropyLoss()` |
| Gradient clipping | `1.0` (`MAX_GRAD_NORM`) |
| Checkpoint selection | Highest validation accuracy (ties broken by lower validation loss) |

A secondary experiment in the notebook (`6`, `10`, and `20` epochs) confirmed that validation accuracy plateaus around 47%–50% early in training while training accuracy climbs to `99.8%`–`100.0%`.

---

## 7. Evaluation Metrics and Actual Results

### Training & Validation Progression (10-Epoch Run)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Note |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 2.7374 | 0.1827 | 2.3481 | 0.3333 | saved best |
| 2 | 1.7928 | 0.4926 | 1.9319 | 0.4519 | saved best |
| **3** | **1.1115** | **0.7219** | **1.7827** | **0.5037** | **saved best** |
| 4 | 0.6497 | 0.8818 | 1.7386 | 0.4741 | — |
| 5 | 0.3379 | 0.9643 | 1.7012 | 0.4741 | — |
| 6 | 0.1733 | 0.9871 | 1.7451 | 0.4667 | — |
| 7 | 0.0908 | 0.9970 | 1.7485 | 0.4889 | — |
| 8 | 0.0572 | 0.9950 | 1.7684 | 0.4741 | — |
| 9 | 0.0376 | 0.9970 | 1.7809 | 0.4741 | — |
| 10 | 0.0309 | 0.9980 | 1.7827 | 0.4815 | — |

### Held-Out Test Set Results (`N = 318`, Epoch 3 Checkpoint)

From Section 7.1 of `notebooks/mobile_ui_screen_classification.ipynb`:

- **Test Accuracy:** `50.00%` (`0.5000`)
- **Weighted Precision:** `0.4912`
- **Weighted Recall:** `0.5000`
- **Weighted F1-Score:** `0.4358`
- **Macro Precision / Recall / F1:** `0.4254` / `0.3511` / `0.3295`
- **Baselines:** Random guessing (`5.00%`); majority-class baseline predicting `list` (`61/318 = 19.18%` on test).

> **Documentation note:** The notebook's final markdown summary (Cell 97) cites `49.7%` test accuracy and `0.43` weighted F1 from an earlier run, whereas the actual executed evaluation cell (Cell 78) outputs `0.5000` accuracy and `0.4358` weighted F1.

#### Per-Class Test Performance

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `bare` | 0.5000 | 0.6000 | 0.5455 | 15 |
| `calculator` | 0.0000 | 0.0000 | 0.0000 | 2 |
| `camera` | 1.0000 | 0.6667 | 0.8000 | 3 |
| `chat` | 0.0000 | 0.0000 | 0.0000 | 3 |
| `editor` | 0.0000 | 0.0000 | 0.0000 | 2 |
| `form` | 0.1429 | 0.0476 | 0.0714 | 21 |
| `gallery` | 0.6222 | 0.7778 | 0.6914 | 36 |
| `list` | 0.5263 | 0.8197 | 0.6410 | 61 |
| `login` | 0.3571 | 0.6667 | 0.4651 | 30 |
| `maps` | 0.0000 | 0.0000 | 0.0000 | 2 |
| `mediaplayer` | 1.0000 | 0.0909 | 0.1667 | 11 |
| `menu` | 0.8000 | 0.7059 | 0.7500 | 17 |
| `modal` | 1.0000 | 0.3636 | 0.5333 | 11 |
| `news` | 0.3333 | 0.6250 | 0.4348 | 8 |
| `other` | 0.0000 | 0.0000 | 0.0000 | 6 |
| `profile` | 1.0000 | 0.0526 | 0.1000 | 19 |
| `search` | 0.0000 | 0.0000 | 0.0000 | 10 |
| `settings` | 0.0000 | 0.0000 | 0.0000 | 22 |
| `terms` | 0.7500 | 1.0000 | 0.8571 | 6 |
| `tutorial` | 0.4762 | 0.6061 | 0.5333 | 33 |

### Sample External Inference

In Section 8.4 of the notebook, running `sample_images/Instagram iOS 1.png` through the reloaded checkpoint predicted `login` with `70.1%` confidence.

---

## 8. Application Features and Workflow

### Backend (`backend/main.py` & `ml/classifier.py`)

- **Startup model loading:** FastAPI `lifespan` calls `load_model()` once at server startup, loading `ViTForImageClassification` and `ViTImageProcessor` from `models/vit_enrico_best` onto CUDA if available, otherwise CPU.
- **`POST /predict`:**
  - Accepts a multipart file upload (`file`).
  - Rejects unsupported types (`image/png`, `image/jpeg`, `image/jpg`, `image/webp` or matching extensions) with `415`, empty files with `400`, files over `10 MB` with `413`, and unreadable/corrupted images with `415`/`400`.
  - Returns JSON: `{"predictions": [{"label": str, "probability": float}, ...]}` (top 3).
- **CORS:** Configured for `http://localhost:5173` and `http://127.0.0.1:5173`.

### Frontend (`frontend/` — SCOPE)

- **Shared state (`ImageContext.jsx`):** Stores the selected `File`, object URL preview (`URL.createObjectURL` with `URL.revokeObjectURL` cleanup), hover state, and scanning state in React context (never in the URL).
- **Landing page (`/`):**
  - Displays the hero title, description, and a drag-and-drop / click-to-browse prompt (`PNG, JPG, or WebP · up to 10 MB`).
  - Validates file type and `10 MB` limit client-side with an inline error message.
  - Shows the uploaded screenshot inside an animated `PhoneMockup` with **Analyze** (navigates to `/results`) and **Return** (clears file) actions. No network request is made on `/`.
- **Results page (`/results`):**
  - Redirects to `/` if opened without an image in context (e.g., on page refresh).
  - Calls `POST /predict` via `frontend/src/api.js` (`VITE_API_BASE_URL`, defaulting to `http://127.0.0.1:8000`).
  - Displays a loading state (`Analyzing screenshot…`), an error state with **Try again**, the top predicted category and confidence percentage, a low-confidence note if top confidence is `< 50%`, the remaining top-3 predictions, a footnote stating ~50% overall accuracy across 20 Android design categories, and an **Analyze Another** button that clears state and returns to `/`.
- **Navigation (`NavBar.jsx`):** Includes **How it works** and **About** modal dialogs.

---

## 9. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Model & Training** | Python, PyTorch (`2.14.1+cu130` in Colab), Hugging Face `transformers` (`5.22.1`), `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `Pillow`, `tqdm` |
| **Backend API** | Python (`3.14.7` local `.venv`), FastAPI, Uvicorn, `python-multipart`, PyTorch, Transformers, Pillow |
| **Frontend Web App** | React `19.3.1`, React Router DOM `7.18.5`, Vite `8.3.6`, `@vitejs/plugin-react`, `oxlint` |

---

## 10. Project Directory Structure

```text
mobile-ui-screen-classification/
├── AGENTS.md                          # Project rules and architecture constraints
├── .gitignore                         # Ignores models/, data/, __pycache__/, .venv/, node_modules/
├── requirements.txt                   # Python backend/ML dependencies
├── assets/
│   └── Phone_in_hand.png              # Mockup source asset
├── backend/
│   ├── __init__.py
│   └── main.py                        # FastAPI server and POST /predict endpoint
├── ml/
│   ├── __init__.py
│   └── classifier.py                  # Model loading and predict(PIL.Image, top_k)
├── models/
│   └── vit_enrico_best/               # Best checkpoint directory (Epoch 3)
│       ├── config.json                # Model architecture & 20-class label mappings
│       ├── preprocessor_config.json   # ViTImageProcessor normalization & resize config
│       └── training_info.json         # Training metadata & best validation metrics
│       └── (model.safetensors)        # Required for inference — NOT currently present locally
├── notebooks/
│   └── mobile_ui_screen_classification.ipynb  # Colab training, evaluation & analysis notebook
├── sample_images/
│   └── Instagram iOS 1.png            # Sample screenshot for testing
└── frontend/
    ├── .env                           # VITE_API_BASE_URL=http://127.0.0.1:8000
    ├── .oxlintrc.json                 # Linter configuration
    ├── index.html
    ├── package.json
    ├── package-lock.json
    ├── vite.config.js
    ├── public/                        # Static assets (phone-in-hand.png, sample.png, icons)
    └── src/
        ├── App.jsx                    # Router (/ and /results) and layout shell
        ├── ImageContext.jsx           # Shared file & object-URL preview state
        ├── api.js                     # POST /predict client
        ├── main.jsx
        ├── components/                # GradientBackground, NavBar, PhoneMockup
        └── pages/                     # Landing.jsx, Results.jsx
```

---

## 11. Installation and Setup

### Prerequisites

- Python 3.10+ (tested locally with Python 3.14.7)
- Node.js 18+ and npm
- The trained model weights file (`model.safetensors`, ~343 MB) placed in `models/vit_enrico_best/`

### 1. Backend Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ensure `models/vit_enrico_best/` contains all four checkpoint files:
`config.json`, `preprocessor_config.json`, `training_info.json`, and `model.safetensors`.

### 2. Frontend Setup

```bash
cd frontend
npm install
```

Verify `frontend/.env` points to the backend:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

---

## 12. Training and Application Usage

### Running the Application

1. **Start the FastAPI backend** (from the project root):

   ```bash
   source .venv/bin/activate
   uvicorn backend.main:app --reload --port 8000
   ```

2. **Start the Vite frontend** (in a separate terminal):

   ```bash
   cd frontend
   npm run dev
   ```

3. Open `http://localhost:5173` in a browser and upload a mobile screenshot (e.g., `sample_images/Instagram iOS 1.png`).

### Retraining (Google Colab)

Open `notebooks/mobile_ui_screen_classification.ipynb` in Google Colab with a T4 GPU runtime, mount Google Drive, and place the Enrico dataset under `/content/drive/MyDrive/UI_Classification/dataset/` (`design_topics.csv`, `issues.csv`, `screenshots/`, `metadata/`).

---

## 13. Limitations and Future Improvements

- **Severe class imbalance & sparse classes:** `calculator` (6), `camera` (8), `maps` (9), `chat` (11), and `editor` (18) have too few examples for reliable learning, resulting in `0.0000` F1 on several minority classes in testing.
- **Early overfitting:** Training accuracy reached `99.8%` by Epoch 10 while validation accuracy peaked at `50.37%` at Epoch 3.
- **Aspect-ratio distortion:** Non-isometric resizing of tall mobile screenshots (e.g., `1080 × 1920`) to `224 × 224` compresses vertical layout cues and blurs small UI text/icons.
- **Label noise & incomplete app metadata:** `81` screenshots have flagged anomalies in `issues.csv`, and `296` screenshots lacked app titles and were treated as independent apps during splitting.
- **Single-run evaluation without augmentation:** No data augmentation, class-weighted loss, or multi-seed cross-validation was used.

**Future Improvements:** Apply class-weighted or focal loss and targeted data augmentation; preserve aspect ratio via padding or higher-resolution/multi-crop inputs; incorporate multimodal features (OCR text or Android view-hierarchy metadata) to disambiguate visually similar text-heavy screens (`settings`, `list`, `form`, `login`).

---

## 14. References

1. Leiva, L. A., Hota, A., & Oulasvirta, A. (2020). *Enrico: A Dataset for Topic Modeling of Mobile UI Designs*. MobileHCI '20 Extended Abstracts.
2. Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021.
3. Google Research. *ViT Base Patch16 224 (`google/vit-base-patch16-224`)*. Hugging Face Model Hub.
4. Hugging Face `transformers`, PyTorch, FastAPI, React, and Vite documentation.
