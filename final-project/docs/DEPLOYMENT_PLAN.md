# Deployment Plan — GeoGuessr Coach

> [!NOTE]
> This is a plan. Nothing will be published until you approve it. Hosting limits below reflect the providers' documented free tiers as I understand them; re-check them on the provider pages at deployment time.

## 1. Two separate deliverables

| | Interactive app | Project documentation site |
|---|---|---|
| What | Human-vs-AI game with live model inference | Rendered `final-project/README.md` (report, figures, links) |
| Needs Python? | **Yes** (PyTorch + Transformers) | No (static Markdown → HTML) |
| Host | **Hugging Face Spaces** (primary) | **GitHub Pages** |
| URL (expected) | `https://huggingface.co/spaces/<hf-user>/geoguessr-coach` | `https://00hanas.github.io/saluta-csc173-repository/final-project/` |

GitHub Pages only serves static files and **cannot run the model**. The README links to the Space and can optionally embed it in an `<iframe>`.

---

## 2. Technology stack recommendation

| Option | Fit | Verdict |
|---|---|---|
| **Gradio (`gr.Blocks`) + custom CSS** | Python-native; first-class on HF Spaces; `gr.State` handles per-user game state; built-in image, upload, and label components; theming and CSS allow a custom look | ✅ **Recommended** |
| Streamlit | Re-runs the whole script on every click, so multi-step game state is clumsier; Spaces support it but it isn't the default | ⚠️ Workable, more friction |
| FastAPI + custom HTML/JS | Most visual freedom, but needs an API, a frontend, CORS, and a Docker Space | ❌ Over-engineering for this scope |
| Jupyter widgets (proposal) | Fine inside the notebook, not deployable as a public app | Keep only as an optional in-notebook demo |

**Why Gradio:** the least code for a working, hostable demo; it reuses the training code's Python preprocessing directly (so preprocessing stays consistent); it is free to host; and the proposal already names Gradio as its extension path.

---

## 3. Application architecture

```mermaid
flowchart LR
  U["Browser"] -->|"guess / clicks"| G["Gradio Blocks UI (app.py)"]
  G --> S["Game state (gr.State, game.py)"]
  G --> I["inference.py: GeoCoachClassifier"]
  I -->|"first start only"| H["HF Hub model repo: model.safetensors + config.json + preprocessor_config.json"]
  G --> P["image_pool/ + pool.csv (held-out official test images)"]
  G --> R["results/*.json (measured metrics for About tab)"]
```

**Game flow**

```mermaid
stateDiagram-v2
  [*] --> Landing
  Landing --> Round: Start
  Round --> Reveal: Submit guess
  Reveal --> Round: Next (rounds left)
  Reveal --> Summary: Last round
  Summary --> Round: Play again
```

**Key design decisions**
- **Image pool:** ~30–40 images per class sampled from the **official test** images (never used in training or model selection), recorded in `data/splits/demo_pool.csv`. Images are resized to ~512 px height (~60–100 KB each), giving about **10–20 MB** total. Files are renamed to opaque hashes so that neither the filename nor the URL leaks the country.
- **Hidden predictions:** inference runs on the server at reveal time, and the result is never sent to the client before submit. Optionally, precompute pool predictions at startup to make reveals instant; they would still be held server-side.
- **Scoring:** +1 for a correct top-1 guess (Human and AI scored the same way); 5 rounds per game; ties allowed. **[O]** Show "AI top-3 contained the answer" as an extra stat.
- **Classes and flags:** the class list is read from the model's `config.json`; flags are bundled SVGs in `assets/flags/` (public-domain national flags).
- **About tab:** metrics are loaded from the committed `results/metrics_*.json`, so the UI can never show numbers that differ from the report.
- **Upload mode [O]:** max ~10 MB; EXIF-transpose; RGB conversion; top-3 output with an out-of-distribution disclaimer.
- **Error handling:** if the model download fails, show a friendly error and a retry button; a corrupt pool image is skipped and logged; all exceptions are caught at the UI boundary.

---

## 4. Model weights handling

| Item | Plan |
|---|---|
| Size | CLIP ViT-B/32 vision tower ≈ 88 M params ≈ **~350 MB fp32** (~175 MB fp16). The head is negligible. |
| GitHub | **Not stored.** Over the 100 MB hard limit, and already ignored by `*.safetensors` / `*.pt`. |
| Primary storage | HF Hub **model repo** `<hf-user>/geoguessr-coach-clip-b32` (public, free): `model.safetensors`, `config.json` (classes, k unfrozen, base model, seed), `preprocessor_config.json`, `README.md` (model card: data, metrics, limitations, license) |
| Loading | `huggingface_hub.snapshot_download(repo_id, revision=<pinned commit>)` at startup; cached on the Space's disk |
| Precision | Ship fp32 by default (simplest, exact match with the notebook). fp16 or int8 only if the size or speed is a problem **and** the accuracy change has been measured. |
| Integrity | Record a SHA-256 in `models/README.md`; pin the HF `revision` in `app.py`. |
| Licensing | The base CLIP weights are MIT-licensed (OpenAI); the fine-tuned weights derive from CC-BY-SA data, so state this in the model card. |

---

## 5. Hosting evaluation

| Option | Cost | CPU/RAM | Suitability | Role |
|---|---|---|---|---|
| **HF Spaces — CPU basic** | Free | 2 vCPU, 16 GB RAM | Native Gradio; HF Hub weights next door; ViT-B/32 inference on CPU is expected to take tens to a few hundred ms per image (**to be measured**); sleeps when idle, so the first visit has a cold start | ✅ **Primary** |
| Local Gradio (Windows) + Colab `share=True` link | Free | Laptop / Colab | Always available for live demos; the share link expires after ~72 h | ✅ **Fallback** |
| Recorded demo video | Free | — | Required anyway; protects the presentation if hosting fails | ✅ Safety net |
| Streamlit Community Cloud | Free | Small RAM limits | PyTorch + CLIP is tight; would need a rewrite to Streamlit | ❌ |
| Render / Railway free tiers | Free/limited | ~512 MB RAM typical | Too little memory for torch + a 350 MB model | ❌ |
| GitHub Pages | Free | Static only | Cannot run Python | Docs only |

**Recommendation:** primary = HF Spaces (Gradio SDK, CPU basic). Fallback = local or Colab-shared Gradio plus the recorded video.

### Constraints checklist
- **CPU latency:** measured in Phase 6/8. `torch.set_num_threads(2)` on Spaces; the model is loaded once per process.
- **Cold start:** installing deps plus downloading ~350 MB of weights. Documented in the README ("first load can take a minute").
- **Dependencies:** use the CPU-only torch wheel to keep the build small; pin `transformers==5.24.1` (training version) and versions of torch, gradio, and pillow that are compatible with it. Set `python_version` in the Space YAML to a version Spaces supports (verify; the weights don't depend on the Python version).
- **Storage:** the pool images (~20 MB) live in the Space repo; larger binaries go through the HF Hub (Git LFS/Xet handled by `huggingface_hub`).
- **Dataset license:** CC-BY-SA-4.0. The Space README and the About tab credit "OpenStreetView-5M (Astruc et al., 2024), images by Mapillary contributors, CC BY-SA 4.0" and list the pool image ids. Share-alike applies to the redistributed images.
- **Privacy:** Mapillary blurs faces and license plates. Do not add any user-upload logging; uploaded images are processed in memory only.

---

## 6. Configuration files (to be created in Phase 9/10)

**`app/README.md` (Space card header)**
```yaml
---
title: GeoGuessr Coach
emoji: 🧭
colorFrom: teal
colorTo: orange
sdk: gradio
sdk_version: "<pinned Gradio version>"
python_version: "<supported version, e.g. 3.12>"
app_file: app.py
pinned: false
license: cc-by-sa-4.0
models:
  - <hf-user>/geoguessr-coach-clip-b32
datasets:
  - osv5m/osv5m
---
```

**`app/requirements.txt` (runtime, CPU)**
```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==<pinned>
transformers==5.24.1
huggingface_hub==<pinned>
safetensors
gradio==<pinned>
pillow
numpy
pandas
```
Exact pins are filled in only after a successful local install (no guessed versions).

**Environment variables (Space settings, optional):** `MODEL_REPO`, `MODEL_REVISION`, `NUM_ROUNDS`. No secrets are needed for a public model repo.

---

## 7. Local testing procedure (Windows, PowerShell)

```powershell
cd "D:\BSCS\Fourth Year\CSC173\final-project\app"
python -m venv .venv                      # or reuse ..\..\geoguessr-coach\.venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Option A: weights already downloaded to ..\models\geocoach-clip-b32
$env:MODEL_SOURCE = "..\models\geocoach-clip-b32"
# Option B: pull from the Hub
# $env:MODEL_SOURCE = "<hf-user>/geoguessr-coach-clip-b32"
python -m pytest tests -q
python app.py                             # opens http://127.0.0.1:7860
```

## 8. Deployment procedure (after approval)

1. Create a free Hugging Face account and a **write** access token (kept out of the repo; `huggingface-cli login` stores it locally).
2. Upload the weights:
   ```powershell
   huggingface-cli upload <hf-user>/geoguessr-coach-clip-b32 ..\models\geocoach-clip-b32 . --repo-type model
   ```
3. Create the Space (SDK: Gradio, hardware: CPU basic, public).
4. Upload the app folder:
   ```powershell
   huggingface-cli upload <hf-user>/geoguessr-coach . . --repo-type space --exclude ".venv/*" "tests/*" "__pycache__/*"
   ```
5. Watch the build logs; fix any pin conflicts; run one full game in an incognito window; record the cold-start time and latency.
6. Pin the model `revision` in `app.py`, re-upload, and tag the GitHub commit (`v1.0-final`).
7. GitHub Pages: repo *Settings → Pages → Deploy from branch → master / (root)*. Check that `/final-project/` renders the README and that the Space link works.

## 9. Fallback procedure
- **Space build fails or is down:** `python app.py` locally, or in Colab `demo.launch(share=True)` (temporary public URL), plus the recorded video in `presentation-link.md`.
- **Space too slow:** precompute pool predictions at startup (identical outputs, faster reveals); consider fp16 weights after a measured check.
