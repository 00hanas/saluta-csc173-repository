# Requirements Checklist — CSC173 Final Project

**Updated:** 2026-12-13 (after Colab training & official test evaluation)  
**Sources:** `jjmmontemayor/csc173-1s-2026` syllabus (§5.5, §6, §8) and `final-project/` templates.

Status legend: ✅ done · 🟡 in progress · ❌ pending

## A. Grading components (syllabus §5.5)

| Component | Weight | Required evidence | Our deliverable | Status |
|---|---:|---|---|---|
| Proposal | 10% | Problem, dataset, model plan, baseline, metrics, feasibility, risks | `proposal.md` | ✅ |
| Development | 10% | Working implementation, experiment log, preliminary results, documented progress | `progress.md`, `results/experiment_log.md`, `notebooks/*_outputs.ipynb` | ✅ |
| Documentation & Code | 15% | Reproducible repo, complete report, results, error analysis, limitations, citations, AI-use declaration | `README.md`, `requirements.txt`, `results/`, `figures/`, `data/splits/`, `app/` | ✅ |
| Presentation | 5% | Individual explanation, demonstration, findings, limitations, Q&A | Demo video, slides, `presentation-link.md`, live Space / local demo | ❌ |

## B. Required repository layout (syllabus §6)

| Required item | Path | Status |
|---|---|---|
| `final-project/README.md` | `README.md` | ✅ |
| `final-project/proposal.md` | `proposal.md` | ✅ |
| `final-project/progress.md` | `progress.md` | ✅ (ready for tonight's 9 PM submission) |
| `final-project/requirements.txt` | `requirements.txt` | ✅ |
| `final-project/notebooks/` | `notebooks/01_data_preparation_outputs.ipynb`, `02_training_outputs.ipynb`, `03_evaluation_outputs.ipynb` | ✅ |
| `final-project/results/` | `results/` (all CSVs, JSONs, training logs, `experiment_log.md`) | ✅ |
| `final-project/presentation-link.md` | `presentation-link.md` | 🟡 (fill links after recording video) |

## C. Scientific & proposal commitments

| Commitment | Measured Status |
|---|---|
| 5 countries incl. Philippines (`PH, ID, JP, BR, NO`) | ✅ Confirmed (`4,027 train / 973 val / 1,500 official test`) |
| Official train/test separation & creator-grouped validation | ✅ All leakage assertions passed in `01_data_preparation_outputs.ipynb` |
| Frozen baseline vs. partial fine-tuning (`k=1, 2`) | ✅ Baseline `0.7933` acc / `0.7866` F1 vs. Fine-tuned (`k=1`) `0.8040` acc / `0.8007` F1 |
| Provisional targets (≥0.70 acc & macro-F1, FT > baseline) | ✅ All 3 met (reported honestly alongside McNemar `p = 0.1293`) |
| Accuracy, macro-P/R/F1, top-2/3, confusion matrices, per-class, latency | ✅ All saved in `results/` and `figures/` |
| Interactive GeoGuessr-inspired web app | ✅ Implemented in `app/app.py` with 150-image held-out pool (`30/class`) |

## D. Final submission gate (tick all before final push)

- [x] `README.md` complete with measured results, figures, ethics, limitations, citations, AI-use declaration
- [x] `progress.md` and `results/experiment_log.md` complete with real numbers
- [x] Executed notebooks (`*_outputs.ipynb`) and split manifests (`data/splits/*.csv`) in repo
- [ ] Remove temporary Drive `.zip` archives before committing (especially the 216 MB zip in `models/geocoach-clip-b32/`)
- [ ] Commit parent `.gitignore` (ensuring `*.safetensors` and `*.zip` are ignored and `data/splits/*.csv` is allowed)
- [ ] Test Gradio app locally with `models/geocoach-clip-b32/model.safetensors`
- [ ] Host model weights (Hugging Face Hub or GitHub Release) and deploy Space (or document local/Colab fallback)
- [ ] Record ~5-min demo video & update `presentation-link.md`
- [ ] Enable GitHub Pages (`master / root`) and verify `/final-project/` renders
- [ ] Push final commit and record commit hash in `presentation-link.md`
