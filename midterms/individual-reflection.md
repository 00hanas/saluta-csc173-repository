# Midterm Individual Reflection — Mobile UI Screen Classification (ViT)

**Name:** Juhanara M. Saluta  
**Student ID:** 2023-0167  
**Course:** CSC 173 – Intelligent Systems (AY 2026–2027, 1st Semester)  
**Group Repository:** `BolandoKen/mobile-ui-screen-classification-v2` (mirrored in `midterms/`)  

---

## 1. What Our Group Built
For our midterm project, our group built **SCOPE** (*Mobile UI Screen Classification*), a web application that takes an Android mobile app screenshot and predicts its UI design topic among 20 categories (such as `login`, `list`, `gallery`, `settings`, `form`, and `menu`). Instead of training a Vision Transformer from scratch, we fine-tuned `google/vit-base-patch16-224` on the **Enrico** dataset (`1,460` screenshots) in Google Colab and connected the best checkpoint (Epoch 3) to a FastAPI backend and React + Vite frontend.

## 2. What Actually Surprised Me Technically
Before doing this project, I honestly assumed that using a pretrained Vision Transformer like `ViT-B/16` would easily give us 80%–90% accuracy. Seeing our held-out test accuracy land at **50.00%** (with `0.4358` weighted F1 and `0.3295` macro-F1) was humbling, and it forced me to actually look at *why* the model struggled instead of just tweaking random hyperparameters:

- **Severe class imbalance:** The Enrico dataset has `265` examples of `list`, but only `6` of `calculator`, `8` of `camera`, `9` of `maps`, and `11` of `chat`. Naturally, the model ended up with `0.0000` F1 on those tiny classes because there simply weren't enough examples for it to learn from.
- **Overfitting happened fast:** By Epoch 3, validation accuracy peaked at `50.37%`. After that, training accuracy shot all the way up to `99.80%` by Epoch 10 while validation accuracy stagnated around `47%–48%`. Saving the Epoch 3 checkpoint instead of just taking the last epoch was a practical lesson in why validation-based early stopping matters.
- **Resizing tall screenshots hurts UI cues:** Mobile screenshots are tall (e.g., `1080 × 1920`), and squishing them directly into a `224 × 224` square blurs out small button labels, icons, and text—the exact things that separate a `settings` page from a `list` or `form` screen.
- **App-level leakage:** Splitting the dataset by *application title* using `GroupShuffleSplit` (so screens from the same app don't appear in both train and test) was much harder than a plain `train_test_split`, and it showed me why realistic splits usually produce lower—but more honest—accuracy numbers.

## 3. Group Collaboration and My Contributions
Working as a group meant dividing the workload across the Colab training notebook, the FastAPI + React web app, the documentation, and our international presentation slides. One challenge we ran into was keeping the model weights, preprocessing (`ViTImageProcessor` mean/std and `224 × 224` resize), and label mappings (`config.json`) consistent between what was trained in Colab and what ran in `ml/classifier.py` on the backend. Presenting our work in front of an audience also pushed me to clearly explain what the model *cannot* do—specifically, that 50% accuracy across 20 classes is 10× better than random guessing (`5%`), but it is still a design-topic suggestion tool and not a UI usability grader, which is why our frontend explicitly warns users when top-1 confidence is below 50%.

## 4. How the Midterm Shaped My Final Project
Looking back, almost every design decision I made in my individual final project (**GeoGuessr Coach**) came directly from mistakes or limitations I saw during the midterm:
- Because the Enrico dataset had a 44:1 class imbalance, I made sure to build a **strictly balanced** subset (`1,000` train+val and `300` test per country in 5c; `800 / 200` in 10c) for GeoGuessr Coach.
- Because app-level grouping taught me about hidden shortcuts, I audited photographer (`creator_id`) overlap in OpenStreetView-5M, capped per-creator counts, and grouped my validation split by `creator_id`.
- Because squishing tall images blurred fine details, I paid close attention to preprocessing and deliberately **disabled horizontal flips** so driving side and street signs wouldn't get reversed.

## 5. AI & Outside Help
- Generative AI helped me organize and polish the wording of this reflection from my own notes on our midterm notebook, `README.md`, and presentation experience. All technical observations and project experiences described here are my own.
