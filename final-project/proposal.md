\# CSC173 Deep Computer Vision Project Proposal

\*\*Student:\*\* Juhanara Saluta, 2023-0167

\*\*Date:\*\* December 5, 2026



\## 1. Project Title

GeoGuessr Coach: Country-Level Street-View Image Geolocation Using a Fine-Tuned CLIP Vision Transformer



\## 2. Problem Statement

Determining where a photograph was taken from its visual content alone is a recognized computer vision task with applications in areas such as journalism, forensics, and cultural studies (Astruc et al., 2024). Country-level recognition from street-view images is difficult because the evidence is indirect and spread across many cues (road markings, signage and scripts, architecture, vegetation, and terrain), because neighboring or climatically similar countries can look alike, and because available training data are geographically uneven. Deep learning can address this by learning combinations of these cues from labelled images instead of relying on hand-written rules. This project will fine-tune a pretrained vision transformer on a subset of the OpenStreetView-5M dataset to classify street-view photographs into a small set of countries, and will embed the trained model in a GeoGuessr-inspired game where users compare their guesses with the model's predictions. For local relevance, the Philippines will be included as a target country if the dataset provides sufficient images, so that the project can examine how the model handles a tropical Southeast Asian setting.



\## 3. Objectives

\- Prepare a balanced, manageable subset of OpenStreetView-5M (OSV-5M) covering approximately five countries, including the Philippines if sufficiently represented, while preserving the dataset's official train/test separation.

\- Fine-tune a pretrained CLIP ViT-B/32 image encoder (last transformer blocks plus a new classification head) for country-level classification, and compare it with a frozen-encoder baseline trained on the same data.

\- Implement a complete, reproducible training pipeline in Jupyter Notebook: data preprocessing, augmentation, model training, validation (model selection), and evaluation, using fixed random seeds.

\- Evaluate the final model on unseen official test images using accuracy, macro-precision, macro-recall, macro-F1, top-k accuracy, a confusion matrix, and per-country results. Provisional working targets, set relative to the chance level of 0.20 for five balanced classes, are a test accuracy and macro-F1 of at least 0.70 and a fine-tuned model that outperforms the frozen baseline. These targets are goals, not results; they will be revisited once the baseline has been measured, and the actual results will be reported as obtained.

\- Develop an interactive prototype (Jupyter widgets, with Gradio as an optional extension) that shows a held-out street-view image, accepts the user's country guess, displays the model's top predictions with confidence scores, reveals the correct country, and tracks both scores across multiple rounds.



\## 4. Dataset Plan

\- \*\*Source:\*\*

&#x20; - Dataset: \*\*OpenStreetView-5M (OSV-5M)\*\*, https://huggingface.co/datasets/osv5m/osv5m (license listed as CC-BY-SA-4.0).

&#x20; - Original paper: Astruc et al., "OpenStreetView-5M: The Many Roads to Global Visual Geolocation," CVPR 2024, https://arxiv.org/abs/2404.18873.

&#x20; - Original size (confirmed from the paper and repository): over 5.1 million crowd-sourced street-view images (4,894,685 training and 210,122 test) from Mapillary, covering 225 countries and territories. Images are 512 pixels high with an average width of about 792 pixels. The full repository is 259 GB, including `train.csv` (2.92 GB), `test.csv` (116 MB), 98 training image archives, and 5 test image archives.

&#x20; - Annotations (confirmed from the dataset's loader script): each image has an `id`, GPS coordinates (`latitude`, `longitude`), and administrative labels (`country`, `region`, `sub-region`, `city`). The full metadata additionally includes fields such as `sequence`, `captured\_at`, climate, soil, land cover, and driving side. Exact value formats (for example, how country names are written) will be confirmed when the metadata is loaded.

&#x20; - Official splits: the authors state that no training image lies within 1 km of a test image and that no image sequence appears in both sets.

&#x20; - Proposed subset (to be finalized after inspecting the metadata): up to about 1,000 training images per country, with smaller validation and test sets, equalized across countries. Final sizes depend on what the downloaded archives contain.

\- \*\*Classes:\*\*

&#x20; - Proposed candidates (not yet verified against the metadata): \*\*Philippines, Japan, Brazil, Norway, and Indonesia\*\*. They differ in climate, vegetation, scripts, and architecture, while the Philippines and Indonesia form a deliberately harder, visually similar tropical pair. Japan and Indonesia drive on the left and the Philippines on the right, which gives the model additional cues.

&#x20; - Verification step: before training, the number of images per country in `train.csv` and `test.csv` will be counted. Any candidate with too few images (including the Philippines) will be replaced by a comparable country, and the final list will be stated in the project report.

\- \*\*Acquisition:\*\*

&#x20; - Labels: images will be linked to countries through the `id` column of the metadata, which matches the image file names. The `country` column provides the label directly, so no additional geocoding is needed.

&#x20; - Download: the repository offers whole archives only, not per-country downloads, and the full dataset will not be downloaded. The metadata will be read first (`train.csv` in chunks using only the needed columns). Then one archive at a time will be downloaded with `huggingface\_hub`, only the images of the selected countries will be extracted, and the remaining images will be deleted. Further archives will be downloaded only if a class is short of images. Archive sizes will be checked through the Hugging Face API before downloading (a rough average of 2.5 GB per archive is an estimate, not a confirmed figure). The retained subset is expected to be on the order of 1 GB.

&#x20; - Splits: training and validation images will come from the official training set, and test images only from the official test set. The test images will never be used for training or model selection. The validation split will be grouped by `sequence`, so that near-identical frames from the same camera sequence do not appear in both training and validation.

&#x20; - Balance: classes will be capped to equal size where counts permit; otherwise, class weights and macro-averaged metrics will be used.



\## 5. Technical Approach

\- \*\*Architecture sketch:\*\*



```mermaid

flowchart LR

&#x20;   A\["Street-view image"] --> B\["Preprocessing<br/>resize to 224x224, CLIP normalization,<br/>augmentation (training only)"]

&#x20;   B --> C\["CLIP ViT-B/32 image encoder<br/>pretrained; last blocks fine-tuned"]

&#x20;   C --> D\["768-dimensional<br/>image feature"]

&#x20;   D --> E\["Linear classification head<br/>(trained from scratch)"]

&#x20;   E --> F\["Softmax over countries"]

&#x20;   F --> G\["Top-k predictions<br/>and confidence"]

&#x20;   G --> H\["Interactive guessing game<br/>user guess, reveal, scores"]

```



\- \*\*Model:\*\* CLIP ViT-B/32 image encoder (Hugging Face `openai/clip-vit-base-patch32`) with a new linear classification head.

&#x20; - Why: CLIP is pretrained on large-scale image-text data, which is useful for recognizing scenes, text, and objects. In the OSV-5M paper, CLIP-pretrained encoders outperformed an ImageNet-trained ResNet50 and a DINOv2 encoder when used for geolocation, and ViT-B/32 is small enough for free GPU resources.

&#x20; - Pretrained vs. trained: the encoder is pretrained. The classification head is trained from scratch. The last one to two transformer blocks of the encoder are then fine-tuned with a lower learning rate. Training only a head on frozen features would train just a small classifier, so partial fine-tuning is used to adapt the deep model itself. The paper reports that unfreezing the last block improved a frozen ViT-B/32 in its much larger global setting (country accuracy of 46.7% vs. 35.7%); this only motivates the choice, and the result for this project's smaller task will be measured.

&#x20; - Baseline: the same architecture with the encoder frozen (head-only training), used to measure what fine-tuning adds. No other model will be introduced.

&#x20; - Output: a probability for each target country, from which the top-1 prediction, top-k predictions, and confidence will be reported.

\- \*\*Framework:\*\* Python, Jupyter Notebook, PyTorch, Hugging Face Transformers (CLIP) and `huggingface\_hub`, scikit-learn (metrics), pandas, Matplotlib, Pillow, and `ipywidgets` for the game (Gradio optional).

\- \*\*Hardware:\*\* development and data preparation on a Windows laptop (CPU); training and fine-tuning on a free Google Colab GPU. Because only a few thousand images and a small model are used, training is expected to take minutes per epoch on a GPU (to be measured). If GPU access is limited, only the last block will be fine-tuned, or the frozen baseline will be used as a fallback.

\- \*\*Evaluation:\*\* the final model will be evaluated once on the official test images of the selected countries, which are unseen during training and model selection. Metrics: accuracy, macro-precision, macro-recall, macro-F1, top-2 and top-3 accuracy, a confusion matrix, and per-country recall. The fine-tuned model will be compared with the frozen baseline, and, if time permits, results will be averaged over three random seeds. Exploratory analysis of per-country errors and, optionally, which image regions influence predictions will be used to discuss the model's behavior without making claims beyond the evidence.



\## 6. Expected Challenges \& Mitigations

\- Challenge: Large dataset size and limited storage (259 GB in total; downloads are by archive, not by country)

\- Solution: Read metadata first, download only the necessary archives one at a time, extract only the selected countries' images, and delete the rest.

\- Challenge: Limited computing resources

\- Solution: Use a small model (ViT-B/32), a small subset, and a free Colab GPU; fine-tune only the last blocks and keep the frozen baseline as a fallback.

\- Challenge: Imbalanced or insufficient images for some countries

\- Solution: Verify counts first, replace countries with too few images, cap classes to equal size, and report macro-averaged metrics and per-class results.

\- Challenge: Visually similar countries (for example, the Philippines and Indonesia)

\- Solution: Treat this as an explicit test case; analyze it with the confusion matrix and consider top-k accuracy alongside top-1.

\- Challenge: Geographic bias and uneven coverage (the paper notes that sparsely covered regions have larger errors, and crowd-sourced images are not uniformly distributed)

\- Solution: Report per-country results instead of only an overall score, and state clearly that findings apply only to the selected countries and this data.

\- Challenge: Overfitting on a small subset

\- Solution: Use data augmentation, a low learning rate for pretrained layers, weight decay, early stopping on the validation set, and training/validation curves.

\- Challenge: Data leakage and shortcut learning (frames from the same camera sequence or vehicle are very similar)

\- Solution: Keep the official test set separate, group the validation split by `sequence`, and avoid any tuning on the test set. The official split already separates sequences and places test images at least 1 km from training images.

\- Challenge: Variation in lighting, weather, and image quality

\- Solution: Use mild color and brightness augmentation, and analyze errors by checking failure cases.

\- Challenge: Generalization to unseen locations within a country

\- Solution: Evaluate on official test images from locations not in the training set, and report this limit when interpreting accuracy.

\- Challenge: Difficulty explaining the model's predictions

\- Solution: Show confidence scores and top-k predictions in the game, review example failure cases, and treat any attention or saliency visualization as supporting evidence only, not as proof of what the model "knows."

