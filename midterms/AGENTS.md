# Project: Mobile UI Screen Classification (ViT)

A 20-class classifier for mobile app screenshots (login, list, settings, gallery...).
It is NOT a usability evaluator. Overall accuracy is about 50%, so the UI must show
confidence and never present predictions as certain.

## Rules
- Do not modify `models/` or `notebooks/`.
- All model access goes through `ml/classifier.py` (`predict(PIL.Image, top_k)`).
  Load the model once at server startup, not per request.
- Do not retrain or change the model code.

## To build
- `backend/`: FastAPI. `POST /predict` takes an uploaded image (multipart) and returns
  JSON: `{"predictions": [{"label": "login", "probability": 0.70}, ...]}` (top 3).
  Reject non-images and oversized files with a clear 4xx error. Enable CORS for the dev server.
- `frontend/`: React (Vite) + React Router, two pages. Keep the selected image in shared
  state (React context), not in the URL. Create the preview with `URL.createObjectURL`
  and revoke it on cleanup.

  ### Page 1: Landing (`/`)
  - Hero section: project title, one-line description ("Upload a mobile app screenshot
    and the model predicts its UI design category"), and a large drag-and-drop dropzone
    with a "click to browse" fallback.
  - Accept only image files (png, jpg, jpeg, webp). Reject anything else, or anything
    over 10 MB, with an inline error message under the dropzone.
  - After a valid file is dropped, the dropzone is replaced by an image preview showing
    the file name, a "Choose a different image" link, and a primary
    "Analyze screenshot" button.
  - Nothing is sent to the backend on this page.

  ### Page 2: Results (`/results`)
  - Clicking "Analyze screenshot" navigates here. This page calls `POST /predict`.
  - Layout: the uploaded image preview on the left (phone screenshots are tall, so cap
    the height and keep the aspect ratio), results on the right.
  - Results: the top prediction as a headline label with its confidence percentage, then
    the top 3 as labelled horizontal bars.
  - Show a loading state while waiting and an error state with a "Try again" button
    if the request fails.
  - If the top confidence is below 50%, show a gentle note that the model is unsure.
  - Always show a short footnote: the model is about 50% accurate overall and was trained
    on 20 Android design categories, so treat results as suggestions.
  - A "Try another screenshot" button goes back to `/` and clears the state.
  - If `/results` is opened with no image in state (e.g. after a page refresh), redirect
    to `/`.
    
## Notes
- Model input is 224x224, so images are resized internally; no manual preprocessing needed.
- CPU inference is fine (about 1 second per image).
- Python deps: torch, transformers, pillow, fastapi, uvicorn, python-multipart.