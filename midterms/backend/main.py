from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from ml.classifier import load_model, predict

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
}
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Mobile UI Screen Classification", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _looks_like_image(upload: UploadFile) -> bool:
    content_type = (upload.content_type or "").lower()
    if content_type in ALLOWED_CONTENT_TYPES:
        return True
    filename = (upload.filename or "").lower()
    return any(filename.endswith(ext) for ext in ALLOWED_EXTENSIONS)


@app.post("/predict")
async def predict_screenshot(file: UploadFile = File(...)):
    if not _looks_like_image(file):
        raise HTTPException(
            status_code=415,
            detail="File must be an image (png, jpg, jpeg, or webp).",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum size is 10 MB.",
        )

    try:
        image = Image.open(BytesIO(data))
        image.load()
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=415,
            detail="File is not a valid image.",
        ) from None
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded image.",
        ) from None

    predictions = predict(image, top_k=3)
    return {"predictions": predictions}
