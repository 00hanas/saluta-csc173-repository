from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "vit_enrico_best"
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = None
_processor = None


def load_model():
    """Load once and reuse (call at server startup)."""
    global _model, _processor
    if _model is None:
        _model = ViTForImageClassification.from_pretrained(str(MODEL_DIR)).to(_device).eval()
        _processor = ViTImageProcessor.from_pretrained(str(MODEL_DIR))
    return _model, _processor


def predict(image: Image.Image, top_k: int = 3) -> list[dict]:
    """Return [{"label": str, "probability": float}, ...] sorted by confidence."""
    model, processor = load_model()
    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        logits = model(pixel_values=inputs["pixel_values"].to(_device)).logits
        probs = F.softmax(logits.float(), dim=-1).squeeze(0)
    top_probs, top_idx = torch.topk(probs, top_k)
    return [
        {"label": model.config.id2label[int(i)], "probability": float(p)}
        for p, i in zip(top_probs.cpu(), top_idx.cpu())
    ]