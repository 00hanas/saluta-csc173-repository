"""Inference pipeline for GeoGuessr Coach (10-Country World Edition)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

DEFAULT_COUNTRY_CODES = ("PH", "ID", "TH", "JP", "BR", "NO", "FR", "US", "AU", "ZA")
DEFAULT_COUNTRY_NAMES = (
    "Philippines", "Indonesia", "Thailand", "Japan", "Brazil",
    "Norway", "France", "United States", "Australia", "South Africa",
)
MAX_UPLOAD_DIM = 4096


@dataclass(frozen=True)
class Prediction:
    code: str
    name: str
    prob: float


def sanitize_pil_image(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, (str, Path)):
        img = Image.open(image)
    elif isinstance(image, Image.Image):
        img = image
    else:
        raise TypeError(f"Unsupported image type: {type(image).__name__}")
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_UPLOAD_DIM:
        img.thumbnail((MAX_UPLOAD_DIM, MAX_UPLOAD_DIM), Image.Resampling.BICUBIC)
    return img


class DemoFallbackPredictor:
    is_demo_fallback: bool = True

    def __init__(
        self,
        country_codes: tuple[str, ...] = DEFAULT_COUNTRY_CODES,
        country_names: tuple[str, ...] = DEFAULT_COUNTRY_NAMES,
    ) -> None:
        self.country_codes = list(country_codes)
        self.country_names = list(country_names)
        self.config: dict[str, Any] = {
            "model_name": "openai/clip-vit-base-patch32 (10-country weights not loaded)",
            "country_codes": self.country_codes,
            "country_names": self.country_names,
            "mode": "preview_fallback",
        }

    def predict(self, image: Image.Image | str | Path, top_k: int = 3) -> tuple[list[Prediction], float]:
        t0 = time.perf_counter()
        img = sanitize_pil_image(image)
        digest = hashlib.sha256(img.resize((16, 16)).tobytes()).digest()
        raw = [digest[i] + 1 for i in range(len(self.country_codes))]
        total = float(sum(raw))
        probs = [v / total for v in raw]
        order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        preds = [
            Prediction(code=self.country_codes[i], name=self.country_names[i], prob=probs[i])
            for i in order[:top_k]
        ]
        return preds, (time.perf_counter() - t0) * 1000.0


class GeoCoachPredictor:
    is_demo_fallback: bool = False

    def __init__(self, model_dir: Path, device: str = "cpu") -> None:
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file
        from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

        self._torch = torch
        self.device = torch.device(device)
        if self.device.type == "cpu" and os.environ.get("SPACE_ID"):
            torch.set_num_threads(2)

        config_path = model_dir / "config.json"
        weights_path = model_dir / "model.safetensors"
        if not config_path.exists() or not weights_path.exists():
            raise FileNotFoundError(f"Expected config.json and model.safetensors in {model_dir}")

        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.country_codes: list[str] = list(self.config["country_codes"])
        self.country_names: list[str] = list(self.config["country_names"])
        dropout = float(self.config.get("dropout", 0.1))
        self.processor = CLIPImageProcessor.from_pretrained(str(model_dir))

        vision_config = CLIPVisionConfig(
            hidden_size=768, intermediate_size=3072, projection_dim=512,
            num_hidden_layers=12, num_attention_heads=12, image_size=224,
            patch_size=32, hidden_act="quick_gelu", layer_norm_eps=1e-5,
        )
        num_classes = len(self.country_codes)

        class _GeoCoachClassifier(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision_model = CLIPVisionModel(vision_config)
                self.dropout = nn.Dropout(dropout)
                self.classifier = nn.Linear(self.vision_model.config.hidden_size, num_classes)

            def forward(self, pixel_values: Any) -> Any:
                return self.classifier(self.dropout(self.vision_model(pixel_values=pixel_values).pooler_output))

        self.model = _GeoCoachClassifier()
        self.model.load_state_dict(load_file(str(weights_path), device=str(self.device)))
        self.model.to(self.device).eval()

    def predict(self, image: Image.Image | str | Path, top_k: int = 3) -> tuple[list[Prediction], float]:
        t0 = time.perf_counter()
        img = sanitize_pil_image(image)
        px = self.processor(images=img, return_tensors="pt")["pixel_values"].to(self.device)
        with self._torch.inference_mode():
            probs = self._torch.softmax(self.model(px), dim=-1).squeeze(0).cpu().tolist()
        order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        preds = [
            Prediction(code=self.country_codes[i], name=self.country_names[i], prob=float(probs[i]))
            for i in order[:top_k]
        ]
        return preds, (time.perf_counter() - t0) * 1000.0


def _resolve_model_dir(source: str, revision: str | None = None) -> Path | None:
    cand = Path(source)
    if cand.exists() and (cand / "model.safetensors").exists():
        return cand
    if "/" in source and not source.startswith((".", "/", "\\")) and ":" not in source:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id=source, revision=revision or None))
    return None


@lru_cache(maxsize=1)
def get_predictor(model_source: str | None = None, allow_demo_fallback: bool = True):
    if os.environ.get("GEOCOACH_DEMO_MODE") == "1":
        return DemoFallbackPredictor()
    source = model_source or os.environ.get("MODEL_SOURCE") or os.environ.get("MODEL_REPO")
    if not source:
        app_dir = Path(__file__).resolve().parent
        for default_path in (app_dir / "model", app_dir.parent / "models" / "geocoach-clip-b32-10c"):
            if (default_path / "model.safetensors").exists():
                source = str(default_path)
                break
    if not source and os.environ.get("SPACE_ID"):
        source = "00hanas/geoguessr-coach-clip-b32-10c"
    if source:
        resolved = _resolve_model_dir(source, revision=os.environ.get("MODEL_REVISION"))
        if resolved is not None:
            return GeoCoachPredictor(resolved, device="cpu")
    if allow_demo_fallback:
        return DemoFallbackPredictor()
    raise FileNotFoundError("10-country model weights not found.")
