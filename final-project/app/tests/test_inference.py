"""Unit tests for GeoGuessr Coach inference pipeline (app/inference.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from inference import DemoFallbackPredictor, GeoCoachPredictor, sanitize_pil_image


def test_sanitize_converts_rgba_and_grayscale_to_rgb():
    rgba = Image.new("RGBA", (100, 80), (10, 20, 30, 128))
    gray = Image.new("L", (100, 80), 200)
    assert sanitize_pil_image(rgba).mode == "RGB"
    assert sanitize_pil_image(gray).mode == "RGB"


def test_demo_predictor_probabilities_valid_and_deterministic():
    pred = DemoFallbackPredictor()
    img = Image.new("RGB", (320, 240), (120, 180, 90))
    n = len(pred.country_codes)
    out1, ms1 = pred.predict(img, top_k=n)
    out2, _ = pred.predict(img, top_k=n)
    assert len(out1) == n
    assert abs(sum(p.prob for p in out1) - 1.0) < 1e-6
    assert [p.code for p in out1] == [p.code for p in out2]
    assert [p.prob for p in out1] == [p.prob for p in out2]
    assert ms1 >= 0.0


def test_real_model_consistency_if_exported():
    """Verifies max abs probability diff < 1e-4 vs notebook test_predictions once weights exist."""
    project_root = APP_DIR.parent
    model_dir = project_root / "models" / "geocoach-clip-b32"
    check_path = project_root / "app_export" / "consistency_check.json"
    img_root = project_root / "data" / "processed"

    if not (model_dir / "model.safetensors").exists() or not check_path.exists():
        pytest.skip("Trained model or consistency_check.json not yet exported from Colab.")

    predictor = GeoCoachPredictor(model_dir, device="cpu")
    records = json.loads(check_path.read_text(encoding="utf-8"))
    checked = 0
    for rec in records:
        img_path = img_root / rec["rel_path"]
        if not img_path.exists():
            continue
        probs, _ = predictor.predict_all_probs(img_path)
        max_diff = max(abs(a - b) for a, b in zip(probs, rec["probs"]))
        assert max_diff < 1e-4, f"Mismatch on {rec['id']}: max_diff={max_diff}"
        checked += 1

    if checked == 0:
        pytest.skip("Local processed test images not present on disk.")
