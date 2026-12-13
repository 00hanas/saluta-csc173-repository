"""Unit tests for GeoGuessr Coach game engine (app/game.py)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from game import (
    PoolItem,
    advance_round,
    current_item,
    start_new_game,
    submit_round_guess,
    winner_label,
)
from inference import Prediction


def _sample_pool() -> list[PoolItem]:
    countries = [
        ("PH", "Philippines"),
        ("ID", "Indonesia"),
        ("JP", "Japan"),
        ("BR", "Brazil"),
        ("NO", "Norway"),
    ]
    return [
        PoolItem(filename=f"{c}_{i}.jpg", path=f"/tmp/{c}_{i}.jpg", country_code=c, country_name=n)
        for c, n in countries
        for i in range(3)
    ]


def test_start_game_non_repeating_and_reset():
    pool = _sample_pool()
    state = start_new_game(pool, num_rounds=5, rng=random.Random(42))
    assert state.num_rounds == 5
    assert len(state.items) == 5
    assert len({it["filename"] for it in state.items}) == 5
    assert state.human_score == 0
    assert state.ai_score == 0
    assert state.revealed is False
    assert state.finished is False


def test_cannot_advance_before_submit_or_double_submit():
    state = start_new_game(_sample_pool(), num_rounds=3, rng=random.Random(7))
    with pytest.raises(ValueError):
        advance_round(state)

    item = current_item(state)
    preds = [
        Prediction(code=item["country_code"], name=item["country_name"], prob=0.7),
        Prediction(code="JP", name="Japan", prob=0.2),
        Prediction(code="NO", name="Norway", prob=0.1),
    ]
    state, rec = submit_round_guess(state, item["country_name"], preds)
    assert rec.human_correct is True
    assert rec.ai_correct is True
    assert state.revealed is True

    with pytest.raises(ValueError):
        submit_round_guess(state, item["country_name"], preds)


def test_full_game_scoring_and_winner():
    state = start_new_game(_sample_pool(), num_rounds=3, rng=random.Random(123))
    for _ in range(3):
        item = current_item(state)
        wrong_name = "Norway" if item["country_name"] != "Norway" else "Japan"
        preds = [
            Prediction(code="XX", name=wrong_name, prob=0.6),
            Prediction(code=item["country_code"], name=item["country_name"], prob=0.3),
            Prediction(code="BR", name="Brazil", prob=0.1),
        ]
        state, _ = submit_round_guess(state, item["country_name"], preds)
        state = advance_round(state)

    assert state.finished is True
    assert state.human_score == 3
    assert state.ai_score == 0
    assert state.ai_top3_hits == 3
    assert "You Win" in winner_label(state)
