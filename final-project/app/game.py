"""Pure-Python game engine for GeoGuessr Coach (10-Country World Edition)."""

from __future__ import annotations

import csv
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from inference import DEFAULT_COUNTRY_CODES, DEFAULT_COUNTRY_NAMES, Prediction

CODE_TO_NAME = dict(zip(DEFAULT_COUNTRY_CODES, DEFAULT_COUNTRY_NAMES))


@dataclass(frozen=True)
class PoolItem:
    filename: str
    path: str
    country_code: str
    country_name: str
    is_placeholder: bool = False


@dataclass
class RoundRecord:
    round_num: int
    true_code: str
    true_name: str
    human_guess: str
    human_correct: bool
    ai_top1_name: str
    ai_top1_prob: float
    ai_correct: bool
    ai_top3_hit: bool


@dataclass
class GameState:
    num_rounds: int
    current_round: int = 0
    items: list[dict[str, Any]] = field(default_factory=list)
    human_score: int = 0
    ai_score: int = 0
    ai_top3_hits: int = 0
    human_streak: int = 0
    best_streak: int = 0
    lifeline_used: bool = False
    revealed: bool = False
    finished: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameState":
        return cls(**data)


def load_image_pool(pool_dir: Path) -> list[PoolItem]:
    csv_path = pool_dir / "pool.csv"
    items: list[PoolItem] = []
    if not csv_path.exists():
        return items
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            p = pool_dir / row["filename"]
            if p.exists():
                code = row["country_code"]
                items.append(PoolItem(row["filename"], str(p), code, row.get("country_name") or CODE_TO_NAME.get(code, code)))
    return items


def start_new_game(
    pool: list[PoolItem],
    num_rounds: int = 5,
    rng: random.Random | None = None,
    allowed_codes: set[str] | None = None,
) -> GameState:
    filtered = [it for it in pool if (allowed_codes is None or it.country_code in allowed_codes)]
    if not filtered:
        raise ValueError("Image pool is empty.")
    chooser = rng or random.Random()
    actual_rounds = min(num_rounds, len(filtered))
    by_country: dict[str, list[PoolItem]] = {}
    for it in filtered:
        by_country.setdefault(it.country_code, []).append(it)
    chosen: list[PoolItem] = []
    countries = list(by_country.keys())
    chooser.shuffle(countries)
    for c in countries:
        if len(chosen) >= actual_rounds:
            break
        chosen.append(chooser.choice(by_country[c]))
    remaining = [it for it in filtered if it not in chosen]
    if len(chosen) < actual_rounds and remaining:
        chosen.extend(chooser.sample(remaining, k=min(actual_rounds - len(chosen), len(remaining))))
    chooser.shuffle(chosen)
    return GameState(num_rounds=actual_rounds, items=[asdict(it) for it in chosen])


def current_item(state: GameState) -> dict[str, Any]:
    return state.items[state.current_round]


def submit_round_guess(state: GameState, human_country_name: str, ai_predictions: list[Prediction]) -> tuple[GameState, RoundRecord]:
    if state.finished or state.revealed:
        raise ValueError("Round already finalized.")
    item = current_item(state)
    true_code, true_name = item["country_code"], item["country_name"]
    h_ok = human_country_name == true_name
    ai_top1 = ai_predictions[0]
    a_ok = ai_top1.name == true_name
    a_top3 = any(p.name == true_name for p in ai_predictions[:3])
    if h_ok:
        state.human_score += 1
        state.human_streak += 1
        state.best_streak = max(state.best_streak, state.human_streak)
    else:
        state.human_streak = 0
    if a_ok:
        state.ai_score += 1
    if a_top3:
        state.ai_top3_hits += 1
    rec = RoundRecord(state.current_round + 1, true_code, true_name, human_country_name, h_ok, ai_top1.name, round(float(ai_top1.prob), 4), a_ok, a_top3)
    state.history.append(asdict(rec))
    state.revealed = True
    return state, rec


def advance_round(state: GameState) -> GameState:
    if not state.revealed:
        raise ValueError("Submit guess first.")
    if state.current_round + 1 >= state.num_rounds:
        state.finished = True
    else:
        state.current_round += 1
        state.revealed = False
    return state


def winner_label(state: GameState) -> str:
    if state.human_score > state.ai_score:
        return "You Win! 🏆"
    if state.ai_score > state.human_score:
        return "GeoCoach AI Wins! 🤖"
    return "It's a Tie! 🤝"
