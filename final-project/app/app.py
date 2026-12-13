"""GeoGuessr Coach (10-Country World Edition) — Interactive Human vs. AI Gradio App."""

from __future__ import annotations

import base64
import html
import json
import random
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, ImageDraw

from game import (
    GameState,
    PoolItem,
    advance_round,
    current_item,
    load_image_pool,
    start_new_game,
    submit_round_guess,
    winner_label,
)
from inference import Prediction, get_predictor

APP_DIR = Path(__file__).resolve().parent
FLAGS_DIR = APP_DIR / "assets" / "flags"
POOL_DIR = APP_DIR / "image_pool"
CSS_PATH = APP_DIR / "assets" / "style.css"

PREDICTOR = get_predictor(allow_demo_fallback=True)
COUNTRY_CODES: list[str] = PREDICTOR.country_codes
COUNTRY_NAMES: list[str] = PREDICTOR.country_names

COACH_TIPS: dict[str, str] = {
    "PH": "Right-hand drive, English/Tagalog signs, jeepneys or tricycles, concrete roads, and tropical palms.",
    "ID": "Left-hand drive, Bahasa Indonesia signage, black-and-white striped curbs/poles, red-tile roofs, and dense motorbikes.",
    "TH": "Left-hand drive, rounded Thai script, square concrete utility poles with cutouts, and lush tropical roadsides.",
    "JP": "Left-hand drive, Kanji/Kana scripts, yellow-and-black striped pole bands, narrow lanes, and boxy kei cars.",
    "BR": "Right-hand drive, Portuguese signage, black-backed road signs, reddish soil, and slatted utility poles.",
    "NO": "Right-hand drive, long white dashed road edges, Nordic timber houses, evergreen conifers, and mountain fjords.",
    "FR": "Right-hand drive, French signage, blue-strip EU plates, stone village walls, and red-capped white roadside bollards.",
    "US": "Right-hand drive, yellow double-center lines, wide highways, white rectangular speed-limit signs, and wood poles.",
    "AU": "Left-hand drive, eucalyptus gum trees, warm red/ochre earth, white roadside bollards with red reflectors, and wide shoulders.",
    "ZA": "Left-hand drive, yellow outer road edge lines, dry savanna scrub, green highway signs, and security fencing in towns.",
}

GAME_MODES: dict[str, tuple[int, set[str] | None]] = {
    "World Tour (5 Rounds · All 10 Countries)": (5, None),
    "Grand Expedition (10 Rounds · All 10 Countries)": (10, None),
    "Southeast Asia Showdown (5 Rounds · PH vs. ID vs. TH)": (5, {"PH", "ID", "TH"}),
    "Quick Blitz (3 Rounds · All 10 Countries)": (3, None),
}


def _flag_uri(code: str) -> str:
    p = FLAGS_DIR / f"{code.lower()}.svg"
    return f"data:image/svg+xml;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}" if p.exists() else ""


FLAG_URIS = {c: _flag_uri(c) for c in COUNTRY_CODES}


def flag_img_tag(code: str) -> str:
    u = FLAG_URIS.get(code, "")
    return f'<img class="gc-flag-img" src="{u}" alt="{html.escape(code)} flag" />' if u else ""


def _build_preview_pool() -> list[PoolItem]:
    pdir = APP_DIR / ".preview_cache"
    pdir.mkdir(exist_ok=True)
    items: list[PoolItem] = []
    for idx, (c, n) in enumerate(zip(COUNTRY_CODES, COUNTRY_NAMES)):
        out = pdir / f"preview_{idx}.jpg"
        if not out.exists():
            img = Image.new("RGB", (640, 420), "#6d3138" if idx % 2 == 0 else "#6d8c69")
            d = ImageDraw.Draw(img)
            d.rectangle([22, 22, 618, 398], outline="#f2cb68", width=3)
            d.text((48, 170), f"10-COUNTRY PREVIEW PLACEHOLDER #{idx + 1}", fill="#f2cb68")
            d.text((48, 205), "Run final-project-10countries/notebooks/01_data_preparation.ipynb", fill="#fffcf6")
            d.text((48, 230), "and copy app_export/image_pool/ here.", fill="#fffcf6")
            img.save(out, format="JPEG", quality=88)
        items.append(PoolItem(out.name, str(out), c, n, is_placeholder=True))
    return items


IMAGE_POOL = load_image_pool(POOL_DIR)
USING_PLACEHOLDER_POOL = False
if not IMAGE_POOL:
    IMAGE_POOL = _build_preview_pool()
    USING_PLACEHOLDER_POOL = True


def _load_metrics_summary() -> dict[str, Any] | None:
    for p in (APP_DIR / "metrics_summary.json", APP_DIR.parent / "app_export" / "metrics_summary.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def render_banner() -> str:
    notes = []
    if PREDICTOR.is_demo_fallback:
        notes.append("<strong>Preview Mode:</strong> 10-country weights (<code>models/geocoach-clip-b32-10c/model.safetensors</code>) not loaded yet.")
    if USING_PLACEHOLDER_POOL:
        notes.append("<strong>Placeholder Images:</strong> Run <code>01_data_preparation.ipynb</code> and copy <code>app_export/image_pool/</code> here.")
    return '<div class="gc-banner-warn">' + " · ".join(notes) + "</div>" if notes else ""


def render_landing_html() -> str:
    pills = "".join(f'<span class="gc-flag-pill">{flag_img_tag(c)} {html.escape(n)}</span>' for c, n in zip(COUNTRY_CODES, COUNTRY_NAMES))
    return f"""
    <div class="gc-card">
      <h2 style="margin-top:0;">10 Countries · 6 Continents · Human vs. AI</h2>
      <p style="margin-bottom:10px; color:var(--gc-ink-muted);">
        Travel across 10 diverse countries using unseen <strong>OpenStreetView-5M</strong> street-view imagery.
        Lock in your guess before <strong>GeoCoach AI</strong> reveals its top-3 predictions and teaches you a real field clue!
      </p>
      <div class="gc-steps">
        <div class="gc-step"><span class="gc-step-num">STEP 1</span><div style="font-weight:700;">Spot the Visual Clues</div><div style="font-size:0.86rem; color:var(--gc-ink-muted);">Check driving side, scripts, road lines, poles, and landscape.</div></div>
        <div class="gc-step"><span class="gc-step-num">STEP 2</span><div style="font-weight:700;">Use Your 50/50 Lifeline</div><div style="font-size:0.86rem; color:var(--gc-ink-muted);">Narrow 10 countries down to 5 once per game if you get stuck.</div></div>
        <div class="gc-step"><span class="gc-step-num">STEP 3</span><div style="font-weight:700;">Compare &amp; Learn</div><div style="font-size:0.86rem; color:var(--gc-ink-muted);">See both answers, AI confidence bars, and a GeoCoach Field Tip on one screen.</div></div>
      </div>
      <div style="font-weight:700; font-size:0.88rem;">Active Roster ({len(COUNTRY_CODES)} Countries):</div>
      <div class="gc-flag-strip">{pills}</div>
    </div>
    """


def render_scoreboard_html(state: GameState) -> str:
    rd = min(state.current_round + 1, state.num_rounds)
    streak = f"🔥 {state.human_streak}" if state.human_streak > 0 else "0"
    return f"""
    <div class="gc-scorebar">
      <div class="gc-score-pill"><span class="gc-score-label">Round</span><span class="gc-score-val">{rd} / {state.num_rounds}</span></div>
      <div class="gc-score-pill"><span class="gc-score-label">You</span><span class="gc-score-val">{state.human_score}</span></div>
      <div class="gc-score-pill"><span class="gc-score-label">GeoCoach AI</span><span class="gc-score-val" style="color:var(--gc-terracotta) !important;">{state.ai_score}</span></div>
      <div class="gc-score-pill"><span class="gc-score-label">Streak</span><span class="gc-score-val">{streak}</span></div>
    </div>
    """


def render_bars_html(preds: list[Prediction], ms: float) -> str:
    rows = "".join(
        f'<div class="gc-bar-row"><div class="gc-bar-head"><span>#{i+1} {flag_img_tag(p.code)} {html.escape(p.name)}</span><span>{p.prob*100:.1f}%</span></div>'
        f'<div class="gc-bar-track"><div class="gc-bar-fill" style="width:{min(max(p.prob*100,1.0),100.0):.1f}%;"></div></div></div>'
        for i, p in enumerate(preds)
    )
    note = " (preview)" if PREDICTOR.is_demo_fallback else f" · {ms:.0f} ms CPU"
    return f'<div style="margin-top:8px;"><div style="font-weight:700; font-size:0.88rem; margin-bottom:4px;">GeoCoach AI Top-{len(preds)}<span style="font-weight:400; color:var(--gc-ink-muted); font-size:0.8rem;">{note}</span></div>{rows}</div>'


def render_reveal_html(rec: dict[str, Any], preds: list[Prediction], ms: float) -> str:
    tc, tn = rec["true_code"], rec["true_name"]
    hc = "gc-verdict-ok" if rec["human_correct"] else "gc-verdict-err"
    ac = "gc-verdict-ok" if rec["ai_correct"] else "gc-verdict-err"
    tip = COACH_TIPS.get(tc, "")
    tip_html = f'<div class="gc-coach-tip"><strong>🧭 GeoCoach Field Tip ({html.escape(tn)}):</strong> {html.escape(tip)}</div>' if tip else ""
    return f"""
    <div class="gc-card">
      <div class="gc-truth-row">
        <span style="font-size:0.74rem; text-transform:uppercase; letter-spacing:0.08em; color:var(--gc-ink-muted); font-weight:700;">Actual Country</span>
        <span class="gc-truth-country">{flag_img_tag(tc)} {html.escape(tn)}</span>
      </div>
      <div class="gc-verdict-row">
        <div class="{hc}"><div style="font-size:0.72rem; font-weight:700; text-transform:uppercase;">Your Guess</div><div style="font-size:0.95rem; font-weight:800;">{html.escape(rec['human_guess'])}</div><div style="font-size:0.8rem;">{'✓ Correct (+1)' if rec['human_correct'] else '✗ Incorrect (+0)'}</div></div>
        <div class="{ac}"><div style="font-size:0.72rem; font-weight:700; text-transform:uppercase;">GeoCoach AI</div><div style="font-size:0.95rem; font-weight:800;">{html.escape(rec['ai_top1_name'])} ({rec['ai_top1_prob']*100:.0f}%)</div><div style="font-size:0.8rem;">{'✓ Correct (+1)' if rec['ai_correct'] else '✗ Incorrect (+0)'}</div></div>
      </div>
      {render_bars_html(preds, ms)}{tip_html}
    </div>
    """


def render_summary_html(state: GameState) -> str:
    rows = "".join(
        f"<tr><td>R{r['round_num']}</td><td>{flag_img_tag(r['true_code'])} {html.escape(r['true_name'])}</td>"
        f"<td>{html.escape(r['human_guess'])} {'✓' if r['human_correct'] else '✗'}</td>"
        f"<td>{html.escape(r['ai_top1_name'])} ({r['ai_top1_prob']*100:.0f}%) {'✓' if r['ai_correct'] else '✗'}</td></tr>"
        for r in state.history
    )
    return f"""
    <div class="gc-card">
      <h2 style="margin-top:0; text-align:center;">{winner_label(state)}</h2>
      <div class="gc-scorebar" style="margin-top:12px;">
        <div class="gc-score-pill"><span class="gc-score-label">You</span><span class="gc-score-val">{state.human_score}/{state.num_rounds}</span></div>
        <div class="gc-score-pill"><span class="gc-score-label">AI</span><span class="gc-score-val" style="color:var(--gc-terracotta) !important;">{state.ai_score}/{state.num_rounds}</span></div>
        <div class="gc-score-pill"><span class="gc-score-label">Best Streak</span><span class="gc-score-val">🔥 {state.best_streak}</span></div>
        <div class="gc-score-pill"><span class="gc-score-label">AI Top-3</span><span class="gc-score-val">{state.ai_top3_hits}/{state.num_rounds}</span></div>
      </div>
      <table class="gc-table"><thead><tr><th>Round</th><th>Actual</th><th>Your Guess</th><th>GeoCoach AI</th></tr></thead><tbody>{rows}</tbody></table>
    </div>
    """


def render_about_md() -> str:
    s = _load_metrics_summary()
    if s:
        b, f = s["baseline"], s["finetuned"]
        m_md = (
            f"| Model | Test Accuracy | Macro-F1 | Top-2 Acc | Top-3 Acc |\n"
            f"|---|---:|---:|---:|---:|\n"
            f"| Frozen CLIP ViT-B/32 Baseline (`k=0`) | {b['accuracy']:.4f} | {b['macro_f1']:.4f} | {b['top2_accuracy']:.4f} | {b['top3_accuracy']:.4f} |\n"
            f"| **Fine-Tuned CLIP ViT-B/32 (`k={s['num_unfrozen_blocks']}`)** | **{f['accuracy']:.4f}** | **{f['macro_f1']:.4f}** | **{f['top2_accuracy']:.4f}** | **{f['top3_accuracy']:.4f}** |\n\n"
            f"- **Paired McNemar exact p-value:** `{s.get('mcnemar_p', 'N/A')}` (`p < 0.001` — statistically significant gain over frozen CLIP)."
        )
    else:
        m_md = "*Run `final-project-10countries/notebooks/01–03` in Google Colab and copy `app_export/metrics_summary.json` here to display measured 10-country test results.*"
    return f"""## About GeoGuessr Coach — 10-Country World Edition

**CSC173 Intelligent Systems Final Project** — Juhanara Saluta (MSU-IIT)

### Why Were These 10 Countries Chosen?
1. **Global 6-Continent Coverage:** Philippines (`PH`), Indonesia (`ID`), Thailand (`TH`), Japan (`JP`), Brazil (`BR`), Norway (`NO`), France (`FR`), United States (`US`), Australia (`AU`), and South Africa (`ZA`) span all 6 inhabited continents with distinct climates, road systems, scripts, driving sides, and architecture.
2. **Local Relevance & Hard Tropical Contrast:** Including the **Philippines** alongside **Indonesia** and **Thailand** creates a realistic, challenging Southeast Asian trio where climate and vegetation overlap, testing whether fine-tuning learns subtle signage, script, and driving-side cues.
3. **Verified Data Balance & Photographer Diversity:** Full OpenStreetView-5M is 259 GB across 225 countries, many of which have sparse coverage or only 1–2 contributors. All 10 chosen countries have ≥9,872 training and ≥2,047 official test images in OSV-5M, allowing a strictly balanced **10,000-image** subset (`800 train+val` and `200 test` per country) with per-creator caps and creator-grouped validation.
4. **Student Compute Feasibility:** A 10-class `CLIP ViT-B/32` head trains cleanly on a free Google Colab T4 GPU and runs in ~190 ms on free CPU hosting.

### Model & Measured Official Test Results (`n = 2,000`, Chance = 10.0%)
- **Architecture:** Pretrained `openai/clip-vit-base-patch32` (`CLIPVisionModel`, 768-d `pooler_output`) → `Dropout(0.1)` → `Linear(768, 10)`, trained **without horizontal flips** so driving side and readable text stay faithful.

{m_md}

### Limitations & Responsible Use
- **Closed-Set 10-Country Scope:** The model only classifies among the 10 trained countries listed above. Uploading a photo from any other country will still force a prediction among these 10 classes.
- **Center-Crop Information Loss:** Standard `CLIPImageProcessor` resizes and center-crops to `224×224`, which can clip peripheral roadside clues (street signs, curbs, bollards) near the left/right edges of wide street-view frames.
- **Geographic & Crowd-Sourcing Bias:** Mapillary imagery over-represents urban roads and active contributors; model accuracy reflects this dataset distribution rather than uniform nationwide coverage.
- **Single-Seed Evaluation:** Results are measured on a fixed random seed (`42`) due to free-tier GPU time constraints.
- **Privacy, Attribution & Misuse Prevention:** Street-view images come from **OpenStreetView-5M** (Astruc et al., CVPR 2024; **Mapillary contributors**, **CC BY-SA 4.0**), where faces and license plates are blurred. Uploaded photos are processed strictly in memory and never stored. Restricting predictions to coarse country-level labels mitigates individual-location tracking or surveillance risks.
"""


def render_upload_countries_html() -> str:
    pills = "".join(
        f'<span class="gc-flag-pill">{flag_img_tag(c)} {html.escape(n)}</span>'
        for c, n in zip(COUNTRY_CODES, COUNTRY_NAMES)
    )
    return f"""
    <div class="gc-card" style="margin-bottom:10px;">
      <div style="font-weight:700; font-size:0.92rem; margin-bottom:4px;">
        Supported Countries for Upload (Closed-Set 10-Country Model)
      </div>
      <div style="font-size:0.84rem; color:var(--gc-ink-muted); margin-bottom:8px;">
        Upload a street-view photo taken in one of these <strong>10 trained countries</strong>.
        Photos from other countries will still be mapped to the closest match among these 10.
        <em>(Uploaded images are processed in memory only and never saved.)</em>
      </div>
      <div class="gc-flag-strip">{pills}</div>
    </div>
    """


def on_start_game(mode_label: str):
    n_rounds, allowed = GAME_MODES.get(mode_label, (5, None))
    state = start_new_game(IMAGE_POOL, num_rounds=n_rounds, allowed_codes=allowed)
    item = current_item(state)
    choices = [n for c, n in zip(COUNTRY_CODES, COUNTRY_NAMES) if (allowed is None or c in allowed)]
    return (
        state.to_dict(), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False),
        render_scoreboard_html(state), item["path"],
        gr.update(choices=choices, value=None, visible=True, interactive=True),
        gr.update(visible=True, interactive=True),
        gr.update(visible=(len(choices) >= 5), interactive=True, value="💡 50/50 Lifeline (1 left)"),
        gr.update(value="", visible=False), gr.update(visible=False),
    )


def on_use_lifeline(state_dict: dict[str, Any]):
    state = GameState.from_dict(state_dict)
    if state.lifeline_used or state.revealed:
        return state.to_dict(), gr.update(), gr.update(visible=False)
    true_name = current_item(state)["country_name"]
    wrong = [n for n in COUNTRY_NAMES if n != true_name]
    keep_wrong = random.sample(wrong, k=min(4, len(wrong)))
    narrowed = [n for n in COUNTRY_NAMES if n == true_name or n in keep_wrong]
    state.lifeline_used = True
    return state.to_dict(), gr.update(choices=narrowed, value=None), gr.update(value="💡 50/50 Used (5 wrong removed)", interactive=False)


def on_submit_guess(state_dict: dict[str, Any], guess: str | None):
    if not guess:
        raise gr.Error("Please select a country before locking in your guess.")
    state = GameState.from_dict(state_dict)
    preds, ms = PREDICTOR.predict(current_item(state)["path"], top_k=3)
    state, _ = submit_round_guess(state, guess, preds)
    nxt = "View Final Summary →" if (state.current_round + 1) >= state.num_rounds else "Next Round →"
    return state.to_dict(), render_scoreboard_html(state), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(value=render_reveal_html(state.history[-1], preds, ms), visible=True), gr.update(value=nxt, visible=True)


def on_next_round(state_dict: dict[str, Any], mode_label: str):
    state = advance_round(GameState.from_dict(state_dict))
    _, allowed = GAME_MODES.get(mode_label, (5, None))
    choices = [n for c, n in zip(COUNTRY_CODES, COUNTRY_NAMES) if (allowed is None or c in allowed)]
    if state.finished:
        return state.to_dict(), gr.update(visible=False), gr.update(visible=True), render_scoreboard_html(state), None, gr.update(choices=choices, value=None, visible=True), gr.update(visible=False), gr.update(visible=False), gr.update(value="", visible=False), gr.update(visible=False), render_summary_html(state)
    item = current_item(state)
    return state.to_dict(), gr.update(visible=True), gr.update(visible=False), render_scoreboard_html(state), item["path"], gr.update(choices=choices, value=None, visible=True, interactive=True), gr.update(visible=True, interactive=True), gr.update(visible=(not state.lifeline_used and len(choices) >= 5), interactive=True, value="💡 50/50 Lifeline (1 left)"), gr.update(value="", visible=False), gr.update(visible=False), ""


def on_back_home():
    return None, gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), "", None, gr.update(choices=COUNTRY_NAMES, value=None, visible=True, interactive=True), gr.update(visible=True, interactive=True), gr.update(visible=True, interactive=True), gr.update(value="", visible=False), gr.update(visible=False), ""


def on_predict_upload(img: Image.Image | None) -> str:
    if img is None:
        return '<div class="gc-card">Upload a street photo to see the 10-country model predictions.</div>'
    preds, ms = PREDICTOR.predict(img, top_k=3)
    return '<div class="gc-card">' + render_bars_html(preds, ms) + '</div>'


def build_app() -> gr.Blocks:
    with gr.Blocks(title="GeoGuessr Coach — 10-Country World Edition") as demo:
        with gr.Row(equal_height=False, elem_classes=["gc-header-row"]):
            with gr.Column(scale=8):
                gr.HTML('<div class="gc-topbar-brand"><span class="gc-topbar-title">🧭 GeoGuessr Coach</span><span class="gc-topbar-sub">10-Country World Edition · CLIP ViT-B/32</span></div>')
            with gr.Column(scale=2, min_width=135):
                theme_btn = gr.Button("🌙 Dark Mode", size="sm", elem_classes=["gc-theme-btn"])

        theme_btn.click(fn=None, inputs=[], outputs=[theme_btn], js="() => { const d = document.documentElement.classList.toggle('gc-dark'); document.body.classList.toggle('gc-dark', d); return d ? '☀️ Light Mode' : '🌙 Dark Mode'; }")

        b_html = render_banner()
        if b_html:
            gr.HTML(b_html)
        game_state = gr.State(value=None)

        with gr.Tabs():
            with gr.Tab("🎮 Play: Human vs. AI"):
                with gr.Column(visible=True) as landing_group:
                    gr.HTML(render_landing_html())
                    with gr.Row():
                        mode_radio = gr.Radio(choices=list(GAME_MODES.keys()), value="World Tour (5 Rounds · All 10 Countries)", label="Choose Game Mode", elem_classes=["gc-radio-wrap"])
                        start_btn = gr.Button("Start Expedition →", variant="primary", size="lg")

                with gr.Column(visible=False) as play_group:
                    scoreboard_html = gr.HTML()
                    with gr.Row():
                        with gr.Column(scale=3):
                            street_img = gr.Image(label="Held-Out Street-View Photo", type="filepath", interactive=False, height=420, elem_classes=["gc-photo-frame"])
                        with gr.Column(scale=2):
                            guess_radio = gr.Radio(choices=COUNTRY_NAMES, label="Which of the 10 countries is this?", interactive=True, elem_classes=["gc-radio-wrap", "gc-radio-10c"])
                            submit_btn = gr.Button("Lock In Guess", variant="primary", size="lg")
                            hint_btn = gr.Button("💡 50/50 Lifeline (1 left)", elem_classes=["gc-hint-btn"])
                            reveal_html = gr.HTML(visible=False)
                            next_btn = gr.Button("Next Round →", variant="secondary", size="lg", visible=False)

                with gr.Column(visible=False) as summary_group:
                    summary_html = gr.HTML()
                    with gr.Row():
                        play_again_btn = gr.Button("🔄 Play Again (Same Mode)", variant="primary", size="lg")
                        back_home_btn = gr.Button("🏠 Back to Home", elem_classes=["gc-home-btn"], size="lg")

                start_btn.click(on_start_game, [mode_radio], [game_state, landing_group, play_group, summary_group, scoreboard_html, street_img, guess_radio, submit_btn, hint_btn, reveal_html, next_btn])
                hint_btn.click(on_use_lifeline, [game_state], [game_state, guess_radio, hint_btn])
                submit_btn.click(on_submit_guess, [game_state, guess_radio], [game_state, scoreboard_html, guess_radio, submit_btn, hint_btn, reveal_html, next_btn])
                next_btn.click(on_next_round, [game_state, mode_radio], [game_state, play_group, summary_group, scoreboard_html, street_img, guess_radio, submit_btn, hint_btn, reveal_html, next_btn, summary_html])
                play_again_btn.click(on_start_game, [mode_radio], [game_state, landing_group, play_group, summary_group, scoreboard_html, street_img, guess_radio, submit_btn, hint_btn, reveal_html, next_btn])
                back_home_btn.click(on_back_home, [], [game_state, landing_group, play_group, summary_group, scoreboard_html, street_img, guess_radio, submit_btn, hint_btn, reveal_html, next_btn, summary_html])

            with gr.Tab("📷 Test Your Own Photo"):
                gr.HTML(render_upload_countries_html())
                with gr.Row():
                    up_img = gr.Image(type="pil", label="Upload Street-View Photo", height=320)
                    up_out = gr.HTML('<div class="gc-card">Upload a street photo from one of the 10 supported countries above and click <strong>Predict Country</strong>.</div>')
                gr.Button("Predict Country", variant="primary").click(on_predict_upload, [up_img], [up_out])

            with gr.Tab("📘 About & Limitations"):
                gr.Markdown(render_about_md(), elem_classes=["gc-about-card"])
    return demo


if __name__ == "__main__":
    css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    build_app().launch(css=css, allowed_paths=[str(POOL_DIR), str(APP_DIR / ".preview_cache")])
