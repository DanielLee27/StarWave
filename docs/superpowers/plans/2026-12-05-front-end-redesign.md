# Front-end Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A cinematic first screen, three scroll scenes and a restyled tool for the StarPulse app, with a pinned readout strip.

**Architecture:** Plain HTML/CSS/JS served by the existing FastAPI app. A new `app/static/scenes.js` owns the first screen, the scenes and the strip; it reuses `SP.Spectrum` from `charts.js` and fetches from `/api/simulate` and a new `/api/results`. `app.js` keeps the tool and reports its current star to the strip.

**Tech Stack:** FastAPI, vanilla JS (canvas + SVG), CSS custom properties, pytest, headless Edge for screenshots.

**Spec:** `docs/superpowers/specs/2026-12-05-front-end-redesign-design.md`

## Global Constraints

- No new JS or Python dependencies; no build step.
- Colour rule unchanged: ink = truth, cobalt = network claim, hatching = no measurement; amber only for the star.
- Tokens: navy `#08142a`, deep `#050b17`, panel `#0c1a33`, ink `#e9eef4`, cobalt `#8eadff`, strip numbers `#a9c0ff`, amber `#e3ab42`, grid `rgba(142,173,255,.08)`.
- Fonts: STIX Two Text (headlines, ν_max, Δν), Archivo (rest; strip numbers at `font-stretch: 80%`, tabular). Sentence case.
- Page is dark only; theme toggle removed.
- Every number on screen comes from `/api/simulate` or `/api/results`; nothing typed in.
- Caveats on scene 3 and "provisional" on the 5% threshold are mandatory copy.
- `prefers-reduced-motion`: no ring animation, scene 1 steps through 27/54/80/180/365, no line draw-in.
- No horizontal scroll at 360 px; first screen stacks under 720 px; strip shows 3 cells under 720 px.

## Review Focus

- Server not running: the existing "can't reach the server" notice shows; scenes show no fake numbers. (Task 3 check.)
- Results file missing: `/api/results` 404; scene 3 shows the message instead of a chart. (Task 1 test, Task 6 check.)
- Network abstains on a strip star: strip cells show "declines" with hatching, never a number styled as a claim. (Task 3.)
- Fast scrolling before prefetch completes: scene 1 shows the nearest loaded length, never blank after the first response. (Task 4.)
- Narrow phone (360 px): no horizontal scroll, strip readable. (Task 8 screenshots.)

---

### Task 1: `/api/results` endpoint

**Files:** Modify `app/server.py`; Test `tests/test_app.py`

**Interfaces:** Produces `GET /api/results` → the JSON object in `outputs/real_val_comparison.json` unchanged; 404 `{"detail": "..."}` naming the file and the command `python scripts/eval_real.py --name real_300` when missing. Module constant `RESULTS_FILE = PROJECT_ROOT / "outputs" / "real_val_comparison.json"`.

- [ ] Write tests `test_results_endpoint_returns_the_file` (when the file exists: `n_stars`, `by_obs_length[i]["obs_days"]` equal the file's) and `test_results_endpoint_404_when_missing` (monkeypatch `server.RESULTS_FILE` to a missing path → 404, detail mentions `eval_real.py`).
- [ ] Run, expect FAIL (404 on the first). Implement. Run `pytest tests/test_app.py -q`, expect pass.
- [ ] Commit.

### Task 2: Dark-only tokens, theme toggle removed

**Files:** Modify `app/static/styles.css` (`:root` block, remove dark-media duplicates), `app/static/index.html` (head theme script, toggle button), `app/static/app.js` (theme functions; keep `redrawAll` for resize).

- [ ] `:root` holds one set of tokens (dark values from Global Constraints, plus existing names `--glass`=navy, `--sheet`=panel, `--ink-2` `#a8b6c5`, `--slate` `#6c8098`, `--rule` `#34475f`, `--rule-soft` `#22334a`, cobalt bands at .34/.15) with `color-scheme: dark`.
- [ ] Remove toggle markup and code; `pytest tests/test_app.py -q` passes; screenshot shows the tool working on navy.
- [ ] Commit.

### Task 3: Nav, first screen and the readout strip

**Files:** Modify `index.html`, `styles.css`; Create `app/static/scenes.js` (loaded after `charts.js`, before `app.js`); Test: extend `test_page_and_static_files_are_served` to include `scenes.js`.

**Interfaces (Produces):**
- `SP.stripCells(data) -> Array<{label, value, unit, kind}>` with `kind` in `"fact" | "net" | "withheld"`; cells: Watched for, Frequency bins, ν_max, Δν, Mass.
- `SP.strip.set(sectionId, cells)`: store cells for a section; the strip renders the cells of the section currently most on screen (IntersectionObserver on elements with `data-strip`).
- `SP.api(body) -> Promise<data>`: POST `/api/simulate` with JSON, shared by scenes.

- [ ] Markup: `<nav class="topbar">` with anchors `#scene-longer`, `#scene-stop`, `#scene-real`, `#tool`, `#method`; `<header class="hero" data-strip>` with star, three rings, SVG spectrum, headline, lede and "Watch a star ring" link to `#scene-longer`; `<div class="strip" aria-label="Readout">`.
- [ ] `scenes.js`: request the default star (ν_max 60, snr 8, white 20, linewidth 0.15, teff 4800, seed 0) at 27 d and 365 d; draw the 365 d `spectrum.model` as the bright line and the 27 d `obs_max` faint; `SP.strip.set("hero", SP.stripCells(d27))`. Ring loop period 4 s (caption: "A real star with ν_max = 60 μHz pulses once every 4.6 hours. Shown sped up.").
- [ ] Strip pins (`position: sticky; bottom: 0`) after the hero; under 720 px only Watched for, Δν and a verdict cell.
- [ ] Topbar solid once `scrollY > 40`.
- [ ] Screenshot 1440×900 and 390×844; compare with mockup "mix 1". Stop the server and reload: server notice visible, no strip numbers. Commit.

### Task 4: Scene 1, watching longer

**Files:** `index.html`, `styles.css`, `scenes.js`

- [ ] `<section id="scene-longer" class="scene" data-strip style="height:300vh">` with a sticky 100vh panel: canvas (`SP.Spectrum`, view `"zoom"`), milestone text block, day counter.
- [ ] Lengths: 27, 33, 40, 47, 54, 66, 80, 104, 135, 180, 256, 365. Prefetch sequentially after the hero renders; keep a `Map(days -> data)`.
- [ ] Progress `p = clamp((-rect.top) / (rect.height - innerHeight), 0, 1)`; `T = 27 * (365/27) ** p`; show the largest loaded length ≤ T (or the smallest loaded if none). Reduced motion: snap T to 27/54/80/180/365 by fifths of p.
- [ ] Milestones: T < 54 → "One TESS sector. The teeth of the comb blur together."; 54 ≤ T < 180 → "A Kepler quarter. The spacing starts to show."; T ≥ 180 → "Half a year and more. Every tooth stands apart." Under each, from data: "Network: Δν = x μHz ± y%".
- [ ] Canvas `aria-label` updated; strip set from the shown data. Screenshots at p = 0, 0.5, 1. Commit.

### Task 5: Scene 2, knowing when to stop

**Files:** `index.html`, `styles.css`, `scenes.js`

- [ ] Section `#scene-stop`, height 200vh, sticky panel, star ν_max 60, snr 2.5, white 120, linewidth 0.2, seed 0.
- [ ] Fetch 27 d; then 40, 54, 80, 180, 365 in order until one answers (`!prediction.abstain`). State 1 for p < 0.5, state 2 after.
- [ ] Copy from data. Abstain: "Here the network declines. Its Δν uncertainty is {σ}%, above the {thr}% it may answer with. Saying 'can't tell' is the right answer." where thr comes from `abstain_reasons` (parse the number before "% threshold"; fallback "5"). Answer: "{T} days in, it commits: Δν = {v} μHz ± {σ}%." If 27 d already answers, state 1 says "This star is answered even at 27 days." Footnote: "The 5% line is provisional; it will be chosen on validation stars before the final test."
- [ ] Screenshots of both states. Commit.

### Task 6: Scene 3, against real stars

**Files:** `index.html`, `styles.css`, `scenes.js`

- [ ] Section `#scene-real` (normal height, `data-strip`). Fetch `/api/results`; on 404 show `detail`.
- [ ] SVG chart: x log 27–365 d, y log median Δν error; lines `baseline.dnu_median_err` (ink at 0.55), `synthetic_only` (cobalt dashed), `finetuned` (cobalt solid), labelled at their right ends. Draw-in via `stroke-dashoffset` once on first intersection (none under reduced motion).
- [ ] Headline from the 27 d row: "At 27 days the classical method is off by {b}%; the network by {f}%."
- [ ] Caveat list (mandatory): {n_stars} validation stars ({n_chunks} chunks); test stars not yet evaluated; fine-tuned numbers slightly optimistic, early stopping used these stars; baseline is lightkurve with default settings; the tool below runs the network trained on simulations only.
- [ ] Strip cells for this section: Validation stars {n}, Chunks {n}, Test stars "not yet evaluated". Screenshot. Commit.

### Task 7: The tool, restyled and reporting to the strip

**Files:** `index.html` (wrap `main` in `<section id="tool" data-strip>` with heading "Try it" and line "Change the star, the noise and the observation length, and watch the network's answer."), `styles.css`, `app.js`

- [ ] In `show(data)`: `SP.strip.set("tool", SP.stripCells(data))`.
- [ ] Restyle: panels `--sheet` with 1px `--rule` borders, Archivo condensed h2s, quiet buttons with hairline borders; nothing removed.
- [ ] `pytest -q` passes; screenshot of the tool. Commit.

### Task 8: Docs, verification, launch

**Files:** `docs/CODE_TEXTBOOK.template.html` (section in the "other scripts/app" chapter: sticky scenes, `T = 27·(365/27)^p`, why prefetch, the strip), rebuild via `scripts/build_study_guide_pdf.py`; `DECISIONS.md` (front-end calls); `README.md` (one line on the page).

- [ ] Screenshots at 1440×900 and 360×780 for every section; check no horizontal scroll (`document.documentElement.scrollWidth <= innerWidth`).
- [ ] `pytest -q` passes. Rebuild docs. Commit locally (push only when Daniel asks).
- [ ] Restart the app server and open http://127.0.0.1:8000.
