# Front-end redesign: first screen, three scroll scenes, restyled tool

Date: 2026-12-05. Status: draft for Daniel's approval.

## Intent

Give the StarPulse app the feel of the SpaceX and NASA sites (dark, full-screen,
cinematic, few words per screen) without copying them, and without losing what
makes StarPulse itself: the honesty message and its colour rule (ink is what is
true, cobalt is what the network claims, hatching is "no measurement").

Why: the app is the project's showcase. Someone opening it should understand the
point in under a minute of scrolling, and still be able to play with the full
tool below.

## Goals

- A full-screen first screen (Daniel chose "mix 1", from the mockups in
  `.superpowers/brainstorm/`): navy background with a faint plotting grid fading in
  towards the right, a large glowing red giant on the left with rings pulsing
  out of it, the serif headline on the right, the real simulated spectrum running
  across in front of the star, and a full-width readout strip along the bottom.
- Three scroll scenes between the first screen and the tool (Daniel chose these):
  1. **Watching longer**: the observation grows from 27 to 365 days as you scroll.
  2. **Knowing when to stop**: a faint star is declined at 27 days and answered later.
  3. **Against real stars**: the validation result on real Kepler stars.
- The existing tool, restyled to match, with every current feature still working.
- The readout strip pins to the bottom of the screen after the first screen and
  always describes what is currently on screen.

## Non-goals

- No full scroll story beyond the three scenes (Daniel: "not a full full story").
- No front-end framework, animation library or build step.
- No change to the ML code, the checkpoints, or which network the app runs.
- No SpaceX or NASA assets, logos, fonts or layouts. The feel only.

## Anti-goals (would be a failure even if it works)

- Any scene that overclaims: validation shown as if it were the test result, the
  caveats hidden, the provisional abstention threshold presented as final.
- Motion that makes the page feel slow or fights the user's scrolling.
- Breaking the tool, or numbers on screen that do not come from the real code
  and real result files.

## Approaches considered

1. **Extend the current page in plain HTML/CSS/JS** (chosen, Claude's call; Daniel
   left the how open). New sections in `index.html`, a new `scenes.js`, scroll
   progress computed by a small `requestAnimationFrame` handler, the existing
   `SP.Spectrum` chart reused for the scene canvases. No dependencies; every line
   stays explainable in an interview.
2. GSAP ScrollTrigger from a CDN. Smoother pinning for less code, but a library
   Daniel would have to explain, for effects three sticky sections can do natively.
3. Rebuild in React with a bundler. A rewrite with a toolchain the page does not need.

## Design

### Look (tokens)

| Token | Value | Use |
|---|---|---|
| navy | `#08142a` | page background |
| deep | `#050b17` | edges of the vignette, strip background |
| panel | `#0c1a33` | tool panels |
| ink | `#e9eef4` | truth, text |
| cobalt | `#8eadff` (strip numbers `#a9c0ff`) | the network's claim |
| amber | `#e3ab42` | the star and its rings only |
| grid | `rgba(142,173,255,.08)` | plotting grid |

Fonts stay StarPulse's own: STIX Two Text for headlines and the science
(ν_max, Δν), Archivo for everything else, with Archivo's condensed width (80%)
and tabular figures for the strip numbers. Sentence case everywhere.

The page is dark only. The "Dark plate / Light plate" toggle is removed
(Claude's call: one cinematic look; the charts read their colours from one set
of tokens). Easy to reverse if Daniel wants the light plate back for the tool.

### Navigation

A slim top bar over the first screen: "StarPulse" on the left; "Watching longer",
"When to stop", "Real stars", "Try it", "Method" on the right, each jumping to
its section. Transparent over the first screen, solid navy once scrolled.

### First screen

- Star: CSS radial gradient, partly off the left edge. Three rings expand and
  fade on a loop. A real 60 μHz star pulses once every 4.6 hours (1/ν_max); the
  loop runs a few seconds and a small caption says so. Ring period scales with
  1/ν_max of the displayed star (constant here, since the first screen always
  shows the default star).
- Headline: "How long must you watch a star before you can weigh it?" Lede:
  "A red giant rings like a bell. The line is what that ringing looks like to a
  telescope: a comb of peaks under a hump. Watch for less time and the comb blurs."
  One outlined button, "Watch a star ring", scrolls to scene 1.
- Spectrum line: an SVG drawn from a real `/api/simulate` response for the
  default star (ν_max 60, signal 8×, 27 days): the noiseless model as a bright
  line, the observed 27-day spectrum faint behind it.
- Strip (full width, bottom): Watched for (27 d, "one TESS sector"), Frequency
  bins (μHz), ν_max ± σ, Δν ± σ, Mass ± σ. Network numbers in cobalt, facts in ink.
  If the network abstains the cells show "declines" with the hatch pattern.

### The readout strip

One component, pinned to the bottom of the viewport from the end of the first
screen to the end of the page. Each section tells it what to show:

| On screen | Strip shows |
|---|---|
| First screen, scene 1 | the default star at the current length |
| Scene 2 | the faint star at the current length |
| Scene 3 | 51 validation stars, 1,301 chunks, "test stars not yet evaluated" |
| Tool | the tool's current star and length (mirrors the reading panel) |

On phones (< 720 px) it shows three cells: Watched for, Δν, verdict.

### Scene 1: Watching longer

- A section about 3 screens tall with a sticky full-screen panel inside it.
  Scroll progress p (0 to 1) maps to the observation length
  T = 27 · (365/27)^p days (log scale, like the tool's slider).
- At page load, after the first screen renders, prefetch the default star at
  about 12 lengths from 27 to 365 days (log-spaced, including 27, 54, 80, 180,
  365). Measured: about 50 ms and 23–77 kB per request locally. The panel shows
  the nearest prefetched length at or below T, so scrolling never waits on the server.
- The panel shows the spectrum in the "Oscillations" view (the comb) with the
  network's ν_max band and Δν ruler, using `SP.Spectrum` on its own canvas.
- Text beside it changes at three milestones: 27 d ("One TESS sector. The teeth
  of the comb blur together"), about 80 d ("A Kepler quarter. The spacing appears"),
  365 d ("A year. Every tooth stands apart"). Copy is a draft; numbers in it come
  from the responses.

### Scene 2: Knowing when to stop

- Sticky panel, about 2 screens tall, two states switched at the halfway point.
- Star: ν_max 60, signal 2.5×, photon noise 120, linewidth 0.2 (the tool's
  "Faint and noisy" preset). Checked against the running app today: at 27 days the
  network abstains (Δν uncertainty 8.7% > 5% threshold); at 40 days it answers
  (6.17 μHz ± 4.5%, truth 6.08).
- State 1 (27 d): spectrum with the hatched "withheld" band. Text: "Here the
  network declines. Its Δν uncertainty is 8.7%, above the 5% it may answer with.
  Saying 'can't tell' is the right answer."
- State 2: the first of 40, 54, 80, 180, 365 days at which it answers. Text:
  "40 days in, it commits: Δν = 6.17 μHz ± 4.5%."
- All numbers and the abstain/answer state come from live responses. If a future
  model answers at 27 days, the scene says so instead of pretending.
- A footnote: the 5% threshold is provisional and will be chosen on validation
  stars in Phase 4.

### Scene 3: Against real stars

- New endpoint `GET /api/results` returns `outputs/real_val_comparison.json`
  unchanged (404 with a message if the file is missing; the scene then shows that
  message instead of a chart). Numbers are never typed into the page.
- Chart (SVG): x = observation length (27–365 d, log), y = median Δν error (log).
  Three lines: classical baseline (ink, muted), network trained on simulations
  only (cobalt, dashed), network fine-tuned on real stars (cobalt, solid). The
  lines draw in once when the scene enters; no other motion.
- Headline figure at 27 days from the file: baseline 65% vs fine-tuned 2.4%.
- Caveats shown on the scene, not hidden: 51 validation stars (1,301 chunks); test
  stars not yet evaluated; fine-tuned numbers slightly optimistic (early stopping
  used these stars); the baseline is lightkurve's default settings; the tool
  below runs the simulation-only network.

### The tool

Same layout and behaviour as today, restyled: navy panels with hairline borders,
Archivo condensed headings, the existing dark tokens adjusted to the table
above. Its section heading becomes "Try it" with one line: "Change the star,
the noise and the observation length, and watch the network's answer."

### Motion and accessibility

- `prefers-reduced-motion`: rings static; scene 1 steps through the five mission
  lengths in scroll bands instead of continuously; scene 3 lines appear without
  drawing in.
- Scene canvases keep `role="img"` with an `aria-label` updated to the current
  state (e.g. "Spectrum after 80 days; network Δν 6.01 μHz ± 1.3%").
- Visible keyboard focus on every control; nav links are real anchors.
- No horizontal scroll at 360 px width; the first screen stacks (star on top,
  headline below) under 720 px.

## Files

| File | Change |
|---|---|
| `app/static/index.html` | nav, first screen, three scene sections, strip, tool heading; theme toggle removed |
| `app/static/styles.css` | new tokens, first screen, scenes, strip, restyled tool |
| `app/static/scenes.js` | new: prefetching, scroll progress, scene rendering, strip updates, rings |
| `app/static/app.js` | remove theme toggle; report the tool's star to the strip |
| `app/static/charts.js` | only if a chart needs a colour or size option for the scenes |
| `app/server.py` | `GET /api/results` |
| `tests/` | test for `/api/results` (200 with the file, 404 without) |
| `docs/CODE_TEXTBOOK.template.html` | short section on the front end: sticky scenes, the scroll-to-T mapping, why prefetch |
| `DECISIONS.md` | the calls marked "Claude's call" above |

## Verification

- `pytest` passes (existing app tests plus the new endpoint test).
- Screenshots with headless Edge at 1440×900 and 390×844 of the first screen,
  each scene at its start and end, and the tool; checked by eye.
- With the server stopped, the page shows the existing "can't reach the server"
  notice and nothing pretends to be a result.

## Left to the builder

Exact copy wording (within the drafts above), scene heights, ring timing,
breakpoints, and how the strip's cells animate when values change.
