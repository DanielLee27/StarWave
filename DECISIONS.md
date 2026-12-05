# Decisions

`CLAUDE.md` says Daniel decides every design choice. For the bootstrap session
(2026-12-01) Daniel asked Claude to decide alone and report. Every entry below
was therefore **made by Claude and is open to change**. Entries marked
**REVIEW** are the ones most worth a second look.

## Project setup

| # | Decision | Reason |
|---|---|---|
| S1 | Virtual environment at `C:\Users\danie\.venvs\starpulse`, not in the repo | The repo is inside OneDrive, which would sync several GB of packages |
| S2 | PyTorch CUDA 12.4 build | An RTX 4060 is available; the code still runs on CPU |
| S3 | Spec file renamed to `CLAUDE.md` | The spec asks for this, and Claude Code then loads it automatically |
| S4 | `src/` layout, installed with `pip install -e .` | Tests and scripts import the same package |
| S5 | Units fixed in `constants.py`: μHz, ppm²/μHz, days | One place, so the simulator and the real pipeline cannot disagree |
| S6 | Demo app is FastAPI + a hand-written page, not Streamlit/Gradio | Needed for a custom interactive design. **REVIEW** (the spec names Streamlit or Gradio) |

## Simulator (`simulate.py`)

| # | Decision | Reason |
|---|---|---|
| M1 | Written in PyTorch, batched, parameters as a dict of tensors | The same code gives training data and, through autograd, the Fisher matrix |
| M2 | `P = W + η²·(B + modes)`; the Gaussian envelope sets mode heights and there is no separate smooth Gaussian term | Closer to how modes actually appear. **REVIEW**: differs from the formula in `CLAUDE.md` §2.1 |
| M3 | Modes l = 0, 1, 2 over 13 radial orders, no mixed l=1 modes | Mixed modes are out of scope; this is a known sim-to-real difference |
| M4 | ν_max log-uniform in 10–250 μHz; Δν from the Stello relation with 6% scatter | Covers the long-cadence range; scatter stops the network from just memorising the relation (it still leans on it, see README) |
| M5 | Mode height drawn as 1–30× the local background | Covers obvious to barely visible oscillations |
| M6 | Granulation, envelope width, ε, small separations and visibilities use literature relations typed from memory | **REVIEW**: each is marked `VERIFY` in the code and must be checked against the paper |
| M7 | The central radial order is rounded and detached from autograd | The set of orders is treated as fixed when differentiating |

## Cramér–Rao bound (`fisher.py`)

| # | Decision | Reason |
|---|---|---|
| F1 | Forward-mode autodiff (`torch.func.jacfwd`) | 11 parameters against thousands of bins; agrees with reverse mode and finite differences |
| F2 | Derivatives with respect to ln(parameter), except ε | The bound is then directly a relative error |
| F3 | Marginal bound with all 11 parameters free by default | The nuisance parameters are unknown in practice |
| F4 | Bins below 1 μHz excluded | Real data are high-pass filtered there |
| F5 | Fisher matrix rescaled to unit diagonal before inversion; pseudo-inverse with a warning only if singular | Numerical safety without changing the result |
| F6 | `typical_star(numax)` = median of 2001 prior draws | Avoids a second copy of the prior formulas |

## Real data (`data_kepler.py`, `splits.py`, `baseline.py`)

| # | Decision | Reason |
|---|---|---|
| D1 | Catalog: VizieR `J/ApJS/236/42/giants`, columns renamed through an explicit map that fails loudly if a column is missing | Column names were read from the file, not assumed |
| D2 | PDCSAP flux, each quarter divided by its median | Removes instrument systematics and quarter-to-quarter jumps |
| D3 | First 4 consecutive quarters from Q2 on | Q0/Q1 are short; Q2–Q5 gives one 365-day chunk |
| D4 | Detrend with a Gaussian running mean, σ = 2 days, per quarter | Its response never exceeds 1 and keeps ≥ 5 μHz within 1%. lightkurve's `flatten()` was measured to boost 3–5 μHz power by about 25%. **REVIEW**: power below 2 μHz is suppressed and the simulator does not model that |
| D5 | Outliers clipped at 5 robust σ after detrending | Standard |
| D6 | Non-overlapping chunks; reject below 80% duty cycle | A gappy chunk is not a fair "T days of data" |
| D7 | Lomb–Scargle on the grid k/T up to 283.2 μHz, one-sided, normalised so the integral equals the variance | Bin-for-bin the same grid and units as the simulator (tested) |
| D8 | Split by star 70/15/15. Each star draws one uniform number from a generator seeded with `[seed, kic]`; below 0.70 is train, below 0.85 is val, else test | No star in two splits (tested), and a star's split never changes when more stars are added (tested). The fractions are only approximate: 300 stars gave 200/51/42 |
| D9 | Baseline = lightkurve `acf2d` with default settings | Reproducible and not tuned by us. **REVIEW**: it never reports "no detection" and cannot find ν_max below about 13.5 μHz, so it is a weak baseline at low ν_max; options are a custom grid or pySYD |
| D10 | Baseline failures are recorded, and a ">10% off" rate is reported next to the failure rate | The failure rate alone is 0 because the method always answers |
| D11 | Star selection: one random star per log-ν_max bin, catalog must list ≥ 12 quarters | Even coverage in ν_max; avoids stars without 4 consecutive quarters |

## Network (`features.py`, `model.py`, `train.py`, `predict.py`)

| # | Decision | Reason |
|---|---|---|
| N1 | Input: log10 power on 2048 log-spaced points, 1–283 μHz; power (not log power) is averaged inside each bin | Averaging power is unbiased; averaging logs biases by an amount that depends on T. **REVIEW**: 40% of the grid lies below 10 μHz; starting at 3 μHz or using 4096 points may be better |
| N2 | Each spectrum has its median log power subtracted | Removes units, keeps peak-to-background contrast |
| N3 | Second input channel with the grid position | Convolutions do not know where they are, and ν_max is a position |
| N4 | 6 conv blocks (kernel 7, GroupNorm, ReLU, MaxPool), 507k parameters | Small; GroupNorm because each batch has one observation length |
| N5 | Final pooling keeps 8 frequency segments instead of 1 | Better validation loss in a trial (−1.57 vs −1.43). **REVIEW**: departs from "global pooling" in the spec |
| N6 | Outputs: mean and log-variance of normalised ln ν_max and ln Δν; Gaussian NLL written out by hand | As in the spec |
| N7 | Fresh synthetic stars every step, simulated on the GPU; one observation length per batch | Unlimited data, no disk cache needed |
| N8 | 9000 steps × 128 stars per member, AdamW, warm-up + cosine; final weights kept | Fits a 25-minute budget; no model selection on validation. **REVIEW**: the loss was still falling |
| N9 | Ensemble of 5; total variance = mean of member variances + variance of member means | Law of total variance |
| N10 | Abstain if σ(ln Δν) > 0.05, members disagree by > 3σ, or ν_max is outside 10–250 μHz | **PROVISIONAL**: thresholds must be chosen on validation in Phase 4 |
| N11 | No échelle/autocorrelation channel yet | Left for Daniel (spec says decide in Phase 3) |

## Fine-tuning (`real_dataset.py`, `finetune.py`)

Chosen by Claude while Daniel was away; every row is open to review.

| # | Decision | Reason |
|---|---|---|
| T1 | Start from the synthetic weights, learning rate 2e-4 (a tenth of the pre-training peak, 2e-3), 2,000 steps | Small steps keep what was learnt on synthetic data |
| T2 | Each batch is 64 real + 64 fresh synthetic stars | Rehearsal: 200 real stars alone are easy to memorise. **REVIEW**: the 50/50 ratio was not tuned |
| T3 | Real chunks are drawn with equal weight per observation length | There are 15× more 27-day chunks than 365-day ones |
| T4 | Early stopping: keep the step with the best NLL on real validation stars, checked every 100 steps | Validation loss rises after 400–1,000 steps (overfitting). **REVIEW**: this makes validation numbers slightly optimistic; the test stars give the clean number |
| T5 | Fine-tuned weights go to `checkpoints_finetuned/`; `checkpoints/` is untouched | Both networks can be compared, which measures the sim-to-real gap |
| T6 | `eval_real.py` accepts only `--split train` or `val` | The test stars are for the single run in Phase 5 |
| T7 | The app still loads `checkpoints/` (synthetic only) | Not switched without Daniel's decision |

Note: `outputs/real_300.json` is the baseline table over all 293 stars,
test stars included. Nothing was chosen from it.

## App (`app/`)

| # | Decision | Reason |
|---|---|---|
| A1 | Noise is one fixed white series per seed, so a longer observation extends the same realisation | Dragging the observation length looks like watching the same star for longer |
| A2 | Mass and radius by Monte Carlo with ν_max and Δν independent and T_eff exact | The predictor reports no correlation. **REVIEW** |
| A3 | A stub predictor is used only when no trained model exists, and the page says so | Never show placeholder numbers as results |
| A4 | The Δν ruler on the spectrum is anchored to the true central radial mode | The network does not estimate the comb's phase (ε) |

### Front-end redesign (2026-12-05)

Daniel chose the look (first screen "mix 1": the star, serif headline, readout
strip along the bottom), the three scroll scenes, and keeping the tool. The
design is in `docs/superpowers/specs/2026-12-05-front-end-redesign-design.md`.
The rows below are Claude's calls.

| # | Decision | Reason |
|---|---|---|
| F1 | Plain HTML/CSS/JS, no framework or animation library | Every line stays explainable; three sticky sections do not need a library |
| F2 | The page is dark only; the light/dark toggle was removed | One look; the charts read their colours from one set of tokens. **REVIEW** if the light plate is wanted back |
| F3 | Scene 3 numbers come from `/api/results` (the file `eval_real.py` writes), never typed into the page | The page cannot disagree with the result file |
| F4 | Scene 3 shows both networks, but the tool still runs the simulation-only one; the scene says so | Switching the tool to the fine-tuned weights is a separate choice (T7). **REVIEW** |
| F5 | Scene 2 builds its sentences from live responses and calls the 5% threshold provisional | If a retrained model stops declining the faint star, the page reports that instead of the old story |
| F6 | Scroll position maps to observation length as T = 27·(365/27)^p | Equal scrolling gives an equal factor in frequency resolution |
| F7 | Chart colours: slate for the classical method, two blues (dashed and solid) for the networks, with direct labels | Checked for colour-blind separation; blue keeps meaning "the network's claim" |
| F8 | Rings pulse every 4 s; the caption says a real 60 μHz star takes 4.6 hours | Visible motion, stated honestly as sped up |
