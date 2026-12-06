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

## Phase 4 and the scale-up (overnight session, 2026-12-06)

Daniel asked Claude to work through the next steps without questions and to
list every decision for review in the morning. **Every row below is Claude's
call and open to change.** The ones marked **REVIEW** matter most.

### Branches and process

| # | Decision | Reason |
|---|---|---|
| G1 | Local `main` fast-forwarded to `frontend-redesign` (all 8 plan tasks committed, 102 tests passing); **not pushed** | Closes the front-end work without publishing anything. Push with `git push origin main`, or undo with `git branch -f main origin/main`. **REVIEW** |
| G2 | Phase 4 work is on a new branch `phase-4-calibration`, committed locally, not pushed | One branch per phase, as before |
| G3 | The stray blank line at the top of `CLAUDE.md` is left uncommitted | The tool refused to discard it; it is harmless |
| G4 | **Test stars not touched.** Phase 5 (the single test run) is left for Daniel | The thresholds below should be reviewed before the one-shot test run |

### Calibration (`calibrate.py`, `scripts/calibrate_real.py`)

| # | Decision | Reason |
|---|---|---|
| P1 | Calibration set = the validation stars | The only stars left that are not training or test. They were also used for early stopping (T4), so every validation number is cross-fitted (P3). **REVIEW** |
| P2 | Split conformal on \|z\|, **one multiplier per level (68%, 95%), per target and per observation length** | Δν residuals have heavy tails (q68 ≈ 1.0 but q95 ≈ 2.4), so one rescaled σ cannot fix both levels; per-length so the coverage panel's promise holds at each length. Cost: the 365-day multiplier rests on 47 chunks. Alternative: pool lengths. **REVIEW** |
| P3 | Honest validation numbers by **5-fold cross-fitting over stars**: each fold calibrated (and its abstention threshold chosen) using the other four | Avoids grading the calibration on the stars that set it. The saved calibration uses all validation stars |
| P4 | Calibration saved as `calibration.json` **inside the checkpoint folder**; `load_predictor` applies it automatically. Lengths between 27 and 365 d interpolate the multiplier in ln T, outside are held flat | A calibration belongs to the weights it was fitted for. No file = old behaviour |
| P5 | `dnu_rel_sigma` (and `numax_rel_sigma`) now report the **calibrated 68% half-width** | The abstention rule and the app's mass/radius draw both use it, so both inherit honest widths |
| P6 | Abstention: answer only if calibrated σ(ln Δν) ≤ threshold; threshold = the **largest** for which ≤ 5% of answered validation chunks are > 10% off in Δν; one threshold for all lengths | 10% in Δν ≈ 40% in mass, a useless answer. "Largest" answers as often as the promise allows. Alternatives: a fixed precision target (σ ≤ 5%), per-length thresholds, or a target on mass error. **REVIEW** |
| P7 | The "members disagree by > 3σ" and "ν_max outside 10–250 μHz" rules are kept but not tuned | Disagreement fires on 0 fine-tuned validation chunks (7 for the synthetic-only one); it costs nothing as an out-of-distribution guard |
| P8 | Mass/radius Monte Carlo: ln ν_max and ln Δν drawn as a **correlated** Gaussian pair (ρ from validation residuals, 0.27), T_eff held at the catalog value | ρ > 0 shrinks the mass error (Var ln M = 9σ²ν + 16σ²Δν − 24ρσνσΔν). T_eff fixed because the comparison mass uses the same T_eff. Supersedes A2 for the evaluation; the app still draws independently. **REVIEW** |
| P9 | Comparison mass/radius = scaling relations on the catalog ν_max, Δν, T_eff | Verified equal to Yu et al.'s `NoCorM`/`NoCorR` to ±0.4%; a fit to their table recovers ν_max,☉ = 3090.0 and Δν,☉ = 135.10. The solar references in `constants.py` are therefore **verified** |
| P10 | Both ensembles calibrated. The app keeps the synthetic-only weights (T7 unchanged) but now shows calibrated bands and the chosen threshold (8.1%); the scene-2 footnote says so when calibrated | Scene 2's story still holds: the faint star is declined at 27 d (10.5% > 8.1%) and answered from 40 d |
| P11 | `eval_real.py` (scene 3, `/api/results`) still reports the **raw** networks and the provisional rule | Its numbers are the uncalibrated comparison; calibrated numbers live in `outputs/phase4_*.json`. **REVIEW** whether scene 3 should show calibrated coverage |
| P12 | Prior-leakage measures added to the Phase 4 report: slope of ln M(network) on ln M(catalog), and Δν error on "relation outliers" (catalog Δν > 12% from 0.26 ν_max^0.77) vs typical stars | Mass is exactly the information the ν_max–Δν relation leaves out, so the slope measures prior reliance directly |

### Phase 5 and 6 (same night; Daniel asked for them to be finished too)

**Pre-registered before any wide-prior or test result was seen (2026-12-06, ~03:30 local).**

| # | Decision | Reason |
|---|---|---|
| E1 | **Final model rule.** Candidates: `checkpoints_finetuned` (6% Δν prior) and `checkpoints_wide_finetuned` (12% prior), both fine-tuned on the same 300-star training stars. Pick the one that **answers more often** on validation (cross-fitted, pooled over lengths) while its answered chunks stay ≤ 6% > 10% off in Δν. If the answer rates differ by < 3 percentage points, pick the one with the **higher mean mass slope** (less reliance on the prior) | Answering often while keeping the error promise is the project's goal; prior reliance is the tie-break because it is the known flaw. Fixed in advance so the test run cannot influence it |
| E2 | The test split is evaluated **once**, with the chosen model, on `real_300` (42 test stars). `scripts/evaluate.py` refuses a second test run unless `--second-test-run`, and logs every test run in `outputs/phase5_TEST_RUN.json` | CLAUDE.md: run once on test. **REVIEW**: Daniel asked for this tonight; if he would have chosen differently, any later test run must be reported as a second run |
| E3 | The 1,500-star scale-up is **deferred**: MAST slowed to ~25 s per request and then refused requests; only 310 of 1,500 stars were cached, almost all with ν_max < 40 μHz. A dataset built from those would be lopsided | Phase 5 on 300 stars is honest; a biased bigger sample is not. Resume with `STARPULSE_MAST_DIR=<folder outside OneDrive> python scripts/build_pilot_dataset.py --n-stars 1500 --name real_1500` (resumes from `data/raw`) |
| E4 | Signature-figure error = **68.27th percentile of \|relative error\|** (1σ equivalent), with medians also reported | The CRB is a 1σ bound; a Gaussian's median \|error\| is only 0.67σ, so medians would flatter the network against the bound |
| E5 | CRB in the figure = median over evaluated stars of the marginal CRB of a typical simulated star at each star's catalog ν_max and Δν | Per-star parameters other than ν_max, Δν are not known for real stars |
| E6 | Bands on the network curve: 16–84% from resampling **stars** (300 draws) | Chunks of one star are not independent |
| E7 | Baseline answers that are missing count as infinitely wrong in its error percentiles | Silent failures must not flatter the baseline (CLAUDE.md §8) |
| E8 | TESS blind test labels: **Hon et al. 2022 (HD-TESS), VizieR J/AJ/164/135**, ν_max and Δν from ≥ 6 months of TESS. Column names read from VizieR | Published, bright stars (fair for one 27-day sector). Found by search, not invented |
| E9 | TESS stars: one random star per log-ν_max bin (20 bins, seed 0); next candidate if no SPOC 2-minute data; nothing tuned on them | Random, not brightest-per-bin, so the test is not made easy |
| E10 | TESS 2-minute light curves are **averaged onto Kepler's 29.4-minute cadence** before the usual detrend → Lomb–Scargle → features | Same Nyquist, bin grid and attenuation as the training data, with no network change |
| E11 | The app gets `GET /api/star` (KIC or TIC → MAST → same processing → prediction, mass/radius, catalog values) and an "A real star" section. It says when a Kepler star is one of our train/val/test stars. Teff from the catalog, else 4800 K and the reply says so | The Phase 6 demo spec. Uses the app's weights (still synthetic-only, T7) |
| E12 | `STARPULSE_MAST_DIR` environment variable chooses where FITS files are downloaded | 558 MB of FITS already sit in OneDrive; new downloads can go elsewhere |

**Outcomes (recorded after the runs).**

| # | Decision / outcome | Reason |
|---|---|---|
| E13 | Rule E1 applied on validation: both models answer 81.4% (cross-fitted), answered > 10% off 5.9% (6% prior) vs 5.7% (12% prior); difference < 3 points, so the tie-break decided: mean mass slope 0.40 vs **0.49 → `checkpoints_wide_finetuned` is the final model** (threshold 10.0%) | As pre-registered |
| E14 | Test run done once (2026-12-06 08:34 UTC), logged in `outputs/phase5_TEST_RUN.json` | E2 |
| E15 | Added the **Bayesian (van Trees) bound** (`fisher.prior_fisher`) to the signature figure, after the validation dry run showed the network below the ordinary CRB for ν_max | CLAUDE.md asks to investigate a CRB violation. The prior relations are linear in log parameters with Gaussian scatter, so their information is a sum of rank-one terms. Decided before the test run. **REVIEW** the relation list against `simulate.sample_prior` |
| E16 | The remaining ν_max violation of the Bayesian bound is reported as **unresolved, likely mode strength** (typical simulated star: modes 5–6× background; at 30× the bound falls below the network) | Not proven without per-star fits; say so rather than explain it away |
| E17 | `tess_blind.py` times out a hung MAST request after 90 s and moves to the next candidate (max 4 per bin). The run finished in the morning with **14 of 20 bins filled**; I reported the 14 rather than drawing extra candidates after seeing results | Never invent results; refilling bins after looking would bend the pre-set sampling rule. **REVIEW**: a rerun with more tries per bin is fine if you want 20, as long as it's reported as such |
| E18 | All download processes were stopped when MAST started refusing requests | Reduce load on a struggling public service |
