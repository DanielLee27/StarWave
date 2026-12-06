# StarPulse

**Sim-to-real spectral regression with calibrated uncertainty and abstention,
validated against published catalogs.**

Red giants ring like bells. From the comb of oscillation peaks in a star's
brightness spectrum come two numbers, ν_max and Δν, and from those the star's
mass and radius. NASA's TESS mission watches most stars for only ~27 days,
where classical methods break down. StarPulse is a 1D CNN ensemble that
estimates ν_max and Δν from short light curves, gives error bars that keep
their promise on unseen stars, and declines to answer when the data cannot
support one.

**Status: first complete pass through Phases 0–5; Phase 6 partly done.** The
model, calibration, abstention rule and the single test-set evaluation exist.
The blind TESS test ran on 14 stars instead of the planned 20 (MAST kept
failing, see below), and the planned scale-up from 300 to 1,500 Kepler stars
is deferred for the same reason. Many choices were made by Claude while
Daniel was away; they are listed for review in `DECISIONS.md`.

![signature figure, test stars](outputs/phase5_test_real_300_checkpoints_wide_finetuned.png)

## The result (42 test stars, never used for any choice)

Everything below was fixed on validation stars first: the model (by a rule
written down before the test run, `DECISIONS.md` E1), the conformal
multipliers and the abstention threshold. The test split was then evaluated
once (`outputs/phase5_TEST_RUN.json`).

Error is the **1σ-equivalent relative error** (68th percentile of |error|),
so it can be compared with the Cramér–Rao bound. 1,057 chunks of 42 stars.

| T (days) | baseline Δν | network Δν, all chunks | network Δν, answered | "relation only" Δν (oracle) | network answers | Δν 68% / 95% coverage | answered chunks > 10% off |
|---|---|---|---|---|---|---|---|
| 27 | 349% | 6.5% | 3.9% | 5.5% | 73% | 68 / 95 | 9.4% |
| 54 | 302% | 3.6% | 2.0% | 5.5% | 80% | 75 / 94 | 3.6% |
| 80 | 104% | 2.2% | 1.8% | 4.6% | 93% | 67 / 98 | 4.7% |
| 180 | 12.5% | 1.0% | 1.0% | 4.3% | 97% | 79 / 96 | 1.3% |
| 365 | 3.2% | 0.8% | 0.7% | 4.0% | 97% | 72 / 100 | 0% |

What this says, plainly:

- **The error bars are honest on unseen stars.** After conformal calibration
  on validation stars, the 95% intervals hold 94–100% of test truths and the
  68% intervals 67–79%. Before calibration the 95% intervals held only ~90%.
- **Abstention works, but the promise is slightly broken at 27 days.** The
  threshold was chosen so that ≤ 5% of answered chunks are > 10% off, pooled
  over lengths. On test the pooled rate is ~6.1%, and at 27 days alone 9.4%.
- **Where the network loses:** at 27 days, over *all* chunks, its Δν (6.5%) is
  worse than applying Δν = 0.26·ν_max^0.77 to the *true* ν_max (5.5%). That
  oracle is not available in practice, but it means that at 27 days the network
  does not clearly read the comb unless it is confident enough to answer.
- **The baseline is weak** (lightkurve's `acf2d` with default settings: no
  detection test, ν_max search stops at ~13.5 μHz), so the size of the gap to it
  is not a fair number. At 365 days it reaches 3.2%, still behind the network.
- **The labels set a floor.** The catalog's own median uncertainty is ~0.4% in
  Δν and ~1.3% in ν_max; the 365-day errors are close to it.
- **Mass** (scaling relations, answered chunks): median error 9.3% at 27 days,
  4–5% from 180 days.
- **42 stars is a small test set**, and chunks of one star are not independent;
  the bands in the figure resample stars.

### Red flag: below the Cramér–Rao bound for ν_max

`CLAUDE.md` says that beating the bound means the training prior is leaking
in. It does, and here is what was found:

1. The network's ν_max error is below the **ordinary** CRB at every length
   (4.2% vs 10% at 27 days). The ordinary bound treats all 11 spectrum
   parameters as unrelated unknowns, but in the simulator the granulation
   timescales scale with ν_max, so the background shape itself reveals ν_max.
   A network that learnt the prior can beat that bound legitimately.
2. The fair reference is the **Bayesian (van Trees) bound**: data Fisher
   information plus the prior's (`fisher.prior_fisher`). The network is still a
   little below it (4.2% vs 5.3% at 27 days, 1.8% vs 1.9% at 365 days).
3. That bound is computed for a *typical simulated* star, whose modes are only
   5–6× its background. For modes 30× the background the Bayesian bound drops
   to 3.2% (27 d) and ~1% (365 d), below the network. Real Kepler giants span
   that range. **Likely benign, not proven**: settling it needs a per-star fit
   of the mode height.

Δν never comes near either bound (the network is 7–15× above it).

### Prior leakage in mass, and the fix that was chosen

Mass is exactly the information the ν_max–Δν relation leaves out, so the
slope of the network's mass against the catalog's measures reliance on the
prior (1 = none). With the original 6% Δν scatter in the training prior the
slope was 0.18 at 27 days and 0.59 at 365 days, and stars whose Δν lies > 12%
from the relation were 6.5% off in Δν even with a full year of data. The real
catalog has 5.6% scatter in its core but heavy tails (2.2% of stars beyond
18%).

Retraining with a **12% prior** (validation stars, fine-tuned):

| | 6% prior | 12% prior (chosen) |
|---|---|---|
| mass slope at 27 / 80 / 365 d | 0.18 / 0.40 / 0.59 | 0.21 / 0.51 / 0.72 |
| Δν error on relation outliers at 180 / 365 d | 6.0% / 6.5% | 2.6% / 1.9% |
| Δν error on typical stars at 27 / 365 d | 2.2% / 0.40% | 2.4% / 0.56% |
| answers (cross-fitted) / answered > 10% off | 81.4% / 5.9% | 81.4% / 5.7% |

Both answer equally often, so the pre-registered tie-break (less prior
reliance) chose the 12% model. Shrinkage is reduced, not gone.

## Calibration and abstention (Phase 4)

![phase 4](outputs/phase4_checkpoints_wide_finetuned.png)

- **Split conformal**, one multiplier per observation length, per target and
  per level (68%, 95%), because Δν residuals have heavy tails (q68 ≈ 1.0 but
  q95 ≈ 2.4). Fitted on the 51 validation stars; validation coverage is
  reported **cross-fitted** over 5 folds of stars so no star grades its own
  calibration. `calibration.json` lives next to the weights and the predictor
  applies it automatically.
- **Abstain** when the calibrated σ(Δν) exceeds the largest threshold that
  keeps ≤ 5% of answered validation chunks > 10% off in Δν (10.0% for the chosen
  model), or when ensemble members disagree by > 3σ, or ν_max leaves 10–250 μHz.
- **Mass and radius** by Monte Carlo with correlated ν_max/Δν errors
  (ρ ≈ 0.27 from validation residuals).
- The solar references (3090 μHz, 135.1 μHz, 5777 K) were **verified**: the
  scaling relations reproduce Yu et al.'s uncorrected masses to ±0.4%.

## Blind TESS test (Phase 6)

![blind TESS test](outputs/tess_blind_checkpoints_wide_finetuned.png)

`scripts/tess_blind.py` predicts ν_max and Δν from a single 27-day TESS sector
and scores them against **Hon et al. 2022, AJ 164, 135 (HD-TESS)**, whose values
come from ≥ 6 months of TESS data. Stars: one random star per log-ν_max bin
(20 bins, seed 0, up to 4 candidates per bin). TESS 2-minute light curves are
averaged onto Kepler's 29.4-minute cadence so the network sees the sampling it
was trained on. Nothing was tuned on these stars; the model, calibration and
threshold are the ones frozen before the Kepler test run.

**14 stars, not 20:** in 6 bins none of the first 4 candidates could be
fetched (39 skipped in all: no SPOC 2-minute light curve, or MAST timeouts and
service errors). 14 stars is a small sample, so read these as indications.

| (14 stars, one sector each) | Network | Classical baseline |
|---|---|---|
| answered | 11 of 14 | – |
| Δν median error, all stars | 4.3% | 78% |
| ν_max median error, all stars | 3.7% | 100% |
| Δν > 10% off | 0 of 11 answered | 11 of 14 |
| Δν inside calibrated 68% / 95% interval | 8 / 11 of 11 answered | – |
| mass median error (answered, vs catalog-scaling mass) | 15% | – |

- The network declined the two lowest-ν_max stars (ν_max ≈ 11–12 μHz, where
  27 days resolves only a few Δν) and the highest (242 μHz, near Kepler's
  Nyquist after binning). Its guesses for those were 4–10% off.
- The numbers are in line with the 27-day Kepler test (answered Δν 1σ 3.9%),
  so the cadence-matching trick seems to transfer. Mass is worse (15% vs 9%),
  partly because the sample is small and mass ∝ Δν⁻⁴ amplifies the 4% errors.
- The classical baseline (lightkurve defaults) fails on 11 of 14 single
  sectors, as on short Kepler chunks.

```powershell
& $py scripts	ess_blind.py --checkpoints checkpoints_wide_finetuned --n-stars 20
```

## Setup

The virtual environment lives outside OneDrive:

```powershell
$py = "C:\Users\danie\.venvs\starpulse\Scripts\python.exe"
& $py -m pip install -e ".[dev,app]"     # already done once
& $py -m pytest                           # 119 tests, about 30 s
```

PyTorch is the CUDA 12.4 build (works on the RTX 4060; everything also runs on CPU).
Set `STARPULSE_MAST_DIR` to keep downloaded FITS files outside OneDrive.

## What to run

| Command (from the project root, with `$py`) | What it does |
|---|---|
| `scripts\run_app.ps1` | The app at http://127.0.0.1:8000: scroll scenes, the simulator tool, and "A real star" (enter a KIC or TIC) |
| `& $py scripts\phase0_see_the_star_ring.py` | Phase 0: KIC 4448777 spectrum and classical estimates |
| `& $py scripts\plot_crb.py` | Cramér–Rao bound versus observation length |
| `& $py scripts\train_synthetic.py [--dnu-scatter 0.12 --out checkpoints_wide --log-dir checkpoints_wide]` | Pre-trains the 5-member ensemble on simulated stars (~25–35 min on the GPU) |
| `& $py scripts\eval_synthetic.py` | Error and coverage on a synthetic hold-out |
| `& $py scripts\build_pilot_dataset.py --n-stars 300 --name real_300` | Downloads Kepler stars, cuts chunks, runs the classical baseline (resumes from `data/raw`) |
| `& $py scripts\finetune_real.py --name real_300 [--source checkpoints_wide --target checkpoints_wide_finetuned --log checkpoints_wide_finetuned/finetune_log.json]` | Fine-tunes on real train stars (~5 min) |
| `& $py scripts\eval_real.py --name real_300` | Uncalibrated baseline vs networks on validation stars (scene 3 of the app) |
| `& $py scripts\calibrate_real.py --checkpoints checkpoints_wide_finetuned` | Phase 4: conformal calibration, abstention threshold, mass/radius, prior-leakage metrics; writes `calibration.json` |
| `& $py scripts\evaluate.py --checkpoints checkpoints_wide_finetuned --split val` | Phase 5 figure on validation stars. `--split test --final` is the one-shot test run (already done; a second run must say `--second-test-run`) |
| `& $py scripts\tess_blind.py --checkpoints checkpoints_wide_finetuned` | Phase 6 blind TESS test |
| `& $py scripts\build_study_guide_pdf.py` | Rebuilds the study guide and code textbook PDFs |

Two documents explain the project: `docs/CODE_TEXTBOOK.html` (the code, file by
file, with excerpts copied from the source) and `docs/STUDY_GUIDE.md` (the
concepts). Figures and JSON tables land in `outputs/`; data and weights are
git-ignored and rebuilt by the scripts above.

## Layout

```
src/starpulse/
  constants.py     units, solar references, Kepler cadence, observation lengths
  simulate.py      synthetic power spectra (PyTorch, batched, differentiable)
  fisher.py        Whittle likelihood, Fisher matrix by autograd, CRB and Bayesian bound
  scaling.py       mass and radius from the scaling relations, Monte Carlo propagation
  data_kepler.py   catalog, download, detrend, chunk, power spectrum
  data_tess.py     Hon et al. 2022 catalog, TESS light curves on Kepler cadence
  splits.py        train/val/test split by star
  baseline.py      classical estimate (lightkurve acf2d)
  features.py      PSD -> log power on a fixed log-frequency grid
  model.py         1D CNN with Gaussian negative log-likelihood
  train.py         synthetic training loop, ensemble, checkpoints
  predict.py       ensemble prediction, calibrated intervals, abstention
  calibrate.py     coverage, PIT, split conformal, cross-fitting, threshold choice
  real_dataset.py  loads real chunks as network inputs, selects one split
  finetune.py      fine-tuning on real train stars with early stopping
app/               FastAPI server + hand-written page
scripts/           runnable entry points
tests/             pytest (simulator, Fisher, scaling, splits, PSD, features, model,
                   calibration, TESS binning, app)
```

## Known problems

- **Small samples**: 200 train / 51 validation / 42 test stars. The 1,500-star
  build is ready to resume (`build_pilot_dataset.py --n-stars 1500 --name
  real_1500`); 310 stars are cached, mostly at low ν_max.
- **Validation stars do triple duty** (early stopping, conformal calibration,
  threshold); validation numbers are cross-fitted, and only the test numbers
  above are clean.
- **The 27-day promise**: answered chunks at 27 days are 9.4% catastrophic on
  test against a pooled 5% target. A per-length threshold would fix that at
  the cost of answering less at 27 days.
- **Weak baseline** (see above); pySYD or a tuned autocorrelation would be fairer.
- **No direct test yet that the network reads the comb** (e.g. scrambling the
  comb and watching Δν).
- **Simulator relations typed from memory** are marked `VERIFY` in
  `simulate.py`; the model form also differs from `CLAUDE.md` §2.1 (no
  separate smooth Gaussian term).
- **Real spectra are high-pass filtered below ~2 μHz; the simulator is not.**
- **The app still uses the synthetic-only weights** (decision T7, left to Daniel).

## Data sources

- Kepler long-cadence light curves from MAST via `lightkurve`.
- Kepler labels: Yu et al. 2018, ApJS 236, 42 (VizieR `J/ApJS/236/42`, table `giants`, 16,094 stars).
- TESS labels: Hon et al. 2022, AJ 164, 135 (VizieR `J/AJ/164/135`, 1,709 stars).
