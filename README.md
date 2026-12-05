# StarPulse

Sim-to-real spectral regression with calibrated uncertainty and abstention:
a neural network that estimates the asteroseismic quantities ν_max and Δν of
red-giant stars from short light curves, says how sure it is, and declines to
answer when the data cannot support one.

**Status: bootstrap.** The code base, a synthetic-only 5-member ensemble, a
12-star Kepler pilot and the interactive app exist. Nothing here is a final
result yet; see "Where things stand" below. The full plan is in `CLAUDE.md`.

## Setup

The virtual environment lives outside OneDrive (so OneDrive does not sync
thousands of package files):

```powershell
$py = "C:\Users\danie\.venvs\starpulse\Scripts\python.exe"
& $py -m pip install -e ".[dev,app]"     # already done once
& $py -m pytest                           # 102 tests, about 30 s
```

PyTorch is the CUDA 12.4 build (works on the RTX 4060; everything also runs on CPU).

## What to run

| Command (from the project root, with `$py`) | What it does |
|---|---|
| `scripts\run_app.ps1` | Starts the app at http://127.0.0.1:8000: a first screen, three scroll scenes (watching longer, knowing when to stop, real-star results) and the interactive tool |
| `& $py scripts\phase0_see_the_star_ring.py` | Phase 0: KIC 4448777 spectrum and classical estimates |
| `& $py scripts\plot_synthetic_examples.py` | Example simulated spectra |
| `& $py scripts\plot_crb.py` | Cramér–Rao bound versus observation length |
| `& $py scripts\train_synthetic.py` | Trains the 5-member ensemble on synthetic stars (about 23 min on the GPU) |
| `& $py scripts\eval_synthetic.py` | Error and coverage on a synthetic hold-out |
| `& $py scripts\fetch_catalog.py` | Downloads the Yu et al. 2018 catalog and prints its columns |
| `& $py scripts\build_pilot_dataset.py --n-stars 12` | Downloads Kepler stars, cuts chunks, runs the classical baseline |
| `& $py scripts\eval_pilot_sim2real.py` | Synthetic-only network on the real pilot chunks |
| `& $py scripts\build_pilot_dataset.py --n-stars 300 --name real_300` | The 300-star dataset (about 80 min; resumes from `data/raw`) |
| `& $py scripts\finetune_real.py --name real_300` | Fine-tunes the ensemble on real train stars (about 5 min on the GPU) |
| `& $py scripts\eval_real.py --name real_300` | Baseline vs synthetic-only vs fine-tuned on validation stars |
| `& $py scripts\build_study_guide_pdf.py` | Rebuilds `docs/STUDY_GUIDE.pdf` from the markdown |

Two documents explain the project:

- `docs/CODE_TEXTBOOK.html` (and `.pdf`): the code, file by file. Each chapter
  gives the idea, then real excerpts with the important lines explained. The
  excerpts are copied from the source by `scripts\build_study_guide_pdf.py`
  (`docs/CODE_TEXTBOOK.template.html` holds the text and the line ranges).
- `docs/STUDY_GUIDE.md` (and `.pdf`): the concepts, in more depth.

Figures and JSON tables land in `outputs/`. Data and model weights are
git-ignored (`data/`, `checkpoints/`) and are rebuilt by the scripts above.

## Layout

```
src/starpulse/
  constants.py     units, solar references, Kepler cadence, observation lengths
  simulate.py      synthetic power spectra (PyTorch, batched, differentiable)
  fisher.py        Whittle likelihood, Fisher matrix by autograd, Cramér–Rao bound
  scaling.py       mass and radius from the scaling relations, Monte Carlo propagation
  data_kepler.py   catalog, download, detrend, chunk, power spectrum
  splits.py        train/val/test split by star
  baseline.py      classical estimate (lightkurve acf2d)
  features.py      PSD -> log power on a fixed log-frequency grid
  model.py         1D CNN with Gaussian negative log-likelihood
  train.py         synthetic training loop, ensemble, checkpoints
  predict.py       ensemble prediction, intervals, provisional abstention
  real_dataset.py  loads real chunks as network inputs, selects one split
  finetune.py      fine-tuning on real train stars with early stopping
app/               FastAPI server + hand-written page (static/scenes.js: first screen,
                   scroll scenes, readout strip; static/app.js: the interactive tool)
scripts/           runnable entry points
tests/             pytest (simulator, Fisher, scaling, splits, PSD, features, model, app)
```

Not written yet: `calibrate.py` (coverage, PIT, conformal) and `evaluate.py`
(signature figure).

## Where things stand

All numbers below are early and come from small samples.

**Phase 0, KIC 4448777 (368 days):** lightkurve gives ν_max = 219.5 μHz and
Δν = 16.91 μHz; the catalog has 220.89 and 17.005 (both within 0.7%).

**Synthetic hold-out (500 simulated stars per length):**

| T (days) | ν_max error | Δν error | Δν error from the prior relation alone | 68% coverage ν_max / Δν |
|---|---|---|---|---|
| 27 | 4.9% | 3.8% | 3.9% | 69 / 73 |
| 54 | 3.2% | 2.1% | 3.8% | 71 / 80 |
| 80 | 2.8% | 1.6% | 3.7% | 73 / 78 |
| 180 | 2.1% | 0.8% | 4.1% | 74 / 82 |
| 365 | 1.6% | 0.5% | 4.2% | 75 / 84 |

Errors are median absolute relative errors. At 27 days the network's Δν is no
better than applying Δν = 0.26 ν_max^0.77 to the true ν_max, so it is not
reading the comb there. The 68% intervals are too wide (over-cover).

**Real Kepler, 293 stars (200 train / 51 validation / 42 test, split by star).**
Validation stars only, 1,301 chunks; the test stars have not been evaluated.
Median absolute relative error in Δν:

| T (days) | chunks | baseline | network, synthetic only | network, fine-tuned | fine-tuned 68% / 95% coverage | fine-tuned >10% off | fine-tuned abstains |
|---|---|---|---|---|---|---|---|
| 27 | 656 | 65% | 2.8% | 2.4% | 68 / 92 | 16% | 51% |
| 54 | 301 | 16% | 1.9% | 1.4% | 65 / 89 | 9% | 29% |
| 80 | 199 | 8.3% | 1.3% | 1.1% | 68 / 89 | 9% | 20% |
| 180 | 98 | 1.9% | 0.8% | 0.7% | 71 / 88 | 6% | 8% |
| 365 | 47 | 0.9% | 0.8% | 0.5% | 64 / 92 | 4% | 6% |

![validation comparison](outputs/real_val_comparison.png)

- The synthetic-only network's 68% intervals cover only 56–61% on real stars;
  fine-tuning brings that to 64–71%. The 95% intervals still under-cover.
- The fine-tuned numbers are slightly optimistic: early stopping picked the
  best step on these same validation stars.
- The baseline is lightkurve with default settings (no detection test, ν_max
  grid stops at about 13.5 μHz), so the size of the gap is not yet a fair number.
- The ν_max–Δν relation applied to the catalog ν_max gives 4.5% on these stars,
  so the network is doing better than the relation alone.
- Catalog label uncertainty is about 0.4% (Δν) and 1.3% (ν_max): the 365-day
  errors are at that floor.
- 51 stars; chunks of one star are not independent.

## Known problems to resolve

- **Prior leakage.** With one ensemble member the app showed a stated ν_max
  uncertainty below the Cramér–Rao bound (0.69× at 27 days). The network leans
  on the ν_max–Δν relation in its training prior. This is the red flag
  described in `CLAUDE.md` and has not been investigated yet.
- **The Cramér–Rao bound is optimistic.** The simulated comb is perfectly
  regular (no mixed modes, no curvature), and the mean model ignores the
  spectral window of a finite time series, which matters at 27 and 54 days.
- **Simulator priors are unverified.** Every empirical relation typed from
  memory is marked `VERIFY` in `simulate.py` and must be checked against its paper.
- **Model form differs from `CLAUDE.md` §2.1.** The code attenuates granulation
  too and has no separate smooth Gaussian term; the envelope only sets mode heights.
- **Real spectra are high-pass filtered below about 2 μHz; the simulator is not.**
- **Abstention thresholds are placeholders**, not chosen on validation.
- **Solar reference values** have not been checked against Yu et al. 2018.

## Data sources

- Kepler long-cadence light curves from MAST via `lightkurve`.
- Labels: Yu et al. 2018, ApJS 236, 42 (VizieR `J/ApJS/236/42`, table `giants`, 16,094 stars).
