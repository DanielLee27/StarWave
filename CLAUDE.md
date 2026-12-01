# Project C — StarPulse: Honest Asteroseismology from Short Observations

> **How to use this file:** Put it in the root of a new repo as `CLAUDE.md` (or keep the name and tell Claude Code "read C_asteroseismology_PROJECT.md first").
> It is written for two readers: **Daniel** (the builder, strong in math, still learning to code) and **Claude Code** (the assistant).

---

## 0. Instructions for Claude Code (read first)

You are helping Daniel build a portfolio project he must be able to **explain line by line in a job interview**. Follow these rules:

1. **Teach while you build.** Before each new file or function, explain in 2–4 sentences what it does and why. After each phase, write a short entry in `LEARNING.md`: what was built, key concepts, and 3 questions Daniel should be able to answer.
2. **Small steps.** One function or module at a time. No 500-line dumps. Run it, show the output, then move on.
3. **Daniel decides.** At every design choice (architecture, loss, split, thresholds), present 2–3 options with trade-offs and let him choose. Record the decision in `DECISIONS.md`.
4. **Verify, don't assume.** Library APIs change (lightkurve, astropy, etc.). Check signatures in the installed version. **Never invent catalog column names.** Load the file and print the columns first.
5. **Honesty over accuracy.** The point of the project is honest, calibrated uncertainty. Never tune on the test set. Never report a result without its baseline.
6. **Tests.** Add `pytest` tests for the simulator, the scaling relations, and the data splitting (no star appears in two splits).
7. **Commit at the end of each phase** with a clear message.
8. Keep compute small. Everything should run on a laptop CPU or free Colab GPU.

---

## 1. The problem in one paragraph

Stars like the Sun and red giants **ring like bells**: turbulent convection near the surface excites sound waves inside the star. Those oscillations make the star's brightness flicker by tiny amounts. In the **power spectrum** of the brightness time series they show up as a comb of peaks under a bell-shaped hump. Two numbers summarize the comb:
- **ν_max**: frequency where the oscillations are strongest (center of the hump)
- **Δν**: spacing between consecutive peaks (the "large frequency separation")

From ν_max, Δν and the star's temperature, **scaling relations** give the star's **mass and radius**. That's how astronomers weigh stars.

**The catch:** with NASA's Kepler mission (4 years of data per star), classical methods measure these well. But NASA's TESS mission, which covers almost the whole sky, usually watches a star for only **~27 days**. With a short time series the frequency resolution is coarse (resolution ≈ 1/T), noise dominates, and classical methods fail or give overconfident answers, especially for low-ν_max red giants.

**This project:** build a neural network that estimates ν_max and Δν (and then mass and radius) from **short** light curves, with **calibrated uncertainty**, and that **abstains** when the data can't support an answer. Then prove, honestly, where it beats the classical method and where it doesn't.

### Research question
> How does the accuracy and calibration of Δν/ν_max estimates degrade as the observation length shrinks from years to weeks? Does a neural estimator with calibrated uncertainty stay honest where classical methods break, and how close does it get to the theoretical limit (Cramér–Rao bound)?

### Signature figure (the one plot the whole project builds toward)
x-axis: observation length (27, 54, 80, 180, 365 days, log scale). y-axis: relative error in Δν (and ν_max). Three curves:
1. Classical autocorrelation method (baseline)
2. Daniel's neural network (with error bars)
3. Cramér–Rao lower bound (best possible unbiased precision)

Plus a second panel: **coverage** (does the 68%/95% interval contain the true value 68%/95% of the time?) vs observation length.

> If the network ever beats the Cramér–Rao bound, that's a **red flag**: the training prior is leaking in. Investigate it, and say so in the README.

---

## 2. Physics background (Daniel: you should be able to derive/explain all of this)

### 2.1 Power spectrum model
The power spectral density (PSD) of a red giant light curve is modeled as:

```
P(ν) = W + B(ν) + η(ν)² · [ G(ν) + Σ_modes L(ν) ]
```
- `W`: white (photon) noise level
- `B(ν) = Σ_i a_i / (1 + (ν/b_i)^4)`: granulation background (Harvey-like profiles, usually 2 components)
- `G(ν)`: Gaussian envelope `H · exp(-(ν - ν_max)² / (2σ_env²))`, which sets the height of the modes
- `L(ν)`: Lorentzian mode profiles at frequencies from the **asymptotic relation**
  `ν_{n,l} ≈ Δν (n + l/2 + ε) − δν_{0l}`
- `η(ν) = sinc(π ν / (2 ν_Nyq))`: attenuation from finite sampling (cadence)

**Noise statistics (important for the math):** the observed periodogram at each frequency bin is the model times an exponential random variable: `P_obs(ν_k) = P(ν_k) · E_k`, with `E_k ~ Exp(1)` (χ² with 2 degrees of freedom divided by 2). This gives the **Whittle likelihood**:

```
log L(θ) = − Σ_k [ ln P(ν_k; θ) + P_obs(ν_k) / P(ν_k; θ) ]
```

### 2.2 Useful empirical relations (for priors and sanity checks)
- `Δν ≈ 0.26 · ν_max^0.77` (μHz), from Stello et al. 2009. Use it to sample realistic (ν_max, Δν) pairs with scatter.
- Granulation timescale and amplitude also scale with ν_max (look up Kallinger et al. 2014 for relations; verify before using).

### 2.3 Scaling relations (mass and radius)
```
R / R☉ ≈ (ν_max / ν_max,☉) · (Δν / Δν,☉)^(-2) · (T_eff / T_eff,☉)^(1/2)
M / M☉ ≈ (ν_max / ν_max,☉)^3 · (Δν / Δν,☉)^(-4) · (T_eff / T_eff,☉)^(3/2)
```
Solar reference values commonly used: ν_max,☉ ≈ 3090 μHz, Δν,☉ ≈ 135.1 μHz, T_eff,☉ ≈ 5777 K. **Verify against the catalog paper you use.** Different papers use slightly different references, and mixing them causes systematic errors.

Note the exponents: mass ∝ Δν⁻⁴. A 2% error in Δν becomes ~8% in mass. **Error propagation is part of the story.**

### 2.4 Cramér–Rao bound (Daniel's math edge)
From the Whittle likelihood, the Fisher information matrix is:
```
F_ij = Σ_k (∂P_k/∂θ_i)(∂P_k/∂θ_j) / P_k²
```
The CRB on parameter i is `sqrt((F⁻¹)_ii)`. **Compute the derivatives with PyTorch autograd** through the simulator mean model, which is a nice use of autodiff beyond training. As the time series gets shorter there are fewer frequency bins (bin width = 1/T), so the information drops. Show how.

---

## 3. Data

| What | Source | Notes |
|---|---|---|
| Kepler long-cadence light curves (~29.4 min cadence, Nyquist ≈ 283 μHz) | MAST via `lightkurve` (`search_lightcurve(..., mission="Kepler")`) | Red giants have ν_max ≈ 10–250 μHz, so long cadence is fine |
| "Ground truth" ν_max, Δν for ~16,000 Kepler red giants | **Yu et al. 2018, ApJS 236, 42** (VizieR) | Measured from ~4 years of data, so treat as truth for short chunks. Load it and print the columns first. |
| Effective temperatures | Included in or cross-matched with the catalog (check), or APOGEE/APOKASC | Needed for mass/radius |
| TESS light curves (showcase on real targets) | MAST via `lightkurve` (`mission="TESS"`) | For the final "blind predictions" demo |
| Classical baseline | `lightkurve` seismology module (`periodogram.to_seismology()`, `estimate_numax()`, `estimate_deltanu()`) and/or `pySYD` | Verify the API in your installed version |

**Download budget:** don't download all 16k stars × 17 quarters. Start with **~300 stars**, then scale to **~1,500**. For each star, download **3–4 consecutive quarters** (~270–360 days). That's enough to cut chunks of 27–365 days. The catalog value (from 4 years) is the label.

---

## 4. Method

### 4.1 Two kinds of training data
1. **Synthetic spectra** (unlimited, perfect labels): sample θ = (ν_max, Δν, ε, background params, white noise, mode height/linewidth) from realistic priors, build P(ν) with the model in §2.1, then multiply by Exp(1) noise. Simulate different observation lengths by changing the frequency grid resolution (bin width = 1/T).
2. **Real truncated Kepler data** (real noise, catalog labels): cut each star's light curve into chunks of 27/54/80/180/365 days and compute each chunk's PSD (Lomb–Scargle, normalized consistently).

Plan: **pretrain on synthetic, fine-tune and evaluate on real.** Measuring the **sim-to-real gap** (synthetic-only model tested on real chunks) is itself a result.

### 4.2 Input representation
- Compute the PSD, convert it to **log power**, and resample onto a **fixed log-frequency grid** (e.g., 1–283 μHz, 2,048–4,096 points).
- Optional second channel: the PSD folded/collapsed modulo a trial Δν (an "échelle" view) or the autocorrelation of the PSD. Decide in Phase 3.
- Add observation length T as a scalar input.

### 4.3 Model
- **1D CNN** (a few conv blocks + global pooling + MLP head). Keep it small.
- Outputs: mean and log-variance for **log ν_max** and **log Δν** (predict in log space because the targets span decades).
- Loss: **Gaussian negative log-likelihood** (heteroscedastic regression), so the network learns its own uncertainty.
- **Deep ensemble** of 5 models to capture model (epistemic) uncertainty.

### 4.4 Calibration and abstention
- Check calibration on a **validation set of stars** with coverage plots and PIT histograms.
- Fix miscalibration with **conformal prediction** (split conformal on validation residuals scaled by predicted σ). That gives guaranteed coverage on exchangeable data.
- **Abstain** when (a) predicted relative σ(Δν) exceeds a threshold, or (b) ensemble members disagree strongly, or (c) the input looks out of distribution (e.g., ν_max near the Nyquist limit, or no visible excess power). Report the **accuracy vs abstention-rate curve**.

### 4.5 Mass and radius
Propagate the Δν/ν_max samples (from the ensemble plus predicted σ) through the scaling relations by Monte Carlo. Compare with the catalog-derived mass and radius.

---

## 5. Repository layout

```
starpulse/
  CLAUDE.md                 # this file
  LEARNING.md               # Daniel's learning log (per phase)
  DECISIONS.md              # design decisions + reasons
  README.md                 # final showcase write-up
  pyproject.toml / requirements.txt
  data/                     # gitignored raw + processed data
  src/starpulse/
    simulate.py             # synthetic PSD generator (§2.1)
    fisher.py               # Whittle likelihood + Cramér–Rao bound via autograd
    data_kepler.py          # download, detrend, chunk, PSD
    features.py             # log-frequency resampling, échelle/ACF channel
    baseline.py             # classical estimates (lightkurve/pySYD)
    model.py                # 1D CNN + Gaussian NLL
    train.py                # training loop, ensembles, checkpoints
    calibrate.py            # coverage, PIT, conformal
    scaling.py              # mass/radius + error propagation
    evaluate.py             # metrics + signature figure
  tests/
  notebooks/                # exploration only; final logic lives in src/
  app/                      # Streamlit/Gradio demo
```

---

## 6. Phases

Each phase ends with a commit, a `LEARNING.md` entry, and the "Daniel can explain" questions answered in his own words.

### Phase 0 — Setup and "see the star ring" (≈2–3 h)
- Create the environment, install `lightkurve numpy scipy astropy torch matplotlib pandas pytest`.
- Download Kepler light curves for **KIC 4448777** (a well-studied red giant), stitch, flatten/detrend, compute the PSD, and plot it on log-log axes. Mark ν_max by eye.
- Run lightkurve's seismology estimates on it.
- **Done when:** the plot shows the oscillation hump, and the classical ν_max/Δν are printed.
- **Daniel can explain:** What is a periodogram? Why log-log? What sets the highest frequency we can see (Nyquist)?

### Phase 1 — Simulator + Cramér–Rao bound (≈8–10 h)
- `simulate.py`: implement §2.1. Unit test: the mean of many noise realizations ≈ the model, and peaks sit at asymptotic frequencies.
- Visual check: a synthetic spectrum vs a real one (KIC 4448777) side by side.
- `fisher.py`: Whittle log-likelihood + Fisher matrix via autograd. Plot the CRB on Δν vs observation length.
- **Done when:** the synthetic spectra look plausible, and the CRB curve decreases with T as expected (check the scaling with T and explain it).
- **Daniel can explain:** Why exponential noise? Why does the information grow with T? What does the CRB promise and not promise?

### Phase 2 — Real data pipeline + classical baseline (≈10–12 h)
- `data_kepler.py`: load the catalog (print the columns), choose ~300 stars spanning ν_max, download 3–4 quarters each, detrend, cut chunks, compute PSDs, and cache them to disk.
- **Split by star ID** (train/val/test = 70/15/15). Add a test that no KIC ID appears in two splits.
- `baseline.py`: classical Δν/ν_max on every chunk. Record failures (no detection) as failures, not NaNs to drop silently.
- **Done when:** a table and plot of baseline error and failure rate vs chunk length exist.
- **Daniel can explain:** Why split by star, not by chunk? What is the autocorrelation method doing mathematically?

### Phase 3 — Neural estimator (≈12–15 h)
- `features.py` + `model.py` + `train.py`. Train on synthetic first and evaluate on real validation chunks: that's the **sim-to-real gap**.
- Fine-tune on real training chunks (mixing in synthetic). Compare.
- Train a 5-member ensemble.
- **Done when:** the network vs baseline comparison on validation exists for each chunk length.
- **Daniel can explain:** Why Gaussian NLL instead of MSE? Why predict in log space? What does an ensemble capture that a single network's σ doesn't?

### Phase 4 — Calibration, abstention, mass/radius (≈8–10 h)
- Coverage and PIT plots; conformal calibration; abstention rule; accuracy vs abstention curve.
- Mass/radius propagation and comparison to the catalog.
- **Done when:** calibration plots for each chunk length exist, and the abstention threshold is chosen **on validation only**.
- **Daniel can explain:** What does "calibrated" mean? What guarantee does conformal prediction give, and under what assumption?

### Phase 5 — Final evaluation + signature figure (≈4–6 h)
- Run once on the **test** stars. Make the signature figure (§1) and the coverage panel.
- Write up honestly: where the network wins, where it loses, any CRB violations and why.

### Phase 6 — Showcase (≈6–8 h)
- **README** leading with the job framing: *"Sim-to-real spectral regression with calibrated uncertainty and abstention, validated against published catalogs."* Then the stars.
- **Demo app** (Streamlit or Gradio): enter a KIC/TIC ID → fetch the light curve → show the PSD → network estimate ± uncertainty (or "abstain: not enough signal") → mass and radius.
- **Blind TESS predictions:** run on ~20 TESS red giants and compare against a published TESS asteroseismic catalog if one is available (search for one; don't invent it).
- Optional: a short write-up/blog post.

**Estimated total: ~50–65 hours (unsourced estimate; varies with debugging).**

---

## 7. Testing plan (summary)

| Test | What it proves |
|---|---|
| Unit tests on simulator, scaling relations, splits | Code correctness |
| Synthetic hold-out with known θ | The network can learn the mapping at all |
| Synthetic-only model → real chunks | Size of the sim-to-real gap |
| Real test stars (never seen) by chunk length | The actual headline result |
| vs classical baseline (same chunks) | Whether the NN adds value |
| vs Cramér–Rao bound | Whether results are physically plausible |
| Coverage / PIT / conformal | Whether the uncertainty is honest |
| Accuracy vs abstention rate | The value of knowing when to say "can't tell" |
| Blind TESS stars | Real-world transfer |

---

## 8. Pitfalls to avoid

- **Leakage:** chunks from the same star in train and test inflate results. Always split by star.
- **PSD normalization mismatch** between synthetic and real (units, one-sided vs two-sided, per-μHz). Normalize both the same way and test it.
- **Detrending too aggressively** removes low-frequency signal (low-ν_max stars). Check by eye on a few stars.
- **Catalog labels aren't perfect truth.** Note their quoted uncertainties, and don't claim precision better than the labels.
- **Tuning on test.** Choose all thresholds on validation.
- **Silent failures.** The baseline "not detected" counts as a failure, not missing data.

---

## 9. Out of scope (for now)
- Individual mode frequencies, mixed modes, core rotation (great extensions later).
- Main-sequence solar-like oscillators (they need short-cadence data).
- Training a huge model or using GPUs beyond free Colab.

## 10. Extensions (after the MVP)
- Echelle-diagram CNN for evolutionary state (red giant branch vs red clump).
- Normalizing-flow posterior instead of Gaussian outputs.
- A TESS-wide catalog of masses/radii with abstention flags (a citable data product).
