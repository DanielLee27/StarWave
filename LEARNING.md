# Learning log

One entry per phase: what was built, the key ideas, and questions Daniel should
be able to answer **in his own words**. The answers given here are Claude's;
rewrite them after reading the code.

The bootstrap session (2026-12-01) built first versions of Phases 0–3 quickly
and in parallel, which is the opposite of the "small steps" rule in `CLAUDE.md`.
Nothing below counts as learned until Daniel has read the file and re-run it.
Suggested reading order: `constants.py` → `simulate.py` → `fisher.py` →
`scaling.py` → `data_kepler.py` → `baseline.py` → `features.py` → `model.py` →
`train.py` → `predict.py`.

---

## Phase 0 — See the star ring (first version done)

**Built:** `scripts/phase0_see_the_star_ring.py`. KIC 4448777, quarters 2–5,
368 days. Classical estimate: ν_max 219.5, Δν 16.91 μHz; catalog 220.89, 17.005.
Figure: `outputs/phase0_kic4448777.png`.

**Key ideas**
- A periodogram shows how much of the brightness variance sits at each frequency.
- One-sided PSD in ppm²/μHz: the area from 0 to Nyquist equals the variance of
  the light curve (Parseval). Checked on the real star: 47,681 vs 47,684 ppm².
- Nyquist = 1/(2·cadence) = 283.2 μHz for 29.4-minute sampling.

**Questions**
1. What is a periodogram? *The squared size of the Fourier transform of the light curve, per frequency.*
2. Why log-log axes? *Frequency and power both span decades, and granulation is a power law, which becomes a straight slope.*
3. What sets the highest visible frequency? *The sampling: two samples per cycle are needed, so 1/(2·cadence).*

---

## Phase 1 — Simulator and Cramér–Rao bound (first version done)

**Built:** `simulate.py`, `fisher.py`, `scaling.py`, 38 tests,
`outputs/synthetic_examples.png`, `outputs/crb_vs_obs_length.png`.

**Result:** relative Cramér–Rao bound on Δν for a typical star at ν_max = 80 μHz:
0.35% (27 d), 0.20% (54 d), 0.16% (80 d), 0.11% (180 d), 0.075% (365 d).
The slope is −0.50 once modes are resolved, steeper below about 80 days.

**Key ideas**
- Each periodogram bin is the model times an Exp(1) draw, so its standard
  deviation equals its mean.
- Fisher information per bin is (∂ln P/∂θ)²: only relative changes count.
- Bin width is 1/T, so the number of bins grows like T and the bound falls like T^(−1/2).

**Questions**
1. Why exponential noise? *The Fourier coefficient of Gaussian noise has Gaussian real and imaginary parts; the sum of their squares is χ² with 2 degrees of freedom, which is an exponential.*
2. Why does information grow with T? *More independent bins, each adding the same information once the model is smooth on the bin scale. Below about 80 days there is an extra penalty: bins are wider than the modes.*
3. What does the bound promise and not promise? *No unbiased estimator can have a smaller standard deviation, if the model is exactly right. A biased estimator (one that leans on a prior) can beat it, so "network beats the bound" signals prior leakage.*
4. Why is a 2% error in Δν an 8% error in mass? *M ∝ Δν⁻⁴, and relative errors multiply by the exponent.*

**Not yet done for this phase:** side-by-side figure of a synthetic spectrum
and KIC 4448777; checking every `VERIFY` relation in `simulate.py`.

---

## Phase 2 — Real data and classical baseline (pilot only)

**Built:** `data_kepler.py`, `splits.py`, `baseline.py`, 25 tests, a 12-star
pilot (11 processed, 263 chunks). The 300-star download has not been run
(about 90 minutes: `scripts/build_pilot_dataset.py --n-stars 300 --name baseline_300`).

**Result (11 stars):** baseline median Δν error 217% at 27 d, 75% at 54 d,
6% at 80 d, 1.5% at 180 d, 1.1% at 365 d. Its failure rate is 0% because it
always answers; 79% of 27-day answers are more than 10% off.

**Key ideas**
- All chunks of one star share its ν_max, Δν and noise, so they must stay in one split.
- The autocorrelation of the spectrum peaks at a shift of Δν because a comb overlaps itself there.
- An argmax without a significance test always returns something, even on noise.

**Questions**
1. Why split by star, not by chunk? *Otherwise the network can recognise the star instead of measuring it, and the test error is too optimistic.*
2. What is the autocorrelation method doing? *C(lag) = Σ s_k·s_(k+lag) on the background-divided spectrum; the lag of the peak is Δν, and the window position with the most autocorrelation power is ν_max.*
3. Why did detrending need care? *A high-pass filter removes slow instrument drifts but also real signal below about 2 μHz; a filter that overshoots would add fake power.*

---

## Phase 3 — Neural estimator (synthetic pre-training only)

**Built:** `features.py`, `model.py`, `train.py`, `predict.py`, 18 tests,
5 trained members in `checkpoints/`, `outputs/synthetic_eval.png`,
`scripts/eval_pilot_sim2real.py`.

**Result:** see the two tables in `README.md`. Short version: on synthetic
data the network beats the prior relation from 54 days up but not at 27 days;
on 9 real stars it is far ahead of the default baseline at 27–80 days, with
Δν intervals that are too narrow at 54–180 days.

**Key ideas**
- Gaussian NLL = ½[ln σ² + (t−μ)²/σ²]: minimised when σ² equals the actual squared error.
- Predicting ln ν_max makes errors relative and the target range O(1).
- Ensemble: the spread of member means is the model's own uncertainty; it adds to the noise term.

**Questions**
1. Why Gaussian NLL instead of MSE? *MSE is the same loss with σ fixed, so it learns nothing about uncertainty.*
2. Why predict in log space? *Targets span more than a decade and the natural error is a percentage.*
3. What does an ensemble capture that one network's σ doesn't? *How much the answer depends on which network was trained; this grows on inputs unlike the training data.*
4. How can the network "know" Δν at 27 days without seeing the comb? *The training prior ties Δν to ν_max with 6% scatter, so a good ν_max gives a 4% Δν for free. That is prior leakage, not measurement.*
5. Why average power rather than log power inside a bin? *E[P_obs] = P_model, but E[ln Exp(1)] = −0.577, so averaging logs biases the level by an amount that depends on how many bins were averaged.*

**Not yet done for this phase:** fine-tuning on real chunks; the network vs
baseline comparison on a proper validation set; deciding on a second input channel.

---

## Phases 4–6 — not started

`calibrate.py`, `evaluate.py`, conformal calibration, the abstention rule
chosen on validation, the signature figure, the TESS blind test.
