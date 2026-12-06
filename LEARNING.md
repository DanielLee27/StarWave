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

## Phase 2 — Real data and classical baseline (300 stars done)

**Built:** `data_kepler.py`, `splits.py`, `baseline.py`, their tests, and the
300-star dataset `real_300`: 293 stars processed, 7,334 chunks,
200 train / 51 val / 42 test stars.

**Result (all 293 stars):** baseline median Δν error 119% at 27 d, 33% at 54 d,
12% at 80 d, 1.5% at 180 d, 1.1% at 365 d. Its failure rate is about 0%
because it almost always answers; 76% of 27-day answers are more than 10% off.

**Key ideas**
- All chunks of one star share its ν_max, Δν and noise, so they must stay in one split.
- The autocorrelation of the spectrum peaks at a shift of Δν because a comb overlaps itself there.
- An argmax without a significance test always returns something, even on noise.

**Questions**
1. Why split by star, not by chunk? *Otherwise the network can recognise the star instead of measuring it, and the test error is too optimistic.*
2. What is the autocorrelation method doing? *C(lag) = Σ s_k·s_(k+lag) on the background-divided spectrum; the lag of the peak is Δν, and the window position with the most autocorrelation power is ν_max.*
3. Why did detrending need care? *A high-pass filter removes slow instrument drifts but also real signal below about 2 μHz; a filter that overshoots would add fake power.*

---

## Phase 3 — Neural estimator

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

### Phase 3b — Fine-tuning on real stars (done on 300 stars)

**Built:** `real_dataset.py`, `finetune.py`, `scripts/finetune_real.py`,
`scripts/eval_real.py`, 2 tests, 5 fine-tuned members in
`checkpoints_finetuned/`, `outputs/real_val_comparison.png`, and
`docs/STUDY_GUIDE.md` (the full walk-through of the code).

**Result (51 validation stars):** Δν median error, synthetic only → fine-tuned:
2.8 → 2.4% at 27 d, 1.9 → 1.4% at 54 d, 0.8 → 0.5% at 365 d. 68% coverage of
Δν: 56–61% → 64–71%. The 95% intervals still cover only about 90%. Full
tables are in `README.md` and chapter 13 of the study guide.

**Key ideas**
- Fine-tuning = continue training from learnt weights, with a small learning rate, on the real thing.
- Rehearsal: mixing synthetic stars into every batch stops the network from forgetting and from memorising 200 stars.
- Early stopping: keep the weights from the step where the validation loss was lowest.
- The sim-to-real gap showed up mostly in the error bars, not in the median error.

**Questions**
1. Why not train on real stars from scratch? *200 stars cannot teach 507k parameters; the synthetic pre-training supplies the physics, the real stars correct the details.*
2. Why did the validation loss rise after step ~800 while the training loss fell? *Overfitting: the network started fitting the particular 200 stars.*
3. Why are the fine-tuned validation numbers slightly optimistic? *The stopping step was chosen on those same stars.*
4. Why was the synthetic-only network over-confident on real stars? *Real spectra contain features the simulator lacks, and the network had never been wrong about them during training.*

**Not yet done for this phase:** deciding on a second input channel; a direct
test of whether the network reads the comb.

---

## Phase 4 — Calibration, abstention, mass/radius (first version, 300 stars)

**Built (overnight, by Claude alone; read `DECISIONS.md` P1–P12):**
`calibrate.py`, `scripts/calibrate_real.py`, 7 tests in `test_calibrate.py`,
`calibration.json` next to each set of weights (the predictor loads it),
`outputs/phase4_checkpoints_finetuned.png/.json` (and the same for the
synthetic-only ensemble). Study guide chapter 15, textbook chapter 17.

**Result (fine-tuned ensemble, 51 validation stars, every number cross-fitted
over 5 folds of stars):**
- Δν coverage, raw → conformal: 68% level 64–71% → 67–72%; 95% level 88–92% → 94–98%.
- Abstention threshold: calibrated σ(Δν) ≤ 8.0%. The network then declines
  30% of 27-day chunks, 13% at 54 d, 4% at 80 d, ~0 beyond. Among answered
  chunks 5.9% are still > 10% off (target 5%; the overshoot is the honest
  cost of choosing on other stars).
- Mass, answered chunks: median error 8.1% at 27 d to 3.1% at 365 d; the 68%
  interval holds the catalog mass 60–66% of the time (slightly too narrow).
- **Prior leakage confirmed.** Slope of network mass against catalog mass:
  0.18 at 27 d, 0.59 at 365 d (1 = no shrinkage). Stars far from the
  ν_max–Δν relation get Δν wrong by 6.5% even at 365 d (typical stars 0.4%).

**Key ideas**
- z = (truth − prediction)/σ is N(0, 1) when σ is honest; coverage and PIT test that.
- Split conformal: q = the ⌈(n+1)(1−α)⌉-th smallest |z| gives ≥ 1−α coverage on exchangeable new data, whatever the model.
- Heavy tails need a separate multiplier per level.
- Cross-fitting: never grade a calibration on the data that set it.
- Mass is what the ν_max–Δν relation leaves out, so mass shrinkage measures prior reliance.

**Questions**
1. What does "calibrated" mean? *The stated 68% interval contains the truth 68% of the time on new data.*
2. What does conformal prediction guarantee, and under what assumption? *Marginal coverage ≥ the level, if the new chunk and the calibration chunks are exchangeable. Not coverage for every kind of star, and chunks of one star are not independent.*
3. Why does the 95% interval need a bigger correction than the 68%? *The residuals have heavy tails: a few catastrophic chunks (wrong hump, star far from the relation).*
4. Why choose the threshold as the largest that keeps the promise? *Abstaining is free to promise and useless; answer as often as possible within the error budget.*
5. Why is the network's mass slope below 1 even at 365 days? *It learnt in training that Δν almost always sits within ~6% of the relation, so when the comb disagrees it partly trusts the relation instead.*

---

### Phase 4b — The wide-prior experiment

**Built:** `TrainConfig.dnu_scatter`, `checkpoints_wide/` (12% prior) and
`checkpoints_wide_finetuned/`. Mass slope at 365 d 0.59 → 0.72; Δν error on
stars far from the relation at 365 d 6.5% → 1.9%; a small cost on typical
stars (0.40% → 0.56% at 365 d). Chosen as the final model by the rule written
down beforehand (`DECISIONS.md` E1, E13).

**Questions**
1. Why does a wider prior help on unusual stars? *During training the network sees more stars whose comb disagrees with the relation, so it learns to trust the comb.*
2. Why does it cost a little on typical stars? *A narrow prior is extra information that is right for most stars; widening it throws some away.*
3. Why decide the selection rule before looking? *Otherwise the choice can drift toward whatever looks best on the data you then report.*

---

## Phase 5 — Final evaluation and the signature figure (done once)

**Built:** `scripts/evaluate.py`, `fisher.prior_fisher` (Bayesian bound),
`outputs/phase5_test_real_300_checkpoints_wide_finetuned.png/.json`, the
test-run log `outputs/phase5_TEST_RUN.json`.

**Result (42 test stars):** Δν 1σ-equivalent error 6.5% (27 d) → 0.8% (365 d)
on all chunks, 3.9% → 0.7% on answered ones; baseline 349% → 3.2%. Δν 95%
intervals cover 94–100%. At 27 d the network on all chunks is worse than the
"relation applied to the true ν_max" oracle (6.5% vs 5.5%). ν_max is below the
ordinary CRB everywhere and slightly below the Bayesian bound: reported as
unresolved. Full table in `README.md`.

**Key ideas**
- Compare a bound with a 1σ-equivalent error (68th percentile of |error|), not the median (0.67σ for a Gaussian).
- The CRB holds for unbiased estimators using the data alone; an estimator with a prior can beat it. The van Trees bound adds the prior's Fisher information.
- A test set is spent the moment you look at it: one run, logged.

**Questions**
1. Why can a network legitimately beat the Cramér–Rao bound? *It uses prior information (here, the granulation–ν_max relations); the CRB assumes an unbiased estimator that uses only the data.*
2. What is the van Trees bound? *(F_data + J_prior)⁻¹: the same bound with the prior's information added.*
3. Why is a 42-star test set weak evidence? *Chunks of one star are correlated, so the effective sample is closer to 42 than to 1,057; the bootstrap bands resample stars for that reason.*

---

## Phase 6 — Showcase (mostly done)

**Built:** `data_tess.py` (Hon et al. 2022 catalog; TESS 2-minute data averaged
onto Kepler cadence), `scripts/tess_blind.py`, `GET /api/star` and the app's
"A real star" section, the README rewritten around the results.

**Blind TESS result:** 14 of 20 planned stars could be fetched (MAST
failures). The network answered 11, with median Δν error 4.3% and none more
than 10% off; the classical baseline failed on 11 of 14. It declined the two
lowest-ν_max stars and the one near the Nyquist limit.

**Not done:** the 1,500-star scale-up (MAST unreliable). The command is in the README.

**Questions**
1. Why bin TESS onto Kepler's cadence instead of retraining? *The network learnt Kepler's Nyquist frequency, bin grid and attenuation; matching them is the smallest change that keeps the input in-distribution.*
2. What would make the TESS test unfair in the network's favour? *Picking the brightest stars, or adjusting anything after seeing the TESS results.*
