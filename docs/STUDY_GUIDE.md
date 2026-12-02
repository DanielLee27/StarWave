# StarPulse study guide

This guide teaches everything that has been built so far, in the order the data
flows through it. Each chapter first explains the idea, then walks through the
lines of code that matter, then lists what you should be able to say in an
interview.

Read it with the source file open next to it. File names are relative to
`src/starpulse/` unless they start with `scripts/`.

**Contents**

0. The whole pipeline in one picture
1. Reading the code: tensors, shapes and broadcasting
2. The simulator (`simulate.py`)
3. The Cramér–Rao bound (`fisher.py`)
4. Real data: light curve to power spectrum (`data_kepler.py`)
5. Splitting by star (`splits.py`)
6. The classical baseline (`baseline.py`)
7. From spectrum to network input (`features.py`)
8. The 1D CNN (`model.py`)
9. The loss: Gaussian negative log-likelihood (`model.py`)
10. Training on synthetic stars (`train.py`)
11. The ensemble and its uncertainty (`predict.py`)
12. Fine-tuning on real stars (`finetune.py`)
13. Evaluating honestly (`scripts/eval_real.py`) and the results so far
14. Mass and radius (`scaling.py`)
15. What is still wrong, and what comes next
16. Glossary

---

## 0. The whole pipeline in one picture

```
 REAL                                         SYNTHETIC
 Kepler light curve (flux vs time)            star parameters θ drawn from priors
        │ detrend, cut into chunks                    │ mean_psd(θ)
        ▼                                             ▼
 power spectrum of each chunk  ◄── same units ──►  model spectrum × Exp(1) noise
        │                                             │
        └───────────────┬─────────────────────────────┘
                        ▼
        features: log power on a fixed 2048-point log-frequency grid
                        ▼
        1D CNN  →  mean and variance of ln ν_max and ln Δν
                        ▼
        5 networks (ensemble)  →  one answer + error bar, or "abstain"
                        ▼
        scaling relations  →  mass and radius with error bars
```

Two estimators are compared on the same real chunks: the network and a
classical method (autocorrelation). A third curve, the Cramér–Rao bound, says
how good *any* unbiased method could be.

The two numbers we estimate:

- **ν_max**: the frequency where the star's oscillations are strongest.
- **Δν**: the spacing between consecutive oscillation peaks.

---

## 1. Reading the code: tensors, shapes and broadcasting

Almost every line in this project operates on whole arrays at once. If you can
read shapes, you can read the code.

A **tensor** is an n-dimensional array of numbers (PyTorch's version of a
NumPy array). Its **shape** lists the length of each axis. Comments in the code
write shapes in square brackets:

| Notation | Meaning |
|---|---|
| `[F]` | one spectrum: F frequency bins |
| `[B]` | one number per star, for a batch of B stars |
| `[B, F]` | B spectra, each with F bins |
| `[B, C, L]` | what a 1D CNN works on: B samples, C channels, length L |

**Broadcasting** is the rule that lets arrays of different shapes be combined.
Axes of length 1 are stretched to match. The code creates length-1 axes with
`None` inside the square brackets:

```python
f = freq[None, :]              # [F]  ->  [1, F]
a = theta["a1"][:, None]       # [B]  ->  [B, 1]
a / (1.0 + (f / b) ** 4)       # [B, 1] with [1, F]  ->  [B, F]
```

Read the last line as: "for every star (rows) and every frequency (columns),
compute a / (1 + (f/b)⁴)". No loop is written, but B × F numbers are computed.

Three other idioms you will meet:

- `x.sum(dim=-1)`: add up along the last axis (frequency), leaving one number per star.
- `torch.no_grad()`: "do not record operations for differentiation here". Used
  when generating data or evaluating, where no gradient is needed.
- `.to(device)`: move a tensor to the GPU (`cuda`) or CPU. Tensors must be on
  the same device to be combined.

---

## 2. The simulator (`simulate.py`)

### The idea

We cannot get thousands of real stars with perfectly known ν_max and Δν, but we
can *compute* what a star's power spectrum should look like from a formula, and
then add the right kind of noise. That gives unlimited training data with exact
labels.

The model for the average (noise-free) spectrum is

```
P(ν) = W + η(ν)² · [ B(ν) + Σ modes L(ν) ]
```

| Term | What it is physically | Shape in the spectrum |
|---|---|---|
| `W` | photon-counting noise | flat line |
| `B(ν)` | granulation: convection cells bubbling at the surface | a plateau that falls off steeply above a characteristic frequency |
| `L(ν)` | one oscillation mode | a narrow peak (Lorentzian) |
| `η(ν)²` | each measurement averages the light over 29.4 minutes, which washes out fast variations | a gentle dimming toward high frequency |

The modes sit at frequencies given by the **asymptotic relation**:

```
ν(n, l) = Δν · (n + l/2 + ε) − δν(l)
```

`n` is the radial order (an integer, how many nodes the wave has along the
radius), `l` is the degree (0, 1, 2: the pattern over the surface), `ε` is an
offset. Increasing `n` by one moves the mode by exactly Δν: that is the comb.

### The code

**The frequency grid**

```python
def frequency_grid(obs_days, nyquist=KEPLER_LC_NYQUIST):
    df = bin_width_uhz(obs_days)          # 1/T, in μHz
    n = int(nyquist / df)
    return df * torch.arange(1, n + 1, dtype=torch.float64)
```

A time series of length T can only distinguish frequencies that differ by at
least 1/T. So the spectrum has bins of width `df = 1/T`. With T = 27 days,
df = 0.43 μHz and there are 660 bins. With T = 365 days, df = 0.032 μHz and
there are about 8,900 bins. **This one function is the whole reason short
observations are hard**: same star, fewer and wider bins.

**Granulation**

```python
def granulation(freq, theta):
    f = freq[None, :]
    c1 = theta["a1"][:, None] / (1.0 + (f / theta["b1"][:, None]) ** 4)
    c2 = theta["a2"][:, None] / (1.0 + (f / theta["b2"][:, None]) ** 4)
    return c1 + c2
```

Each term is `a / (1 + (ν/b)⁴)`: equal to `a` when ν ≪ b, and falling like ν⁻⁴
when ν ≫ b. `b` is where the plateau ends. Two components with different `b`
are used because real stars show two granulation timescales.

**Where the modes are**

```python
def mode_frequencies(theta):
    numax, dnu, eps = theta["numax"], theta["dnu"], theta["eps"]
    n_centre = torch.round(numax / dnu - eps).detach()
    offsets = torch.arange(N_ORDERS, ...) - N_ORDERS // 2      # -6 ... +6
    n = n_centre[:, None] + offsets[None, :]                    # [B, 13]
    ell = torch.tensor(MODE_DEGREES, ...)                       # (0, 1, 2)
    d0l = torch.tensor(MODE_SMALL_SEP, ...)
    return dnu[:, None, None] * (n[:, :, None] + ell / 2.0 + eps[:, None, None] - d0l)
```

- `n_centre`: solve ν = Δν(n + ε) for n at ν = ν_max and round. This is the
  radial order nearest the hump.
- `.detach()` tells autograd to treat `n_centre` as a constant. Rounding has no
  useful derivative, and the *choice* of which orders to draw should not be
  differentiated.
- `n` is the 13 orders centred there. The result has shape `[B, 13, 3]`:
  for every star, 13 orders × 3 degrees = 39 mode frequencies.
- Note `d0l` is stored in units of Δν, so it sits inside the bracket.

**The modes themselves**

```python
def oscillations(freq, theta):
    nu_nl = mode_frequencies(theta)                                   # [B, 13, 3]
    heights = theta["env_height"][:, None, None] * vis * torch.exp(
        -0.5 * ((nu_nl - numax) / sigma) ** 2)
    ...
    x = (freq[None, :, None] - nu_nl[:, None, :]) / half_width        # [B, F, 39]
    return (heights[:, None, :] / (1.0 + x**2)).sum(dim=-1)           # [B, F]
```

- `heights`: each mode's height is the envelope height times a visibility
  factor (l=1 modes look 1.5× stronger, l=2 modes 0.5×) times a Gaussian in
  (mode frequency − ν_max). **This Gaussian is what makes the hump**: modes far
  from ν_max are weak.
- `x` is the distance of every frequency bin from every mode, in units of half
  the linewidth. `1 / (1 + x²)` is a **Lorentzian**: the spectrum of a damped
  oscillator. A mode that lives for a time τ has width Γ = 1/(π τ).
- `.sum(dim=-1)` adds the 39 modes.

**Putting it together and adding noise**

```python
signal = granulation(freq, part) + oscillations(freq, part)
out.append(part["white"][:, None] + eta2 * signal)
```

```python
def add_noise(mean, generator=None):
    u = torch.rand(mean.shape, ...)
    return mean * -torch.log1p(-u)
```

`-log(1 − u)` with u uniform on (0, 1) is an Exp(1) random number (inverse
transform sampling: the exponential CDF is 1 − e⁻ˣ, solve for x). Every bin of
the mean model is multiplied by its own Exp(1) draw.

**Why exponential noise?** The Fourier coefficient at one frequency is a sum of
many random contributions, so its real and imaginary parts are each Gaussian
with the same variance. Power = real² + imaginary², the sum of two squared
Gaussians, which is a χ² with 2 degrees of freedom, which is an exponential
distribution. Consequence: **the standard deviation of each bin equals its
mean**. A single bin has 100% noise no matter how long you observe; observing
longer gives you *more bins*, not quieter bins.

**The priors**

```python
numax = _log_uniform(n, *numax_range, g)                         # 10 – 250 μHz
dnu = 0.26 * numax**0.77 * _log_normal_scatter(n, 0.06, g)
...
theta["env_height"] = background * _log_uniform(n, 1.0, 30.0, g)
```

- ν_max is log-uniform: equal numbers of stars per factor of 2, so low-ν_max
  stars are not under-represented.
- Δν follows the known relation with ν_max plus 6% random scatter. **Remember
  this line.** Because Δν is tied to ν_max this tightly, a network can guess Δν
  to about 4% from ν_max alone, without seeing the comb. This comes back in
  chapter 13.
- The mode height is drawn as 1 to 30 times the local background, covering
  "barely visible" to "obvious".

### You should be able to say

- Why the noise is exponential and multiplicative.
- Why a shorter observation gives a coarser spectrum (bin width 1/T).
- What each of the four terms of the model looks like and where it comes from.
- That the relations marked `VERIFY` in this file were typed from memory and
  still need checking against the papers.

---

## 3. The Cramér–Rao bound (`fisher.py`)

### The idea

Given the noise model, there is a hard limit on how precisely *any* unbiased
method can measure a parameter. It comes from the **Fisher information**, which
measures how strongly the data's probability distribution changes when a
parameter changes. Sensitive spectrum → lots of information → small error.

**Step 1: the likelihood.** Each bin is `P_obs = P · E` with E ~ Exp(1), so
P_obs has density `(1/P) · exp(−P_obs/P)`. Bins are independent, so the log of
the joint density is

```
log L(θ) = − Σ_k [ ln P_k(θ) + P_obs,k / P_k(θ) ]        (Whittle likelihood)
```

**Step 2: the Fisher matrix.** It is defined as the expected value of the
product of first derivatives of log L. For one bin, d(log L)/dθ =
(P_obs/P − 1) · (dP/dθ)/P. Since P_obs/P is Exp(1) with variance 1, the
expected square is ((dP/dθ)/P)². Summing over bins:

```
F_ij = Σ_k (∂P_k/∂θ_i)(∂P_k/∂θ_j) / P_k²
```

Notice the form (∂ ln P/∂θ)²: only the *relative* change of the spectrum
counts. A bright bin and a faint bin are equally informative if they change by
the same percentage, because the noise is proportional to the level.

**Step 3: the bound.** For any unbiased estimator, covariance ≥ F⁻¹. So

```
σ(θ_i) ≥ sqrt( (F⁻¹)_ii )
```

### The code

```python
def whittle_loglike(observed, mean):
    per_bin = torch.log(mean) + observed / mean
    return -per_bin.sum(dim=-1)
```

Exactly the formula of step 1.

```python
def model_and_jacobian(theta, obs_days, params=PARAM_NAMES, log_params=True, ...):
    star = as_single_star(theta)
    freq = fisher_frequencies(obs_days, nyquist)
    x0 = pack(star, params, log_params)

    def model_from_vector(x):
        full_theta = unpack(x, star, params, log_params)
        return simulate.mean_psd(freq, full_theta, nyquist)[0]

    model = model_from_vector(x0)
    jacobian = torch.func.jacfwd(model_from_vector)(x0)
    return freq, model.detach(), jacobian.detach()
```

- `pack` puts the 11 parameters into one vector `x0`. Positive parameters go
  in as their logarithm. Differentiating with respect to ln θ gives θ·∂P/∂θ, and
  the resulting bound is σ(ln θ) = σ(θ)/θ, a **relative** error. That is why the
  bound comes out directly in percent.
- `model_from_vector` is the simulator written as a function of that one vector.
- `torch.func.jacfwd` returns the **Jacobian**: the matrix of all derivatives
  ∂P_k/∂x_i, shape `[F, 11]`. This is **automatic differentiation**: PyTorch
  applies the chain rule through every operation of `mean_psd`. Nobody had to
  derive ∂P/∂Δν by hand.
- "fwd" is forward mode: one pass per *input*. With 11 inputs and thousands of
  outputs that is far cheaper than reverse mode (one pass per output). Training
  a network is the opposite case (millions of inputs, one output: the loss), so
  it uses reverse mode, called backpropagation.

```python
def fisher_matrix(...):
    _, model, jacobian = model_and_jacobian(...)
    relative = jacobian / model[:, None]      # ∂ ln P_k / ∂x_i,  shape [F, 11]
    fisher = relative.T @ relative            # [11, 11]
    return 0.5 * (fisher + fisher.T)
```

`relative.T @ relative` is the matrix product that computes Σ_k of the products
of column i and column j: the formula of step 2 in one line.

```python
def crb(...):
    fisher = fisher_matrix(...)
    covariance = invert_fisher(fisher)
    bounds[name] = math.sqrt(max(variance, 0.0))     # per parameter, from the diagonal
```

Inverting the *full* 11×11 matrix and then taking the diagonal gives the
**marginal** bound: the error on Δν when all the other parameters (background,
noise, linewidth…) are also unknown. Taking 1/F_ii instead would assume all the
others are known exactly and would be too optimistic.

### What came out

For a typical star at ν_max = 80 μHz the bound on Δν is 0.35% at 27 days and
0.075% at 365 days. Once the modes are resolved the slope in a log-log plot is
−0.50.

**Why T^(−1/2)?** The number of bins grows in proportion to T. Each bin adds
the same information once the model is smooth across a bin. So F ∝ T and
σ ∝ 1/√T. Below about 80 days the bound falls faster than that, because there
the bins (0.43 μHz at 27 days) are wider than the modes (about 0.15 μHz) and
the comb is smeared.

### Two warnings you must be able to give

1. **The bound is for unbiased estimators under the assumed model.** A method
   that leans on prior knowledge ("stars with this ν_max usually have that Δν")
   is biased toward the prior and *can* report a smaller error than the bound.
   So "network beats the bound" is a warning sign of prior leakage, not a triumph.
2. **Our bound is optimistic.** The simulated comb is perfectly regular, and
   the model ignores the smearing of power between neighbouring bins that a
   finite observation causes. Real stars are harder than this bound says.

---

## 4. Real data: light curve to power spectrum (`data_kepler.py`)

### The idea

Kepler recorded each star's brightness every 29.4 minutes. To get the same
kind of object the simulator produces, we must (1) remove slow drifts,
(2) cut the 1-year light curve into chunks of 27, 54, 80, 180 and 365 days,
(3) compute each chunk's power spectrum **in the same units as the simulator**.

The labels come from the Yu et al. 2018 catalog (16,094 red giants measured
from about 4 years of data). A 27-day chunk of a star gets the label measured
from the star's full data.

### Detrending

```python
def _gaussian_smooth_with_gaps(time, flux, sigma_days, cadence_days):
    slot = np.round((time - time[0]) / cadence_days).astype(int)
    values[slot] = flux
    weights[slot] = 1.0
    kernel = np.exp(-0.5 * (offsets / sigma_slots) ** 2)
    smooth_values = np.convolve(values, kernel, mode="same")
    smooth_weights = np.convolve(weights, kernel, mode="same")
    return smooth_values[slot] / smooth_weights[slot]
```

A Gaussian-weighted running average with σ = 2 days: the slow trend. Missing
measurements are handled by smoothing the data *and* an array of ones-where-
data-exists with the same kernel and dividing; the result is the weighted mean
of the points that actually exist.

```python
flux_ppm = (flux / trend - 1.0) * 1e6
```

Divide by the trend, subtract 1, express in parts per million.

**Why this is safe.** Averaging a sine wave of frequency f with a Gaussian of
width σ multiplies its amplitude by exp(−2π²σ²f²). After subtracting the trend,
the amplitude is multiplied by

```
H(f) = 1 − exp(−2π²σ²f²)
```

With σ = 2 days: H = 0.02 at 0.2 μHz (drifts removed), 0.91 at 2 μHz, 1.000
above 5 μHz. Our lowest ν_max is 10 μHz, so oscillations pass unchanged. H never
exceeds 1, so the filter cannot create a fake bump.

```python
robust_std = 1.4826 * np.median(np.abs(flux_ppm - np.median(flux_ppm)))
keep = np.abs(flux_ppm) < outlier_sigma * robust_std
```

Outlier removal. The median absolute deviation times 1.4826 equals the standard
deviation for Gaussian data but is not inflated by the outliers themselves.

### Cutting chunks

```python
for i in range(n_pieces):
    t_low = start + i * obs_days
    t_high = t_low + obs_days
    rows = (time >= t_low) & (time < t_high)
    duty_cycle = rows.sum() / expected_points
    if duty_cycle >= min_duty_cycle:
        chunks.append((time[rows], flux[rows]))
```

Non-overlapping windows. A chunk with less than 80% of its expected points is
rejected, because a chunk full of holes is not a fair "27 days of data".

### The power spectrum and its units

The periodogram is computed with **Lomb–Scargle**, which is the Fourier power
spectrum generalised to data with gaps (it fits a sine and cosine at each
frequency by least squares). The frequency grid is `k/T` up to the Nyquist
frequency: bin for bin the same grid as `simulate.frequency_grid`.

The normalisation is chosen so that **Parseval's theorem** holds in this form:

```
Σ_k PSD_k · df  =  variance of the light curve
```

The area under the spectrum is the variance. So white noise with variance s²
gives a flat spectrum at s²/ν_Nyquist. The units are ppm²/μHz. A test checks
this, and on the real star KIC 4448777 the two sides agree: 47,681 vs 47,684 ppm².

**Why this matters so much:** if the real and simulated spectra were normalised
differently, the network would be trained on one kind of input and tested on
another. (The feature step later removes the overall level, but the *relative*
shape must still match.)

**Nyquist frequency.** Sampling every Δt, you need at least two samples per
cycle to see a wave, so the highest visible frequency is 1/(2Δt) = 283.2 μHz for
Kepler's 29.4 minutes. Red giants oscillate at 10–250 μHz, which fits.

### You should be able to say

- Why detrending is needed and why this filter does not damage the signal.
- What Parseval's theorem says here and why the normalisation was tested.
- What sets the lowest (1/T) and highest (Nyquist) frequency in a spectrum.

---

## 5. Splitting by star (`splits.py`)

### The idea

A model is judged on data it has never seen. One star produces about 24 chunks
that share the same ν_max, Δν, noise level and granulation. If chunk 3 of a
star is in training and chunk 7 in testing, the network can *recognise the
star* and recall its label. Test error would look great and mean nothing. This
is **data leakage**.

So the unit that is split is the **star**, never the chunk.

- **Train (70%)**: gradients are computed on these.
- **Validation (15%)**: used to make choices (when to stop training, which
  threshold to use).
- **Test (15%)**: looked at **once**, at the very end. Nothing may be tuned on it.

### The code

```python
def stable_split_of_star(kic, fractions=(0.70, 0.15, 0.15), seed=0):
    u = np.random.default_rng([seed, int(kic)]).random()
    if u < fractions[0]:
        return "train"
    if u < fractions[0] + fractions[1]:
        return "val"
    return "test"
```

Each star gets a random number `u` in [0, 1) from a generator seeded with the
star's own ID. `u` depends on nothing else. So a star keeps its split forever,
whether the sample has 12 stars or 1,500. (The first version shuffled the whole
list, which meant a star could change split when the sample grew: a training
star could later become a "test" star. That was fixed before the 300-star run.)

A test in `tests/test_splits.py` checks that no star is in two splits.

---

## 6. The classical baseline (`baseline.py`)

### The idea

A result means nothing without a comparison. The baseline is the standard
non-machine-learning method, as implemented in the `lightkurve` library.

**Autocorrelation.** Take the spectrum s (after dividing out the smooth
background) and compare it with a shifted copy of itself:

```
C(lag) = Σ_k s_k · s_(k+lag)
```

A comb of evenly spaced peaks lines up with itself when shifted by exactly the
spacing, so C has a peak at lag = Δν. For ν_max, a 25 μHz window slides along
the spectrum, and the position where the autocorrelation is strongest wins.

### The code

```python
periodogram = Periodogram(frequency=freq * u.microhertz, power=psd * u.Unit("ppm^2 / uHz"))
snr_spectrum = periodogram.flatten(method="logmedian", filter_width=filter_width)
seismology = snr_spectrum.to_seismology()
numax = seismology.estimate_numax(method="acf2d")
dnu = seismology.estimate_deltanu(method="acf2d", numax=numax)
```

`flatten` divides by a running median to remove the granulation slope. Then the
two estimates are made as described above.

Every step is wrapped in `try / except`, and the function returns
`{"detected": False, "reason": ...}` instead of crashing or returning NaN. The
project rule is that **a failure is a result and must be counted**.

### Its weaknesses (these are findings, not bugs)

- It has **no detection test**. It takes the best window even in pure noise, so
  it always answers. That is why its "failure rate" is 0% and we report "more
  than 10% off" instead.
- Its ν_max grid starts at about 13.5 μHz.
- Δν is only searched within ±25% of the value implied by its own ν_max, so a
  wrong ν_max forces a wrong Δν.

This makes it a weak opponent on short chunks and at low ν_max. Beating it there
is necessary but not impressive. A stronger baseline (for example pySYD) is an
open decision.

---

## 7. From spectrum to network input (`features.py`)

### The idea

A 27-day spectrum has 660 bins and a 365-day one has 8,900. A neural network
needs one fixed input size. So every spectrum is resampled onto the same grid:
**2,048 points, evenly spaced in log frequency, from 1 to 283 μHz**.

Why a logarithmic axis: ν_max ranges over a factor of 25, and both the width of
the hump and Δν grow roughly in proportion to ν_max. On a log axis, a star with
ν_max = 20 and a star with ν_max = 200 look like the same pattern *shifted
sideways*. Convolutions are built to recognise shifted patterns (chapter 8).

### The code

```python
def log_frequency_grid(n_points=2048, f_min=1.0, f_max=KEPLER_LC_NYQUIST):
    return torch.logspace(math.log10(f_min), math.log10(f_max), n_points, ...)
```

Neighbouring points have a constant *ratio*: each is 0.276% higher than the last.

**Resampling by averaging power**

```python
def rebin_power(freq, power, grid):
    lin_edges = linear_bin_edges(freq)
    widths = lin_edges[1:] - lin_edges[:-1]
    cumulative = torch.cat([zeros, torch.cumsum(power * widths[None, :], dim=1)], dim=1)
    new_edges = log_bin_edges(grid).clamp(lin_edges[0], lin_edges[-1])
    cumulative_new = interpolate_linear(lin_edges, cumulative, new_edges)
    mean_power = (cumulative_new[:, 1:] - cumulative_new[:, :-1]) / safe_width[None, :]
```

Think of the spectrum as a staircase: each bin's power holds across the bin.

1. `cumulative` is the running integral of the staircase, C(ν).
2. C is read off at the edges of the new log bins.
3. The average power in a new bin is (C(upper) − C(lower)) / width.

Where a new bin covers many old bins (high frequency), this is their average.
Where it lies inside one old bin (low frequency), it is that bin's value.

**Why average the power and not the log of the power?** Because E[P_obs] = P:
the average of noisy power is the true level. But E[ln Exp(1)] = −0.577, so the
average of *logs* sits a factor e^(−0.577) = 0.56 too low, and by a different
amount depending on how many bins were averaged, which depends on T. The
network would then see a T-dependent distortion that has nothing to do with the star.

**Standardising**

```python
def standardise(mean_power):
    median_power = mean_power.median(dim=1, keepdim=True).values
    floored = torch.maximum(mean_power, RELATIVE_POWER_FLOOR * median_power)
    log_power = torch.log10(floored)
    median_log = log_power.median(dim=1, keepdim=True).values
    return (log_power - median_log) / FEATURE_SCALE
```

- The floor prevents log(0): Exp(1) noise can be arbitrarily close to zero.
- log10 compresses the dynamic range (the spectrum spans several powers of ten).
- Subtracting each spectrum's median removes the absolute brightness scale.
  The network sees shape only.
- The scale is a fixed constant (1), not the spectrum's own standard deviation.
  If we divided by each spectrum's spread, a star with tall peaks and a star
  with weak peaks would be squashed to look alike, and peak height is exactly
  the evidence for "how visible are the oscillations".

**The observation length as an input**

```python
def obs_length_feature(obs_days):
    return math.log10(obs_days / 27.0) / math.log10(365.0 / 27.0)
```

A number from 0 (27 days) to 1 (365 days). After resampling, the network can no
longer count bins, so it is told how long the star was observed.

---

## 8. The 1D CNN (`model.py`)

### What a neural network is, in one paragraph

A function with many adjustable numbers (weights) that maps an input to an
output. It is built from layers. Each layer does a linear operation (multiply
by weights, add a bias) followed by a simple non-linear function. Training
means adjusting the weights, by gradient descent, to make a **loss** (a number
measuring how wrong the outputs are) as small as possible.

### What a convolution is

A **kernel** is a short list of weights, here 7 numbers. A 1D convolution
slides it along the input and at each position computes a weighted sum:

```
y[i] = Σ_j  w[j] · x[i + j − 3]  +  bias          (j = 0 … 6)
```

Mathematically this is a cross-correlation of the input with the kernel. The
output is large where the input locally resembles the kernel. So a kernel is a
**pattern detector**: one kernel might respond to "a narrow peak", another to
"a rising slope".

Two properties make it right for spectra:

- **Weight sharing.** The same 7 weights are used at every position. A peak
  detector works whether the peak is at 20 or 200 μHz, and the layer has few
  parameters.
- **Locality.** Each output depends only on 7 neighbouring inputs. Peaks and
  slopes are local structures.

**Channels.** A layer has many kernels. Each produces its own output sequence,
called a channel or feature map. A layer with 32 output channels computes 32
different pattern-detectors along the spectrum. In later layers, each kernel
reads *all* channels of the previous layer at once, so it can detect
combinations: "a peak here and another one 30 points to the right".

### One block

```python
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        return self.pool(torch.relu(self.norm(self.conv(x))))
```

Line by line:

- `class ConvBlock(nn.Module)`: every network piece in PyTorch is an
  `nn.Module`. `__init__` creates the layers (and their weights); `forward`
  says how data flows through them.
- `nn.Conv1d(in_channels, out_channels, kernel_size, padding=3)`: the
  convolution. It holds `out_channels × in_channels × 7` weights plus one bias
  per output channel. `padding=3` adds three zeros at each end so the output
  has the same length as the input.
- `nn.GroupNorm(8, out_channels)`: splits the channels into 8 groups and, for
  each sample separately, rescales each group to mean 0 and variance 1 (then
  applies a learned scale and shift). This keeps the numbers in a healthy range
  so gradients neither explode nor vanish. The more common BatchNorm normalises
  using statistics *across the batch*; here every batch holds one observation
  length, so batch statistics would swing with T. GroupNorm looks at one
  spectrum at a time and behaves identically in training and prediction.
- `torch.relu`: ReLU(x) = max(0, x). The non-linearity. Without it, stacking
  layers would collapse into a single linear map, which could never represent
  "is there a comb?".
- `nn.MaxPool1d(2)`: takes the maximum of each pair of neighbours, halving the
  length. Two effects: the next layer's 7-point kernel now spans twice as much
  of the spectrum, and small shifts of a peak no longer change the output.
  Maximum (rather than average) because the signal *is* peaks.

Reading `forward` inside out: convolve → normalise → ReLU → pool.
Shape: `[B, C_in, L]` → `[B, C_out, L/2]`.

### The whole network

```python
class StarPulseNet(nn.Module):
    def __init__(self, config=None):
        ...
        blocks = []
        in_channels = 2  # spectrum + position channel
        for out_channels in cfg.channels:          # (32, 64, 96, 128, 128, 128)
            blocks.append(ConvBlock(in_channels, out_channels, cfg.kernel_size, cfg.norm_groups))
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool1d(cfg.pool_bins)          # 8
        n_pooled = cfg.channels[-1] * cfg.pool_bins              # 128 × 8 = 1024
        self.hidden = nn.Linear(n_pooled + 1, cfg.hidden)        # 1025 → 128
        self.out = nn.Linear(cfg.hidden, 4)                      # 128 → 4

        position = torch.linspace(-1.0, 1.0, cfg.n_grid)
        self.register_buffer("position", position, persistent=False)
```

- The loop builds six blocks; `nn.Sequential` chains them so calling
  `self.blocks(x)` runs them in order.
- `nn.AdaptiveAvgPool1d(8)`: averages the remaining length into 8 segments.
- `nn.Linear(a, b)`: a fully connected layer, `y = W x + bias` with W of shape b × a.
- `register_buffer`: stores a tensor that belongs to the model (so it moves to
  the GPU with it) but is not a trainable weight.

```python
    def forward(self, features, obs_feature):
        batch = features.shape[0]
        position = self.position[None, :].expand(batch, -1)
        x = torch.stack([features, position], dim=1)        # [B, 2, 2048]
        x = self.blocks(x)                                  # [B, 128, 32]
        x = self.pool(x).flatten(start_dim=1)               # [B, 1024]
        x = torch.cat([x, obs_feature[:, None]], dim=1)     # [B, 1025]
        x = torch.relu(self.hidden(x))                      # [B, 128]
        out = self.out(x)                                   # [B, 4]
        return out[:, :2], out[:, 2:]
```

Follow one spectrum through:

| Step | Shape | What happened |
|---|---|---|
| input | `[2, 2048]` | channel 0: the spectrum; channel 1: position from −1 to 1 |
| block 1 | `[32, 1024]` | 32 simple pattern detectors |
| block 2 | `[64, 512]` | |
| block 3 | `[96, 256]` | |
| block 4 | `[128, 128]` | |
| block 5 | `[128, 64]` | |
| block 6 | `[128, 32]` | each value now summarises a wide stretch of spectrum |
| pool to 8 | `[128, 8]` → `[1024]` | 8 coarse frequency zones, flattened |
| + obs length | `[1025]` | |
| hidden layer | `[128]` | combine evidence from all zones |
| output | `[4]` | 2 means, 2 log-variances |

**The position channel.** Weight sharing means a convolution cannot tell
*where* a pattern is. But ν_max *is* a position. So a second input channel
simply contains the coordinate. Now a kernel can learn "hump, located at 0.3".

**Why 8 pooled segments and not 1.** Averaging over the whole axis would throw
away position entirely; keeping 8 zones lets coarse location reach the final
layers. In a short trial this gave a clearly better validation loss.

**Receptive field.** How much of the input one value in the last feature map
can see. Each block's kernel adds 6 steps at the current stride, each pooling
adds 1 step and then doubles the stride. After six blocks one value sees 442
input points. One grid point is a factor 1.00276 in frequency, so 442 points
span a factor of about 3.4. The comb spacing Δν/ν_max is about 7–15%, which is
26 to 52 grid points. So one final value sees roughly 9 to 17 comb teeth:
enough to measure a spacing.

**Counting parameters** (do this once by hand; interviewers like it):

| Layer | Formula | Count |
|---|---|---|
| conv 1 | 2·32·7 + 32 | 480 |
| conv 2 | 32·64·7 + 64 | 14,400 |
| conv 3 | 64·96·7 + 96 | 43,104 |
| conv 4 | 96·128·7 + 128 | 86,144 |
| conv 5, 6 | (128·128·7 + 128) × 2 | 229,632 |
| GroupNorm | 2 per channel, 576 channels | 1,152 |
| hidden | 1025·128 + 128 | 131,328 |
| output | 128·4 + 4 | 516 |
| **total** | | **506,756** |

### Targets in log space

```python
LN_NUMAX_CENTRE = 0.5 * (math.log(NUMAX_MIN) + math.log(NUMAX_MAX))
LN_NUMAX_HALF_RANGE = 0.5 * (math.log(NUMAX_MAX) - math.log(NUMAX_MIN))

def normalise_targets(numax, dnu):
    ln_values = torch.stack([torch.log(numax), torch.log(dnu)], dim=1)
    return (ln_values - centres) / half_ranges
```

The network predicts `z = (ln ν_max − centre) / half_range`, a number between
about −1 and 1.

- **Log**: ν_max spans 10 to 250. An error of 5 μHz is a disaster at 10 and
  negligible at 250. In log space an error of 0.02 means 2% everywhere. And a
  standard deviation in ln space *is* a relative error: σ(ln x) ≈ σ(x)/x.
- **Centre and scale**: networks train best when inputs and outputs are of
  order 1. The constants come from the prior range, not from data, so nothing
  is "fitted" here.

---

## 9. The loss: Gaussian negative log-likelihood (`model.py`)

### The idea

The usual regression loss is mean squared error, (target − prediction)². It
teaches the network to be accurate but says nothing about *how sure* it is.

Here the network outputs two numbers per target: a mean m and a variance σ². It
is claiming "the truth is distributed as a Gaussian N(m, σ²)". The loss is how
improbable the actual truth t is under that claim:

```
−ln p(t) = ½ · [ ln(2π) + ln σ² + (t − m)² / σ² ]
```

Look at the two terms that depend on σ²:

- `(t − m)²/σ²` gets smaller if you claim a large σ². It rewards admitting
  uncertainty when you are wrong.
- `ln σ²` gets bigger if you claim a large σ². It punishes vagueness.

Minimise over σ²: set the derivative to zero, −(t−m)²/σ⁴ + 1/σ² = 0, giving
**σ² = (t − m)²**. On average, the best σ² to claim is exactly the actual
squared error. Claim too little and the first term punishes you; claim too
much and the second does. That is why the σ that comes out is an honest error
bar, at least on data like the training data.

MSE is the special case where σ² is fixed: then only (t − m)² remains.

This is called **heteroscedastic** regression: the noise level is different for
each input, and the network predicts it.

### The code

```python
def gaussian_nll(mean, log_var, target):
    log_var = log_var.clamp(LOG_VAR_MIN, LOG_VAR_MAX)
    squared_error = (target - mean) ** 2
    per_element = 0.5 * (math.log(2.0 * math.pi) + log_var + squared_error * torch.exp(-log_var))
    return per_element.mean()
```

- The network outputs `log_var` = ln σ², not σ². Any real number is then a
  valid output (σ² = e^(log_var) is always positive), with no constraint needed.
- `squared_error * torch.exp(-log_var)` is (t − m)²/σ².
- `clamp` limits log_var to [−14, 4]. Early in training the outputs are random;
  an extreme value would make the loss explode.
- `.mean()` averages over the batch and over both targets.

**Why the loss can be negative.** It is −ln of a probability *density*, and a
density can exceed 1 when σ is small. A validation loss of −2.3 is normal here.

---

## 10. Training on synthetic stars (`train.py`)

### Gradient descent in one paragraph

The loss L is a function of all 506,756 weights. Its gradient ∇L points in the
direction that increases L fastest. So step the other way:
`w ← w − lr · ∇L`. The gradient is computed by **backpropagation**: the chain
rule applied backwards through every operation, which PyTorch does
automatically. Because computing L on all data is impossible, each step uses a
random **batch** of 128 stars (stochastic gradient descent). `lr` is the
**learning rate**, the step size.

### One training step

```python
def train_step(model, optimizer, batch, grad_clip):
    mean, log_var = model(batch.features, batch.obs_feature)
    loss = gaussian_nll(mean, log_var, batch.targets)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return loss.item()
```

These six lines are the heart of all deep learning:

1. **Forward pass**: run the batch through the network.
2. **Loss**: one number.
3. `zero_grad()`: clear the gradients left from the previous step (PyTorch
   adds to them otherwise).
4. `loss.backward()`: backpropagation. Afterwards every weight `w` has `w.grad`.
5. `clip_grad_norm_`: if the gradient vector is longer than 5, shrink it to
   length 5. Protects against a single wild batch.
6. `optimizer.step()`: update the weights.

### Where the batch comes from

```python
def simulate_batch(n, obs_days, generators, device, grid, sim_chunk=64):
    theta = sample_prior(n, cpu_generator)
    freq = frequency_grid(obs_days).to(device)
    with torch.no_grad():
        mean = mean_psd(freq, theta_device, chunk=sim_chunk)
        observed = add_noise(mean, device_generator)
        features = to_features(freq, observed, grid.to(device))
    ...
    return Batch(features, obs_feature, normalise_targets(numax, dnu), numax, dnu)
```

Every step simulates 128 **brand-new** stars. The network never sees the same
spectrum twice, so it cannot memorise a training set: with synthetic data,
overfitting in the usual sense is impossible. Each batch uses one observation
length chosen at random from the five.

### Optimizer and learning-rate schedule

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=..., weight_decay=...)
```

**Adam** is gradient descent with two improvements: it uses a running average
of recent gradients (momentum, which smooths the noisy batch gradients), and it
scales each weight's step by the typical size of that weight's gradient (so
every weight gets a sensible step). The **W** adds weight decay: each step
shrinks all weights slightly toward zero, a mild guard against extreme weights.

```python
def learning_rate_at(step, config):
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    return 0.5 * config.learning_rate * (1.0 + math.cos(math.pi * progress))
```

- **Warm-up** (first 200 steps): ramp from 0 to the peak 0.002. At the start
  the weights are random and big steps would be destructive.
- **Cosine decay**: glide down to 0 along half a cosine. Big steps early to
  explore, tiny steps late to settle.

### The loop

```python
for step in range(train_config.steps):                     # 9000
    for group in optimizer.param_groups:
        group["lr"] = learning_rate_at(step, train_config)
    choice = torch.randint(len(OBS_LENGTHS_DAYS), (1,), generator=generators[0]).item()
    obs_days = OBS_LENGTHS_DAYS[choice]
    batch = simulate_batch(...)
    recent_losses.append(train_step(model, optimizer, batch, train_config.grad_clip))
    if (step + 1) % train_config.val_every == 0 or is_last:
        val = validation_metrics(model, val_set)
```

Every 1,000 steps the loss is measured on a **fixed** validation set (256
synthetic stars per length, always the same ones), so numbers are comparable
between steps and between ensemble members.

`model.eval()` / `model.train()` in `validation_metrics` switch layers between
their evaluation and training behaviour (it makes no difference for GroupNorm,
but it is the standard habit and matters for layers like dropout or BatchNorm).

**Seeds.** `torch.manual_seed(seed)` fixes the random initial weights, and the
seeded generators fix the stars. Same seed, same result: the run is reproducible.

A **checkpoint** (`save_checkpoint`) is a file with the weights
(`model.state_dict()`) plus the settings needed to rebuild the network.

One member: 9,000 steps, about 4.5 minutes on the RTX 4060.

---

## 11. The ensemble and its uncertainty (`predict.py`)

### Two kinds of uncertainty

- **Aleatoric** (from the data): the spectrum is noisy, so even a perfect
  model could not pin the answer down. This is what each network's own σ
  describes.
- **Epistemic** (from the model): the network itself may be unsure or wrong,
  especially on inputs unlike its training data. A single network cannot
  report this. It can be confidently wrong.

A **deep ensemble** is five networks trained the same way with different
random seeds. Where the training data constrain the answer, they agree. On
unfamiliar inputs they disagree, and the size of the disagreement measures
epistemic uncertainty.

### Combining them

Each member i gives a Gaussian N(mᵢ, sᵢ²). Treat the ensemble as an equal
mixture of the five. By the **law of total variance**:

```
mean            = average of the mᵢ
total variance  = average of the sᵢ²        (aleatoric)
                + variance of the mᵢ        (epistemic)
```

```python
ln_mean = means.mean(dim=0)
aleatoric_var = (sigmas**2).mean(dim=0)
epistemic_var = ((means - ln_mean[None]) ** 2).mean(dim=0)
total_var = aleatoric_var + epistemic_var
```

`means` has shape `[5, B, 2]` (member, star, target); `.mean(dim=0)` averages
over the five members. These four lines are the formula above.

### Intervals

```python
def interval(ln_mean, sigma, z):
    return [math.exp(ln_mean - z * sigma), math.exp(ln_mean + z * sigma)]
```

With z = 1 this is the 68% interval, with z = 1.96 the 95% interval, computed in
ln space and converted back to μHz with exp. (That is why the interval is
slightly asymmetric in μHz.)

### Abstaining

```python
if dnu_rel_sigma > ABSTAIN_DNU_REL_SIGMA:          # 0.05
    reasons.append(...)
disagreement = np.abs(member_ln_mean - ln_mean[None, :]) / sigma_aleatoric[None, :]
if float(disagreement.max()) > ABSTAIN_MEMBER_DISAGREEMENT_SIGMA:   # 3.0
    reasons.append(...)
```

The network declines to answer if its total uncertainty on Δν is above 5% (a 5%
error in Δν is already about 20% in mass), or if any member is more than 3σ from
the ensemble mean. **Both thresholds are placeholders.** The spec requires them
to be chosen on validation data, which is Phase 4.

---

## 12. Fine-tuning on real stars (`finetune.py`)

### The idea

**Transfer learning.** The pre-trained network already knows what a comb
looks like. But it learned from a simplified universe. Real spectra differ:
mixed modes blur the l=1 peaks, the detrending filter suppresses power below
2 μHz, granulation does not follow our formulas exactly. The difference in
performance between simulated and real data is the **sim-to-real gap**.

Fine-tuning continues training **from the pre-trained weights** on real chunks
with catalog labels. We have only a few hundred real stars, far too few to
train from scratch, but enough to adjust.

The danger is **overfitting**: with about 200 training stars, a 500,000-weight
network can memorise them. And **catastrophic forgetting**: training hard on a
small set can erase the general knowledge from pre-training. Three defences:

### The code

```python
@dataclass
class FinetuneConfig:
    steps: int = 2000
    real_per_batch: int = 64
    synthetic_per_batch: int = 64
    learning_rate: float = 2e-4  # pre-training used 2e-3
```

**Defence 1: a 10× smaller learning rate.** Small steps adjust; large steps
overwrite.

```python
model.load_state_dict(checkpoint["model_state"])  # start from the pre-trained weights
```

This line is what makes it *fine-tuning*: the weights start where pre-training
ended, not at random values.

```python
rows = torch.as_tensor(sample_real_rows(by_length, config.real_per_batch, rng), device=device)
features = train_chunks.features[rows]
...
synthetic = simulate_batch(config.synthetic_per_batch, obs_days, generators, device, grid)
features = torch.cat([features, synthetic.features])
obs_feature = torch.cat([obs_feature, synthetic.obs_feature])
targets = torch.cat([targets, synthetic.targets])
```

**Defence 2: every batch is half real, half fresh synthetic** ("rehearsal").
The synthetic half keeps reminding the network of the general rule while the
real half teaches it what real spectra look like. `torch.cat` joins the two
halves into one batch of 128.

```python
def sample_real_rows(by_length, n, rng):
    for i in range(n):
        candidates = by_length[lengths[rng.integers(len(lengths))]]
        rows[i] = candidates[rng.integers(len(candidates))]
```

A star gives about 12 chunks of 27 days but only one of 365 days. Picking rows
uniformly would show the network 27-day chunks 12× more often. So the *length*
is picked first, then a chunk of that length: every length gets equal weight.

```python
if val["nll"] < best_nll:  # early stopping: remember the best weights
    best_nll = val["nll"]
    best_step = step + 1
    best_state = copy.deepcopy(model.state_dict())
```

**Defence 3: early stopping.** Every 100 steps the loss is measured on the
real *validation* stars (never trained on). The weights with the best
validation loss are kept. When the network starts memorising training stars,
training loss keeps falling but validation loss rises; early stopping catches
that moment.

Test stars are never loaded in this file.

The fine-tuned networks are saved to `checkpoints_finetuned/`; the originals in
`checkpoints/` are kept, so both can be evaluated and the gap measured.

---

## 13. Evaluating honestly, and the results so far

### The metrics

- **Median absolute relative error**: the median over chunks of
  |estimate/truth − 1|. Median rather than mean, because a few catastrophic
  outliers would dominate a mean.
- **Bad rate**: the share of chunks more than 10% off. This catches what the
  median hides.
- **Coverage**: the share of chunks whose true value lies inside the stated
  68% interval. If the error bars are honest, this is 68%. Higher means the
  bars are too wide (under-confident); lower means too narrow (over-confident).
  This is what "**calibrated**" means.
- **Abstention rate**: how often the network declines.

```python
z = (ln_true - result["ln_mean"]) / result["sigma_total"]
...
"dnu_in68": np.abs(z[:, 1]) <= 1.0,
```

`z` is the error measured in units of the claimed σ. If the claims are honest,
z follows a standard normal distribution, so |z| ≤ 1 about 68% of the time.

### Rules that keep it honest

- All three methods are scored on **exactly the same chunks**.
- Only **validation** stars are used. The script refuses `--split test`.
- Every network number appears next to the **baseline** number.

### Results of the 300-star run

**The data.** 300 stars were selected evenly in log ν_max; 293 were processed
(7 had no 4 consecutive quarters). That gave 7,334 chunks. The split by star
is 200 train / 51 validation / 42 test. The download took 77 minutes and the
baseline 5 minutes.

**The fine-tuning.** Each of the 5 networks ran 2,000 steps (55 seconds each).
The loss on the real validation stars, before and after, and the step that
early stopping kept:

| Member | Val NLL before | Val NLL after | Best step |
|---|---|---|---|
| 0 | −1.05 | −1.90 | 700 |
| 1 | −0.96 | −1.64 | 1000 |
| 2 | −1.45 | −2.09 | 400 |
| 3 | −1.06 | −1.90 | 900 |
| 4 | −1.69 | −2.21 | 800 |

Every member improved, and every member was best well before step 2,000.
After its best step the validation loss rose again while the training loss
kept falling: that is **overfitting**, and it is why early stopping is there.
200 stars is a small training set for a 507k-parameter network.

**The comparison on the 51 validation stars (1,301 chunks).** Median absolute
relative error:

| T (days) | Chunks | Δν: baseline | Δν: synthetic only | Δν: fine-tuned | ν_max: baseline | ν_max: synthetic only | ν_max: fine-tuned |
|---|---|---|---|---|---|---|---|
| 27 | 656 | 65% | 2.8% | 2.4% | 67% | 2.4% | 2.3% |
| 54 | 301 | 16% | 1.9% | 1.4% | 8.1% | 1.9% | 1.8% |
| 80 | 199 | 8.3% | 1.3% | 1.1% | 5.9% | 1.8% | 1.6% |
| 180 | 98 | 1.9% | 0.8% | 0.7% | 2.8% | 1.9% | 1.5% |
| 365 | 47 | 0.9% | 0.8% | 0.5% | 1.7% | 1.7% | 1.1% |

Share of chunks with Δν more than 10% off, and calibration of Δν:

| T (days) | Bad rate: baseline | Bad rate: synthetic only | Bad rate: fine-tuned | 68% coverage: synthetic only | 68% coverage: fine-tuned | 95% coverage: fine-tuned | Fine-tuned abstains |
|---|---|---|---|---|---|---|---|
| 27 | 71% | 18% | 16% | 58% | 68% | 92% | 51% |
| 54 | 55% | 14% | 9% | 58% | 65% | 89% | 29% |
| 80 | 49% | 12% | 9% | 56% | 68% | 89% | 20% |
| 180 | 32% | 6% | 6% | 61% | 71% | 88% | 8% |
| 365 | 13% | 9% | 4% | 60% | 64% | 92% | 6% |

The figure is `outputs/real_val_comparison.png`.

**How to read it.**

1. **The sim-to-real gap is small in accuracy, larger in honesty.** The
   network that never saw a real star is already within about 0.3 percentage
   points of the fine-tuned one in median error. What it gets wrong is its
   error bars: its 68% intervals hold the truth only 56–61% of the time, so
   they are too narrow. Real stars have things the simulator lacks (mixed
   modes, irregular combs, instrument noise), and a network trained only on
   the simulator does not know to be unsure about them.
2. **Fine-tuning mostly repairs the error bars.** 68% coverage moves to
   64–71%. The 95% intervals still hold only 88–92%, so the **tails** are
   too thin: when the network is wrong, it is sometimes very wrong, and a
   Gaussian error bar does not describe that.
3. **The median hides a tail.** At 27 days the fine-tuned median error is
   2.4%, yet 16% of chunks are more than 10% off. This is exactly what
   abstention is for: on the chunks where the network does answer (49% of
   them at 27 days) the median error is 1.4%.
4. **The network beats this baseline at every length, by a lot at short
   lengths.** But the baseline is lightkurve with default settings, which
   has no detection test and cannot find ν_max below about 13.5 μHz. A tuned
   classical pipeline would do better. The gap at 27 days is real; its size
   is not yet a fair number.
5. **Is the network just using the ν_max–Δν relation?** On these 51 real
   stars, applying Δν = 0.26·ν_max^0.77 to the *catalog* ν_max gives a median
   error of 4.5%. The network gets 2.4–2.8% at 27 days from the spectrum
   alone, so on real data it is doing better than the relation could, even
   with a perfect ν_max. That is some evidence that it reads more than
   ν_max. It is not proof that it reads the comb; that needs a direct test
   (chapter 15).
6. **The floor.** The catalog's own median uncertainty on these stars is
   0.4% for Δν and 1.3% for ν_max. The fine-tuned 365-day errors (0.5% and
   1.1%) are at that level, so nothing better can be claimed there.

**Three caveats that belong next to these numbers.**

- **The fine-tuned numbers are slightly optimistic.** Early stopping chose
  the best step by looking at these same validation stars. That is a mild
  form of tuning on the evaluation set. The clean number comes from the
  test stars in Phase 5.
- **51 stars, not 1,301 independent points.** The chunks of one star share
  its errors. At 365 days there are 47 chunks, so one star moves the bad
  rate by 2 percentage points.
- **The abstention threshold is still a placeholder** (σ(ln Δν) > 0.05).

---

## 14. Mass and radius (`scaling.py`)

### The idea

The mean density of a star sets Δν, and its surface gravity (with temperature)
sets ν_max. Solving those two relations for mass and radius, relative to the Sun:

```
R/R☉ = (ν_max/ν_max☉) · (Δν/Δν☉)⁻² · (T_eff/T_eff☉)^0.5
M/M☉ = (ν_max/ν_max☉)³ · (Δν/Δν☉)⁻⁴ · (T_eff/T_eff☉)^1.5
```

```python
def mass(numax, dnu, teff):
    numax_ratio = numax / NUMAX_SUN
    dnu_ratio = dnu / DNU_SUN
    teff_ratio = teff / TEFF_SUN
    return numax_ratio**3 * dnu_ratio**-4 * teff_ratio**1.5
```

**Error propagation.** For a power law y = xᵃ, the relative error is multiplied
by |a|: σ(y)/y ≈ |a| · σ(x)/x. Mass goes as Δν⁻⁴, so **a 2% error in Δν
becomes 8% in mass**, and as ν_max³, so 2% in ν_max becomes 6%. This is why
honest uncertainty on Δν matters so much.

```python
def propagate(numax_samples, dnu_samples, teff, teff_err=0.0, seed=0):
    teff_samples = teff + teff_err * rng.standard_normal(numax.shape)
    mass_samples = mass(numax, dnu, teff_samples)
    radius_samples = radius(numax, dnu, teff_samples)
    return {"mass": summarise(mass_samples), "radius": summarise(radius_samples)}
```

**Monte Carlo propagation**: instead of a formula, draw many plausible
(ν_max, Δν, T_eff) triples, push each through the relations, and look at the
spread of the results (median and the 16th and 84th percentiles). It handles
the skewness of steep power laws and any correlation between ν_max and Δν
without approximation.

---

## 15. What is still wrong, and what comes next

Being able to list these is worth more in an interview than any single number.

1. **Prior leakage.** The simulator ties Δν to ν_max with 6% scatter. On
   27-day synthetic data the network's Δν error equals what the relation alone
   gives, so it is inferring Δν from ν_max rather than measuring the comb. Its
   stated ν_max uncertainty has also been seen below the Cramér–Rao bound.
   Ideas: widen the scatter in the prior; give the network an input that makes
   the comb easier to read (an autocorrelation channel); report the "relation
   only" error next to every Δν result.
   A direct test: shuffle or smooth away the comb in real spectra and see
   whether the Δν estimate changes.
2. **Calibration.** After fine-tuning the 68% coverage is close, but the 95%
   intervals hold only about 90%. Phase 4 fixes this with **conformal
   prediction**: on validation stars, find the factor q such that
   |error| ≤ q·σ for 68% of them, then multiply every σ by q. It guarantees the
   right coverage on new data drawn the same way.
3. **Weak baseline** at low ν_max and short chunks (chapter 6).
4. **Unverified simulator relations** (the `VERIFY` comments).
5. **Abstention thresholds** are placeholders.
6. **Catalog labels are not perfect.** Their own quoted uncertainty is about
   0.4% for Δν and 1.4% for ν_max (medians over the 300-star sample). Errors below that level cannot be claimed.
7. **Test stars are untouched**, and must stay that way until Phase 5.

---

## 16. Glossary

| Term | Meaning |
|---|---|
| Aleatoric uncertainty | Uncertainty from noise in the data; cannot be reduced by a better model |
| Autograd | PyTorch's automatic differentiation |
| Backpropagation | Computing the gradient of the loss with respect to every weight by the chain rule |
| Batch | The group of samples used for one gradient step |
| Calibration | Stated uncertainties match actual error frequencies |
| Channel | One feature map: the output of one kernel along the sequence |
| Checkpoint | Saved weights and settings of a model |
| Coverage | Share of cases where the truth falls inside the stated interval |
| Cramér–Rao bound | Lower limit on the standard deviation of any unbiased estimator |
| Early stopping | Keeping the weights with the best validation loss |
| Ensemble | Several models trained independently, combined |
| Epistemic uncertainty | Uncertainty about the model itself; shows up as ensemble disagreement |
| Fine-tuning | Continuing to train a pre-trained model on new data |
| Fisher information | How sharply the likelihood depends on a parameter |
| Heteroscedastic | Noise level differs from sample to sample |
| Kernel | The small set of weights a convolution slides along the input |
| Leakage | Information about test data reaching training |
| Learning rate | Step size of gradient descent |
| Lorentzian | 1/(1+x²): spectral shape of a damped oscillation |
| Nyquist frequency | Highest frequency visible at a given sampling rate, 1/(2Δt) |
| Overfitting | Memorising training data instead of learning the general rule |
| Periodogram | Estimate of the power spectrum from a finite time series |
| Receptive field | The part of the input that can influence one output value |
| Sim-to-real gap | Performance drop from simulated to real data |
| Whittle likelihood | Likelihood of a periodogram given a model spectrum |
