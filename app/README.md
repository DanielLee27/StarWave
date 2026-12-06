# StarPulse demo app

An interactive page for feeling how the power spectrum of a red giant, and the
network's honest uncertainty about it, change with observation length and
signal strength.

## Run it

From the project root:

```powershell
.\scripts\run_app.ps1
# or
python -m uvicorn app.server:app --port 8000
```

Then open <http://127.0.0.1:8000>. Fonts load from Google Fonts; offline the
page falls back to system fonts. There is no build step and no npm.

## What is in here

| File | Job |
|---|---|
| `server.py` | FastAPI server: builds one synthetic star with `starpulse.simulate`, runs the trained ensemble and the Cramér–Rao bound when they exist, serves the page |
| `stub.py` | Placeholder estimate used **only** when no trained model can be loaded. It never looks at the spectrum. Every response that uses it says `prediction_source: "placeholder"` and the page shows a notice |
| `static/index.html`, `styles.css` | The page and its design tokens (light "plate" theme, dark theme as its positive) |
| `static/charts.js` | Hand-drawn charts: spectrum and échelle on canvas, interval strips, the across-lengths chart and the star's disc in SVG |
| `static/app.js` | Controls, requests (debounced, one in flight, latest wins), and the text of the reading |

## API

`GET /api/meta` reports the observation lengths, parameter ranges, whether a
trained model is loaded (`model_loaded`, `n_members`) and whether the
Cramér–Rao module is available.

`POST /api/simulate` takes
`{numax, dnu?, snr, white, linewidth, obs_days, seed, star_seed?, teff?, spectrum?}`
and returns the truth (including mass and radius), the true mode list, the
spectrum pooled into log-frequency bins (max and min of the data and max of the
model per bin, so narrow peaks survive), the full-resolution region
`nu_max ± 5 dnu`, and `prediction`, `derived` (mass and radius by Monte Carlo)
and `crb` when available. `spectrum: false` skips the arrays.

`GET /api/star?mission=kepler|tess&id=<KIC or TIC>&obs_days=27|54|80|180|365`
fetches a real light curve from MAST (Kepler: the first 4 consecutive quarters,
then the first clean chunk of that length; TESS: the first SPOC 2-minute sector,
averaged onto Kepler's 29.4-minute cadence, 27 days only), processes it with the
same code as the training data, and returns the pooled spectrum, `prediction`,
`derived`, and `info` with the catalog values (Yu et al. 2018 or Hon et al. 2022)
and, for Kepler, `dataset_split` when the star is one of the project's own
train/val/test stars. The page's "A real star" section (`static/realstar.js`)
uses it. With a `calibration.json` next to the weights, the intervals and the
abstention threshold are the calibrated ones (`prediction.calibrated`).

Two details worth knowing:

- **Same seed, same star, longer look.** The noise in each bin is Exp(1), as
  in the simulator, but it is taken from the periodogram of one fixed white
  series per seed. A longer observation re-uses that series and extends it, so
  scrubbing the length looks like continuing to watch the same star rather
  than re-rolling the noise.
- **Optional modules.** `starpulse.predict`, `starpulse.fisher` and
  `starpulse.scaling` are imported lazily. The server re-checks `checkpoints/`
  every few seconds, so a model that finishes training appears without a
  restart (reload the page).

## Reading the page

- Ink is what is true, cobalt is what the network claims, hatching means the
  network withheld its answer.
- The cobalt ruler above the spectrum has the network's spacing and is pinned
  to the true central radial peak (the network does not estimate the comb's
  phase). The bars on its teeth show how the spacing uncertainty adds up away
  from the pin.
- In the folded view, a wrong spacing tilts the ridges and a short observation
  smears them.
- Mass and radius draw nu_max and dnu as independent log-normals and take the
  temperature as exact.

## Tests

```powershell
python -m pytest tests/test_app.py
```

They pass with or without a trained model and with or without the
Cramér–Rao module.
