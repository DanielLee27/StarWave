"""StarPulse demo server.

Run from the project root:

    python -m uvicorn app.server:app --port 8000

Three endpoints feed the static page in app/static:

    GET  /api/meta      what the server can do (model loaded? Cramer-Rao available?)
    POST /api/simulate  one synthetic star observed for `obs_days`, plus the
                        network's estimate and the Cramer-Rao bound when available
    GET  /api/results   outputs/real_val_comparison.json (real validation stars)

The trained network (starpulse.predict), the Cramer-Rao bound (starpulse.fisher)
and the scaling relations (starpulse.scaling) are optional: each is imported
lazily and the response says plainly which of them was used. When there is no
trained network the estimate comes from app/stub.py and is labelled
"placeholder" so the page can never pass it off as a result.
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from starpulse import simulate
from starpulse.constants import (
    DNU_SUN,
    KEPLER_LC_NYQUIST,
    NUMAX_MAX,
    NUMAX_MIN,
    NUMAX_SUN,
    OBS_LENGTHS_DAYS,
    TEFF_SUN,
    bin_width_uhz,
)

from . import stub

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
PROJECT_ROOT = APP_DIR.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
TRAIN_COMMAND = "python scripts/train_synthetic.py"
RESULTS_FILE = PROJECT_ROOT / "outputs" / "real_val_comparison.json"
RESULTS_COMMAND = "python scripts/eval_real.py --name real_300"

MAX_OVERVIEW_POINTS = 1600  # log-frequency bins sent for the whole-spectrum view
REGION_HALF_WIDTH_DNU = 5.0  # full-resolution window: nu_max +- this many dnu
DNU_RATIO_RANGE = (0.7, 1.4)  # allowed dnu relative to 0.26 * numax^0.77
N_PROPAGATION_DRAWS = 4000

RANGES = {
    "numax": [NUMAX_MIN, NUMAX_MAX],
    "snr": [1.0, 30.0],
    "white": [0.5, 500.0],
    "linewidth": [0.05, 0.40],
    "obs_days": [20.0, 1500.0],
    "teff": [3800.0, 5600.0],
    "dnu_ratio": list(DNU_RATIO_RANGE),
}


def default_dnu(numax: float) -> float:
    """Stello et al. 2009: dnu ~ 0.26 * numax^0.77 (uHz)."""
    return 0.26 * numax**0.77


class SimulateRequest(BaseModel):
    numax: float = Field(60.0, ge=RANGES["numax"][0], le=RANGES["numax"][1])
    dnu: float | None = Field(None, gt=0)
    snr: float = Field(8.0, ge=RANGES["snr"][0], le=RANGES["snr"][1])
    white: float = Field(20.0, ge=RANGES["white"][0], le=RANGES["white"][1])
    linewidth: float = Field(0.15, ge=RANGES["linewidth"][0], le=RANGES["linewidth"][1])
    obs_days: float = Field(27.0, ge=RANGES["obs_days"][0], le=RANGES["obs_days"][1])
    seed: int = Field(0, ge=0, le=2**31 - 1)  # noise realisation
    star_seed: int = Field(0, ge=0, le=2**31 - 1)  # granulation / envelope draws
    teff: float = Field(4800.0, ge=RANGES["teff"][0], le=RANGES["teff"][1])
    spectrum: bool = True  # False: skip the arrays (used for the across-lengths view)


# --------------------------------------------------------------------------
# Optional modules, imported lazily so the app works while they do not exist.
# --------------------------------------------------------------------------

_predictor_lock = threading.Lock()
_predictor_state: dict = {"predictor": None, "note": "not checked yet", "checked_at": 0.0}
PREDICTOR_RETRY_SECONDS = 5.0


def get_predictor():
    """The trained ensemble, or None. Re-checks every few seconds until one loads,
    so finishing a training run does not require restarting the server."""
    with _predictor_lock:
        state = _predictor_state
        if time.monotonic() - state["checked_at"] < PREDICTOR_RETRY_SECONDS and state["checked_at"]:
            return state["predictor"]
        state["checked_at"] = time.monotonic()
        # Reload only when the set of checkpoint files changed (e.g. another
        # ensemble member finished training while the server was running).
        try:
            files = tuple(
                (p.name, p.stat().st_mtime_ns) for p in sorted(CHECKPOINT_DIR.glob("member_*.pt"))
            )
        except OSError:
            files = ()
        if state["predictor"] is not None and files == state.get("files"):
            return state["predictor"]
        try:
            from starpulse.predict import load_predictor
        except Exception as exc:  # module not written yet, or broken
            state["note"] = f"starpulse.predict is not available ({type(exc).__name__})"
            return state["predictor"]
        try:
            state["predictor"] = load_predictor(str(CHECKPOINT_DIR))
            state["files"] = files
            state["note"] = "trained ensemble loaded"
        except FileNotFoundError:
            state["predictor"] = None
            state["note"] = "no trained model in checkpoints/"
        except Exception as exc:
            # e.g. a checkpoint that is still being written: keep what we had
            if state["predictor"] is None:
                state["note"] = f"could not load the model ({type(exc).__name__}: {exc})"
        return state["predictor"]


def predictor_members(predictor) -> int | None:
    for name in ("n_members", "num_members"):
        value = getattr(predictor, name, None)
        if isinstance(value, int):
            return value
    for name in ("models", "members"):
        value = getattr(predictor, name, None)
        if value is not None:
            try:
                return len(value)
            except TypeError:
                pass
    return None


def get_crb_function():
    try:
        from starpulse.fisher import crb

        return crb
    except Exception:
        return None


_crb_lock = threading.Lock()
_predict_lock = threading.Lock()


@functools.lru_cache(maxsize=2048)
def _crb_cached(theta_key: tuple, obs_days: float) -> tuple[float, float] | None:
    crb = get_crb_function()
    if crb is None:
        return None
    theta = {
        name: torch.tensor([value], dtype=torch.float64)
        for name, value in zip(simulate.PARAM_NAMES, theta_key)
    }
    import warnings

    # One at a time: torch.func transforms and the warnings filter are not
    # safe to use from several request threads at once.
    with _crb_lock, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bounds = crb(theta, obs_days)
    # fisher.py warns when it had to fall back to a pseudo-inverse; that bound
    # is too optimistic, so do not show it.
    if any("pseudo-inverse" in str(w.message) for w in caught):
        return None
    return float(bounds["numax"]), float(bounds["dnu"])


def scaling_mass_radius(numax, dnu, teff):
    """(mass, radius) in solar units; uses starpulse.scaling when it exists."""
    try:
        from starpulse.scaling import mass, radius

        return mass(numax, dnu, teff), radius(numax, dnu, teff)
    except Exception:
        nu, dn, te = numax / NUMAX_SUN, dnu / DNU_SUN, teff / TEFF_SUN
        return nu**3 * dn**-4 * te**1.5, nu * dn**-2 * te**0.5


# --------------------------------------------------------------------------
# Building the star and its spectrum
# --------------------------------------------------------------------------


def build_theta(req: SimulateRequest) -> dict[str, torch.Tensor]:
    """One star: prior draws for the nuisance parameters, user values on top."""
    generator = torch.Generator().manual_seed(req.star_seed)
    theta = simulate.sample_prior(1, generator, numax_range=(req.numax, req.numax))
    f64 = torch.float64

    numax = torch.tensor([req.numax], dtype=f64)
    dnu_value = req.dnu if req.dnu is not None else default_dnu(req.numax)
    dnu = torch.tensor([dnu_value], dtype=f64)

    # Keep this star's random offset in eps, but re-centre it on the chosen dnu.
    eps_offset = theta["eps"] - (0.60 + 0.63 * torch.log10(theta["dnu"]))
    theta["eps"] = 0.60 + 0.63 * torch.log10(dnu) + eps_offset
    theta["numax"] = numax
    theta["dnu"] = dnu
    theta["linewidth"] = torch.tensor([req.linewidth], dtype=f64)
    theta["white"] = torch.tensor([req.white], dtype=f64)
    theta["env_height"] = background_at_numax(theta) * req.snr
    return {name: theta[name] for name in simulate.PARAM_NAMES}


def background_at_numax(theta: dict[str, torch.Tensor]) -> torch.Tensor:
    """White noise plus attenuated granulation at nu_max (same formula as the prior)."""
    numax = theta["numax"]
    gran = theta["a1"] / (1.0 + (numax / theta["b1"]) ** 4) + theta["a2"] / (
        1.0 + (numax / theta["b2"]) ** 4
    )
    return theta["white"] + simulate.attenuation(numax) * gran


def coherent_exp_noise(n_bins: int, seed: int) -> np.ndarray:
    """Exp(1) multipliers for `n_bins` periodogram bins.

    They are the periodogram of the first 2*n_bins+2 samples of one fixed white
    Gaussian series per seed. For white noise the bins are exactly independent
    Exp(1), i.e. the same statistics as `simulate.add_noise`. The benefit: a
    longer observation re-uses the same series and adds to it, so the spectrum
    evolves the way it would if you kept watching the same star.
    """
    n_samples = 2 * n_bins + 2
    series = np.random.default_rng(seed).standard_normal(n_samples)
    spectrum = np.fft.rfft(series)[1 : n_bins + 1]
    return (spectrum.real**2 + spectrum.imag**2) / n_samples


def pool_log_bins(freq: np.ndarray, columns: dict[str, np.ndarray], max_points: int) -> dict:
    """Reduce a spectrum to at most `max_points` log-frequency bins.

    Every output bin carries the max and min of the noisy data and the max of
    the model, so a narrow peak cannot disappear between two plotted points.
    """
    log_f = np.log(freq)
    span = log_f[-1] - log_f[0]
    ids = np.minimum(((log_f - log_f[0]) / span * max_points).astype(np.int64), max_points - 1)
    starts = np.flatnonzero(np.diff(ids, prepend=-1))
    counts = np.diff(np.append(starts, len(freq)))
    out = {"freq": np.exp(np.add.reduceat(log_f, starts) / counts)}
    out["obs_max"] = np.maximum.reduceat(columns["obs"], starts)
    out["obs_min"] = np.minimum.reduceat(columns["obs"], starts)
    out["model"] = np.maximum.reduceat(columns["model"], starts)
    return out


def rounded(values: np.ndarray, digits: int = 5) -> list[float]:
    """Round to significant digits (keeps the JSON small)."""
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        magnitude = np.where(values != 0, np.floor(np.log10(np.abs(values))), 0.0)
    factor = 10.0 ** (digits - 1 - magnitude)
    return (np.round(values * factor) / factor).tolist()


def json_safe(obj):
    """Plain Python types only; NaN/inf become None (JSON has no NaN)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return json_safe(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj


def propagate_mass_radius(prediction: dict, teff: float, seed: int) -> dict | None:
    """Monte Carlo through the scaling relations.

    nu_max and dnu are drawn as independent log-normals with the predicted
    relative sigmas (the predictor does not report their correlation).
    """
    try:
        numax, dnu = float(prediction["numax"]), float(prediction["dnu"])
        s_numax, s_dnu = float(prediction["numax_rel_sigma"]), float(prediction["dnu_rel_sigma"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and v > 0 for v in (numax, dnu)):
        return None
    if not all(math.isfinite(v) and v >= 0 for v in (s_numax, s_dnu)):
        return None
    rng = np.random.default_rng(seed)
    numax_draws = numax * np.exp(s_numax * rng.standard_normal(N_PROPAGATION_DRAWS))
    dnu_draws = dnu * np.exp(s_dnu * rng.standard_normal(N_PROPAGATION_DRAWS))
    mass_draws, radius_draws = scaling_mass_radius(numax_draws, dnu_draws, teff)

    def summary(draws) -> dict[str, float]:
        p2, p16, p50, p84, p97 = np.percentile(np.asarray(draws), [2.5, 16, 50, 84, 97.5])
        return {"median": p50, "p16": p16, "p84": p84, "p2_5": p2, "p97_5": p97}

    return {"mass": summary(mass_draws), "radius": summary(radius_draws)}


def run_simulation(req: SimulateRequest) -> dict:
    relation = default_dnu(req.numax)
    if req.dnu is not None:
        ratio = req.dnu / relation
        if not DNU_RATIO_RANGE[0] <= ratio <= DNU_RATIO_RANGE[1]:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"dnu must be within {DNU_RATIO_RANGE[0]}-{DNU_RATIO_RANGE[1]} times "
                    f"0.26*numax^0.77 = {relation:.3f} uHz"
                ),
            )

    theta = build_theta(req)
    freq_t = simulate.frequency_grid(req.obs_days)
    with torch.no_grad():
        mean_t = simulate.mean_psd(freq_t, theta)[0]
        background_theta = dict(theta)
        background_theta["env_height"] = torch.zeros_like(theta["env_height"])
        background_t = simulate.mean_psd(freq_t, background_theta)[0]
        mode_freq = simulate.mode_frequencies(theta)[0]  # [N_ORDERS, 3]

    freq = freq_t.numpy()
    mean = mean_t.numpy()
    background = background_t.numpy()
    observed = mean * coherent_exp_noise(len(freq), req.seed)

    numax = float(theta["numax"][0])
    dnu = float(theta["dnu"][0])
    df = bin_width_uhz(req.obs_days)

    true_mass, true_radius = scaling_mass_radius(numax, dnu, req.teff)
    truth = {name: float(theta[name][0]) for name in simulate.PARAM_NAMES}
    truth.update(
        snr=req.snr,
        teff=req.teff,
        mass=float(true_mass),
        radius=float(true_radius),
        dnu_relation=relation,
    )

    # True mode list (for marking the real comb on the plots).
    env_width = float(theta["env_width"][0])
    n_centre = round(numax / dnu - float(theta["eps"][0]))
    modes = []
    for i in range(mode_freq.shape[0]):
        for j, ell in enumerate(simulate.MODE_DEGREES):
            nu = float(mode_freq[i, j])
            if not 0 < nu < KEPLER_LC_NYQUIST:
                continue
            weight = simulate.MODE_VISIBILITY[j] * math.exp(-0.5 * ((nu - numax) / env_width) ** 2)
            modes.append(
                {"nu": nu, "l": ell, "n": int(n_centre + i - simulate.N_ORDERS // 2), "w": weight}
            )

    out: dict = {
        "obs_days": req.obs_days,
        "seed": req.seed,
        "bin_width": df,
        "n_bins": int(len(freq)),
        "nyquist": KEPLER_LC_NYQUIST,
        "bins_per_dnu": dnu / df,
        "truth": truth,
        "modes": modes,
    }

    if req.spectrum:
        pooled = pool_log_bins(freq, {"obs": observed, "model": mean}, MAX_OVERVIEW_POINTS)
        out["spectrum"] = {key: rounded(values) for key, values in pooled.items()}

        lo = max(numax - REGION_HALF_WIDTH_DNU * dnu, freq[0])
        hi = min(numax + REGION_HALF_WIDTH_DNU * dnu, freq[-1])
        i0 = int(np.searchsorted(freq, lo, side="left"))
        i1 = int(np.searchsorted(freq, hi, side="right"))
        out["region"] = {
            "k0": i0 + 1,  # freq[i] = df * (k0 + i)
            "df": df,
            "lo": float(freq[i0]),
            "hi": float(freq[i1 - 1]),
            "obs": rounded(observed[i0:i1]),
            "model": rounded(mean[i0:i1]),
            "background": rounded(background[i0:i1]),
        }

    # --- the estimate -------------------------------------------------------
    prediction = None
    source = "none"
    note = ""
    predictor = get_predictor()
    if predictor is not None:
        try:
            with _predict_lock, torch.no_grad():
                prediction = predictor.predict(freq, observed, req.obs_days)
            source = "model"
        except Exception as exc:
            note = f"the trained network raised {type(exc).__name__}: {exc}"
    else:
        prediction = stub.placeholder_prediction(numax, dnu, req.snr, req.obs_days, req.seed)
        source = "placeholder"
        note = _predictor_state["note"]

    out["prediction"] = prediction
    out["prediction_source"] = source
    out["prediction_note"] = note
    out["derived"] = (
        propagate_mass_radius(prediction, req.teff, req.seed) if prediction is not None else None
    )

    # --- the Cramer-Rao bound -------------------------------------------------
    out["crb"] = None
    out["crb_note"] = ""
    if get_crb_function() is None:
        out["crb_note"] = "starpulse.fisher is not available"
    else:
        try:
            key = tuple(float(theta[name][0]) for name in simulate.PARAM_NAMES)
            bounds = _crb_cached(key, float(req.obs_days))
            if bounds is not None and all(math.isfinite(b) and b > 0 for b in bounds):
                out["crb"] = {"numax": bounds[0], "dnu": bounds[1]}
            else:
                out["crb_note"] = "the bound is not finite for this star"
        except Exception as exc:
            out["crb_note"] = f"could not compute the bound ({type(exc).__name__}: {exc})"

    return json_safe(out)


# --------------------------------------------------------------------------
# A real star: Kepler (KIC) or TESS (TIC)
# --------------------------------------------------------------------------

DEFAULT_TEFF = 4800.0  # used only when no catalog lists the star; the reply says so
_real_lock = threading.Lock()  # one MAST download at a time


def dataset_split(kic: int) -> str | None:
    """'train' / 'val' / 'test' if this KIC is in a built dataset, else None.

    A star's split depends on its ID alone (splits.stable_split_of_star), so
    being listed in any data/processed/*_index.csv is enough to know it.
    """
    import pandas as pd

    for index in sorted((PROJECT_ROOT / "data" / "processed").glob("*_index.csv")):
        listed = pd.read_csv(index, usecols=["kic", "split"]).drop_duplicates("kic")
        match = listed[listed["kic"] == kic]
        if len(match):
            return str(match["split"].iloc[0])
    return None


def real_star_spectrum(mission: str, star_id: int, obs_days: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """(freq, psd, info) for a real star, processed exactly like the training data."""
    if mission == "tess":
        from starpulse.data_tess import load_hon2022_catalog, tess_spectrum

        freq, psd, info = tess_spectrum(star_id, obs_days=27.0)
        catalog = load_hon2022_catalog()
        row = catalog[catalog["tic"] == star_id]
        info["catalog"] = "Hon et al. 2022 (HD-TESS)"
    else:
        from starpulse.data_kepler import (
            cut_chunks,
            detrend,
            download_light_curve,
            load_yu2018_catalog,
            power_spectrum,
        )

        star = download_light_curve(star_id, n_quarters=4)
        time_days, flux_ppm = detrend(star["time"], star["flux"], star["quarter"])
        chunks = cut_chunks(time_days, flux_ppm, obs_days)
        if not chunks:
            raise ValueError(f"no gap-free {obs_days}-day stretch in this star's first 4 quarters")
        freq, psd = power_spectrum(*chunks[0], obs_days=obs_days)
        catalog = load_yu2018_catalog()
        row = catalog[catalog["kic"] == star_id]
        info = {"catalog": "Yu et al. 2018", "dataset_split": dataset_split(star_id)}
    if len(row):
        r = row.iloc[0]
        info.update(numax_cat=float(r["numax"]), dnu_cat=float(r["dnu"]), teff=float(r["teff"]))
    return freq, psd, info


def run_real_star(mission: str, star_id: int, obs_days: int) -> dict:
    with _real_lock:
        freq, psd, info = real_star_spectrum(mission, star_id, obs_days)
    teff = info.get("teff")
    teff_note = "" if teff and math.isfinite(teff) else f"no catalog temperature; {DEFAULT_TEFF:.0f} K assumed"
    teff = teff if not teff_note else DEFAULT_TEFF
    predictor = get_predictor()
    prediction = None
    if predictor is not None:
        with _predict_lock, torch.no_grad():
            prediction = predictor.predict(freq, psd, float(obs_days))
    pooled = pool_log_bins(freq, {"obs": psd, "model": psd}, MAX_OVERVIEW_POINTS)
    return json_safe({
        "mission": mission, "id": star_id, "obs_days": obs_days, "info": info,
        "teff_used": teff, "teff_note": teff_note,
        "spectrum": {"freq": rounded(pooled["freq"]), "obs_max": rounded(pooled["obs_max"])},
        "prediction": prediction,
        "prediction_note": "" if predictor is not None else _predictor_state["note"],
        "derived": propagate_mass_radius(prediction, teff, 0) if prediction else None,
    })  # fmt: skip


# --------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------

@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(
    title="StarPulse demo",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)


def _warm_up() -> None:
    """Load the model and run one simulation so the first visitor does not wait
    for PyTorch's one-off start-up costs."""
    try:
        run_simulation(SimulateRequest(spectrum=False))
    except Exception:
        pass


@app.get("/api/meta")
def meta() -> dict:
    predictor = get_predictor()
    return json_safe(
        {
            "obs_lengths_days": list(OBS_LENGTHS_DAYS),
            "ranges": RANGES,
            "defaults": SimulateRequest().model_dump(),
            "nyquist": KEPLER_LC_NYQUIST,
            "dnu_relation": {"coefficient": 0.26, "exponent": 0.77},
            "solar": {"numax": NUMAX_SUN, "dnu": DNU_SUN, "teff": TEFF_SUN},
            "model_loaded": predictor is not None,
            "n_members": predictor_members(predictor) if predictor is not None else 0,
            "model_note": _predictor_state["note"],
            "prediction_source": "model" if predictor is not None else "placeholder",
            "crb_available": get_crb_function() is not None,
            "train_command": TRAIN_COMMAND,
        }
    )


@app.post("/api/simulate")
def simulate_endpoint(req: SimulateRequest) -> dict:
    return run_simulation(req)


@app.get("/api/star")
def star_endpoint(mission: str = "kepler", id: int = 4448777, obs_days: int = 27) -> dict:
    """Fetch a real light curve from MAST and answer for it (slow on first use: a download)."""
    if mission not in ("kepler", "tess"):
        raise HTTPException(status_code=422, detail="mission must be 'kepler' or 'tess'")
    if not 0 < id < 10**10:
        raise HTTPException(status_code=422, detail="id must be a positive KIC or TIC number")
    if obs_days not in OBS_LENGTHS_DAYS or (mission == "tess" and obs_days != 27):
        raise HTTPException(status_code=422, detail="obs_days must be one of 27, 54, 80, 180, 365 (TESS: 27)")
    try:
        return run_real_star(mission, id, obs_days)
    except (RuntimeError, ValueError) as exc:  # no data at MAST, no clean chunk, ...
        raise HTTPException(status_code=404, detail=str(exc)) from None


@app.get("/api/results")
def results() -> dict:
    """The real-star validation comparison, exactly as scripts/eval_real.py wrote it.

    The page draws its "against real stars" scene from this, so no result is
    ever typed into the HTML.
    """
    try:
        return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"No validation results yet ({RESULTS_FILE.name}). Run: {RESULTS_COMMAND}",
        ) from None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


class NoCacheStatic(StaticFiles):
    """Static files that the browser always revalidates (this is a local dev tool)."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", NoCacheStatic(directory=STATIC_DIR), name="static")
