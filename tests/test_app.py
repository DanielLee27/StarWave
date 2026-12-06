"""Tests for the demo server (app/server.py).

They pass whether or not the optional modules (trained predictor, Cramer-Rao
bound) exist: when a module is missing the server must say so in the response
instead of failing, and a placeholder estimate must be labelled as such.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app import server, stub  # noqa: E402
from starpulse.constants import OBS_LENGTHS_DAYS  # noqa: E402

client = TestClient(server.app)

PREDICTION_KEYS = {
    "numax", "dnu", "numax_rel_sigma", "dnu_rel_sigma", "aleatoric", "epistemic",
    "numax_interval68", "dnu_interval68", "numax_interval95", "dnu_interval95",
    "members", "n_members", "abstain", "abstain_reasons",
}  # fmt: skip


def simulate(**overrides) -> dict:
    body = {"numax": 60.0, "snr": 8.0, "white": 20.0, "linewidth": 0.15, "obs_days": 27, "seed": 3}
    body.update(overrides)
    response = client.post("/api/simulate", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_meta():
    meta = client.get("/api/meta").json()
    assert meta["obs_lengths_days"] == list(OBS_LENGTHS_DAYS)
    assert isinstance(meta["model_loaded"], bool)
    assert isinstance(meta["crb_available"], bool)
    assert meta["n_members"] >= 0
    assert meta["prediction_source"] == ("model" if meta["model_loaded"] else "placeholder")
    assert "train_synthetic" in meta["train_command"]
    assert meta["ranges"]["numax"] == [10.0, 250.0]


def test_page_and_static_files_are_served():
    page = client.get("/")
    assert page.status_code == 200
    assert "StarPulse" in page.text
    for name in ("styles.css", "charts.js", "scenes.js", "app.js"):
        assert client.get(f"/static/{name}").status_code == 200
        assert f"/static/{name}" in page.text  # and the page actually loads it


def test_simulate_shapes_and_truth():
    data = simulate()
    truth = data["truth"]
    assert truth["numax"] == pytest.approx(60.0)
    assert truth["dnu"] == pytest.approx(0.26 * 60.0**0.77)  # default from the relation
    assert truth["linewidth"] == pytest.approx(0.15)
    assert truth["white"] == pytest.approx(20.0)

    spectrum = data["spectrum"]
    n = len(spectrum["freq"])
    assert 0 < n <= 3000
    assert len(spectrum["obs_max"]) == len(spectrum["obs_min"]) == len(spectrum["model"]) == n
    assert all(a < b for a, b in zip(spectrum["freq"], spectrum["freq"][1:]))
    assert all(lo <= hi for lo, hi in zip(spectrum["obs_min"], spectrum["obs_max"]))
    assert min(spectrum["obs_min"]) > 0

    region = data["region"]
    assert len(region["obs"]) == len(region["model"]) == len(region["background"])
    assert region["lo"] == pytest.approx(region["df"] * region["k0"])
    assert region["lo"] < truth["numax"] < region["hi"]
    # the model with modes is never below the model without them
    assert all(m >= b * (1 - 1e-4) for m, b in zip(region["model"], region["background"]))


def test_signal_strength_is_peak_height_over_background():
    data = simulate(snr=12.0)
    truth = data["truth"]
    region = data["region"]
    i = round(truth["numax"] / region["df"]) - region["k0"]
    assert truth["env_height"] / region["background"][i] == pytest.approx(12.0, rel=0.05)


def test_downsampling_keeps_narrow_peaks():
    data = simulate(obs_days=365, snr=30.0, linewidth=0.05)
    assert len(data["spectrum"]["freq"]) <= 3000
    region_peak = max(data["region"]["model"])
    pooled_peak = max(
        m for f, m in zip(data["spectrum"]["freq"], data["spectrum"]["model"])
        if data["region"]["lo"] <= f <= data["region"]["hi"]
    )  # fmt: skip
    assert pooled_peak == pytest.approx(region_peak, rel=1e-3)


def test_same_seed_same_noise_and_new_seed_new_noise():
    a, b, c = simulate(seed=5), simulate(seed=5), simulate(seed=6)
    assert a["region"]["obs"] == b["region"]["obs"]
    assert a["region"]["obs"] != c["region"]["obs"]
    assert a["region"]["model"] == c["region"]["model"]  # the star itself did not change


def test_noise_is_exponential_and_grows_coherently():
    noise = server.coherent_exp_noise(20000, seed=1)
    assert noise.mean() == pytest.approx(1.0, abs=0.03)  # Exp(1): mean 1 ...
    assert noise.var() == pytest.approx(1.0, abs=0.08)  # ... and variance 1
    assert np.array_equal(noise, server.coherent_exp_noise(20000, seed=1))
    # Watching twice as long: bin 2k of the long spectrum sits at the frequency
    # of bin k of the short one, and the two share half of their data.
    short = server.coherent_exp_noise(4000, seed=7)
    long = server.coherent_exp_noise(8001, seed=7)
    assert np.corrcoef(short, long[1::2][:4000])[0, 1] > 0.15


def test_longer_observation_has_finer_bins():
    short, long = simulate(obs_days=27), simulate(obs_days=365)
    assert long["bin_width"] < short["bin_width"]
    assert long["n_bins"] > 10 * short["n_bins"]
    assert long["bins_per_dnu"] == pytest.approx(long["truth"]["dnu"] / long["bin_width"])


def test_mass_and_radius_follow_the_scaling_relations():
    truth = simulate(teff=4800)["truth"]
    nu, dn, te = truth["numax"] / 3090.0, truth["dnu"] / 135.1, 4800 / 5777.0
    assert truth["mass"] == pytest.approx(nu**3 * dn**-4 * te**1.5, rel=1e-9)
    assert truth["radius"] == pytest.approx(nu * dn**-2 * te**0.5, rel=1e-9)
    assert 0.3 < truth["mass"] < 5  # a plausible red giant
    assert 3 < truth["radius"] < 40


def test_custom_dnu_and_validation():
    assert simulate(dnu=6.5)["truth"]["dnu"] == pytest.approx(6.5)
    assert client.post("/api/simulate", json={"numax": 60, "dnu": 30}).status_code == 422
    assert client.post("/api/simulate", json={"numax": 5}).status_code == 422
    assert client.post("/api/simulate", json={"snr": 100}).status_code == 422


def test_prediction_is_labelled_and_well_formed():
    data = simulate()
    source = data["prediction_source"]
    assert source in {"model", "placeholder", "none"}
    meta = client.get("/api/meta").json()
    if meta["model_loaded"]:
        assert source in {"model", "none"}  # never a placeholder next to a real model
    else:
        assert source == "placeholder"
        assert data["prediction_note"]
    prediction = data["prediction"]
    if source == "none":
        assert prediction is None
        return
    assert PREDICTION_KEYS <= set(prediction)
    assert isinstance(prediction["abstain"], bool)
    assert len(prediction["members"]) == prediction["n_members"]
    for name in ("numax", "dnu"):
        lo68, hi68 = prediction[f"{name}_interval68"]
        lo95, hi95 = prediction[f"{name}_interval95"]
        assert lo95 <= lo68 <= hi68 <= hi95
        assert prediction[f"{name}_rel_sigma"] > 0
    derived = data["derived"]
    assert derived["mass"]["p16"] <= derived["mass"]["median"] <= derived["mass"]["p84"]
    assert derived["radius"]["p2_5"] <= derived["radius"]["p97_5"]


def test_crb_when_available():
    data = simulate(obs_days=180)
    if not client.get("/api/meta").json()["crb_available"]:
        assert data["crb"] is None and data["crb_note"]
        return
    assert data["crb"] is not None, data["crb_note"]
    assert 0 < data["crb"]["dnu"] < 1 and 0 < data["crb"]["numax"] < 1
    # more data cannot make the bound worse
    shorter = simulate(obs_days=27)["crb"]
    if shorter is not None:
        assert data["crb"]["dnu"] < shorter["dnu"]


def test_light_request_skips_the_arrays():
    data = simulate(spectrum=False)
    assert "spectrum" not in data and "region" not in data
    assert "truth" in data and "prediction" in data and "crb" in data


def test_placeholder_stub_widens_for_short_or_weak_observations():
    short = stub.placeholder_prediction(60.0, 6.1, snr=8.0, obs_days=27)
    long = stub.placeholder_prediction(60.0, 6.1, snr=8.0, obs_days=365)
    weak = stub.placeholder_prediction(60.0, 6.1, snr=1.2, obs_days=27)
    assert PREDICTION_KEYS <= set(short)
    assert short["dnu_rel_sigma"] > long["dnu_rel_sigma"]
    assert weak["dnu_rel_sigma"] > short["dnu_rel_sigma"]
    assert weak["abstain"] and weak["abstain_reasons"]
    assert not long["abstain"]
    assert all(math.isfinite(m["dnu"]) for m in short["members"])


def test_results_endpoint_returns_the_file():
    if not server.RESULTS_FILE.exists():
        pytest.skip("outputs/real_val_comparison.json not built on this machine")
    import json

    on_disk = json.loads(server.RESULTS_FILE.read_text(encoding="utf-8"))
    response = client.get("/api/results")
    assert response.status_code == 200
    data = response.json()
    assert data["n_stars"] == on_disk["n_stars"]
    assert [row["obs_days"] for row in data["by_obs_length"]] == [
        row["obs_days"] for row in on_disk["by_obs_length"]
    ]


def test_results_endpoint_404_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RESULTS_FILE", tmp_path / "missing.json")
    response = client.get("/api/results")
    assert response.status_code == 404
    assert "eval_real.py" in response.json()["detail"]


def test_json_safe_removes_nan():
    cleaned = server.json_safe({"a": float("nan"), "b": np.float64(2.0), "c": [np.int64(3), float("inf")]})
    assert cleaned == {"a": None, "b": 2.0, "c": [3, None]}


@pytest.mark.parametrize("query", ["mission=mars&id=1", "mission=kepler&id=0",
                                   "mission=kepler&id=5&obs_days=30", "mission=tess&id=5&obs_days=54"])  # fmt: skip
def test_real_star_rejects_bad_requests(query):
    assert client.get("/api/star?" + query).status_code == 422


def test_real_star_reply_shape_without_network(monkeypatch):
    # Replace the MAST download by a simulated 27-day spectrum, so the test needs no internet.
    import torch

    from starpulse import simulate as sim

    freq, observed, _, _ = sim.simulate(1, 27, torch.Generator().manual_seed(1))
    info = {"catalog": "Yu et al. 2018", "dataset_split": "train", "numax_cat": 60.0, "dnu_cat": 6.0}
    monkeypatch.setattr(server, "real_star_spectrum",
                        lambda mission, star_id, obs_days: (freq.numpy(), observed[0].numpy(), dict(info)))  # fmt: skip
    data = client.get("/api/star?mission=kepler&id=123&obs_days=27").json()
    assert data["info"]["dataset_split"] == "train"
    assert data["teff_note"].startswith("no catalog temperature")  # no teff in info -> default, and said so
    assert len(data["spectrum"]["freq"]) == len(data["spectrum"]["obs_max"]) > 10
    if data["prediction"] is not None:
        assert PREDICTION_KEYS <= set(data["prediction"])


def test_real_star_no_data_is_a_404(monkeypatch):
    def no_data(mission, star_id, obs_days):
        raise RuntimeError("KIC 1: no Kepler long-cadence light curve found at MAST")

    monkeypatch.setattr(server, "real_star_spectrum", no_data)
    response = client.get("/api/star?mission=kepler&id=1&obs_days=27")
    assert response.status_code == 404 and "MAST" in response.json()["detail"]
