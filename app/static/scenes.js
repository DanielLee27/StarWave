/* StarPulse first screen, scroll scenes and the readout strip.
   Loaded after charts.js (it uses SP.fmt, SP.pct, SP.Spectrum) and before app.js
   (which uses SP.api, SP.stripCells, SP.strip and SP.missionName from here).
   Every number shown comes from /api/simulate or /api/results. */
(function () {
  "use strict";
  const SP = window.SP;
  const $ = (id) => document.getElementById(id);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // The star on the first screen and in scene 1: the tool's default star.
  const DEFAULT_STAR = { numax: 60, snr: 8, white: 20, linewidth: 0.15, teff: 4800, seed: 0 };

  // ---------- shared helpers ----------

  const MISSION = {
    27: "one TESS sector",
    54: "two TESS sectors",
    80: "about one Kepler quarter",
    180: "two Kepler quarters",
    365: "a year of Kepler",
  };
  SP.missionName = function (days) {
    days = Math.round(days);
    if (MISSION[days]) return MISSION[days];
    return days < 54 ? "between one and two TESS sectors" : days < 180 ? "a few months" : "most of a year";
  };

  /* POST one star to /api/simulate. star: {numax, snr, white, linewidth, teff, seed}. */
  SP.api = async function (star, obsDays, withSpectrum, signal) {
    const body = Object.assign({}, star, { obs_days: obsDays, spectrum: withSpectrum !== false });
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) throw new Error("server answered " + res.status);
    return res.json();
  };

  // ---------- the readout strip ----------

  const NU_MAX = '<span class="q">ν<sub>max</sub></span>';
  const DNU = '<span class="q">Δν</span>';

  /* One simulation response -> the strip's cells.
     kind: "fact" (about the observation), "net" (the network's claim),
     "withheld" (the network declined: no number is shown as a claim). */
  SP.stripCells = function (data) {
    const p = data.prediction, d = data.derived;
    const placeholder = data.prediction_source === "placeholder";
    const declined = !p || p.abstain;
    const claim = function (key, labelHtml, value, spread, unit, digits) {
      if (declined || value == null) {
        return { key, labelHtml, value: p ? "declines" : "no estimate", unit: "", kind: "withheld" };
      }
      return {
        key, labelHtml, kind: "net",
        value: SP.fmt(value, digits) + " ± " + SP.fmt(spread, 2),
        unit: unit + (placeholder ? " (placeholder)" : ""),
      };
    };
    const cells = [
      { key: "days", labelHtml: "Watched for", value: Math.round(data.obs_days) + " d", unit: SP.missionName(data.obs_days), kind: "fact" },
      { key: "bins", labelHtml: "Frequency bins", value: SP.fmt(data.bin_width, 2), unit: "μHz wide", kind: "fact" },
      claim("numax", NU_MAX, p && p.numax, p && p.numax * p.numax_rel_sigma, "μHz", 3),
      claim("dnu", DNU, p && p.dnu, p && p.dnu * p.dnu_rel_sigma, "μHz", 3),
      claim("mass", "Mass", d && d.mass.median, d && (d.mass.p84 - d.mass.p16) / 2, "M☉", 2),
    ];
    cells.push({
      key: "verdict", labelHtml: "Verdict", kind: declined ? "withheld" : "net", verdict: true,
      value: declined ? "declines" : "answers", unit: "",
    });
    return cells;
  };

  /* SP.strip.set(sectionId, cells): remember the cells for a section. The strip
     shows the cells of the section that crosses the line 60% down the screen. */
  SP.strip = (function () {
    const bar = $("readout"), host = $("readout-cells");
    const store = new Map();
    let active = null, shown = null;

    function render() {
      const cells = store.get(active);
      if (cells === shown) return;
      shown = cells;
      host.textContent = "";
      bar.hidden = !cells || !cells.length;
      if (!cells) return;
      for (const c of cells) {
        const cell = document.createElement("div");
        cell.className = "readout-cell " + c.kind + " key-" + c.key + (c.verdict ? " verdict-cell" : "");
        const label = document.createElement("span");
        label.className = "label";
        label.innerHTML = c.labelHtml; // labels are constants written in this file
        const value = document.createElement("span");
        value.className = "value";
        value.textContent = c.value;
        if (c.unit) {
          const unit = document.createElement("span");
          unit.className = "unit";
          unit.textContent = c.unit;
          value.appendChild(unit);
        }
        cell.append(label, value);
        host.appendChild(cell);
      }
    }

    function pickActive() {
      const line = window.innerHeight * 0.6;
      let found = null;
      document.querySelectorAll("[data-strip]").forEach(function (el) {
        const r = el.getBoundingClientRect();
        if (r.top <= line && r.bottom > line) found = el.dataset.strip;
      });
      if (found !== active) { active = found; render(); }
    }

    let ticking = false;
    function onScroll() {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(function () { ticking = false; pickActive(); });
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    pickActive();

    return {
      set(id, cells) { store.set(id, cells); if (id === active) render(); },
    };
  })();

  // ---------- top bar ----------

  const topbar = $("topbar");
  function syncTopbar() { topbar.classList.toggle("solid", window.scrollY > 40); }
  window.addEventListener("scroll", syncTopbar, { passive: true });
  syncTopbar();

  // ---------- first screen ----------

  /* SVG path through (log f, log P) points, in a 1200 x 300 box. */
  function spectrumPath(freq, power, box) {
    const lx0 = Math.log(box.f0), lx1 = Math.log(box.f1);
    const ly0 = Math.log(box.p0), ly1 = Math.log(box.p1);
    let d = "";
    for (let i = 0; i < freq.length; i++) {
      if (freq[i] < box.f0 || freq[i] > box.f1) continue;
      const x = (1200 * (Math.log(freq[i]) - lx0)) / (lx1 - lx0);
      const y = 300 * (1 - (Math.log(Math.max(power[i], box.p0)) - ly0) / (ly1 - ly0));
      d += (d ? "L" : "M") + x.toFixed(1) + "," + y.toFixed(1);
    }
    return d;
  }

  function drawHeroSpectrum(short, long) {
    const svg = $("hero-spectrum");
    const model = long.spectrum.model;
    const box = {
      f0: 1, f1: long.nyquist,
      p0: Math.min.apply(null, model) / 3,
      p1: Math.max.apply(null, model) * 2.5,
    };
    svg.innerHTML =
      '<path class="obs" vector-effect="non-scaling-stroke" d="' + spectrumPath(short.spectrum.freq, short.spectrum.obs_max, box) + '"/>' +
      '<path class="model" vector-effect="non-scaling-stroke" d="' + spectrumPath(long.spectrum.freq, model, box) + '"/>';
  }

  function heroCaption() {
    // A mode at nu_max completes one cycle in 1/nu_max seconds.
    const hours = 1 / (DEFAULT_STAR.numax * 1e-6) / 3600;
    $("hero-caption").innerHTML = "A real star with " + NU_MAX + " = " + DEFAULT_STAR.numax +
      " μHz pulses once every " + SP.fmt(hours, 2) + " hours. The rings are sped up.";
  }

  async function startHero() {
    heroCaption();
    try {
      const short = await SP.api(DEFAULT_STAR, 27, true);
      SP.strip.set("hero", SP.stripCells(short));
      const long = await SP.api(DEFAULT_STAR, 365, true);
      drawHeroSpectrum(short, long);
      return short;
    } catch (err) {
      console.warn("StarPulse first screen:", err.message);
      return null;
    }
  }

  SP.scenes = { DEFAULT_STAR, reduceMotion, ready: startHero() };
})();
