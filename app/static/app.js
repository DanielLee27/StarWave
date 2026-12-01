/* StarPulse page logic: controls -> /api/simulate -> charts and the reading. */
(function () {
  "use strict";
  const SP = window.SP;
  const $ = (id) => document.getElementById(id);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  const STOPS = [27, 54, 80, 180, 365];
  const MISSION = {
    27: "one TESS sector",
    54: "two TESS sectors",
    80: "about one Kepler quarter",
    180: "two Kepler quarters",
    365: "a year of Kepler",
  };
  const PRESETS = {
    clear: { numax: 90, dnuOffset: 0, snr: 18, white: 8, linewidth: 0.12 },
    faint: { numax: 60, dnuOffset: 0, snr: 2.5, white: 120, linewidth: 0.2 },
    slow: { numax: 18, dnuOffset: 0, snr: 10, white: 20, linewidth: 0.1 },
  };

  const state = {
    numax: 60, dnuOffset: 0, snr: 8, white: 20, linewidth: 0.15, teff: 4800,
    obsDays: 27, seed: 0,
    view: "whole", fold: "est",
    data: null, sweep: null, meta: null,
  };

  // ---------- slider mappings ----------

  const logMap = (lo, hi) => ({
    toValue: (pos) => Math.exp(Math.log(lo) + (pos / 1000) * Math.log(hi / lo)),
    toPos: (v) => Math.round((1000 * Math.log(v / lo)) / Math.log(hi / lo)),
  });
  const maps = { numax: logMap(10, 250), snr: logMap(1, 30), white: logMap(0.5, 500), obs: logMap(27, 365) };
  const relationDnu = (numax) => 0.26 * Math.pow(numax, 0.77);
  const currentDnu = () => relationDnu(state.numax) * (1 + state.dnuOffset / 100);

  function requestBody(obsDays, withSpectrum) {
    return {
      numax: +state.numax.toPrecision(4),
      dnu: +currentDnu().toPrecision(5),
      snr: +state.snr.toPrecision(3),
      white: +state.white.toPrecision(3),
      linewidth: state.linewidth,
      teff: state.teff,
      obs_days: obsDays,
      seed: state.seed,
      spectrum: withSpectrum,
    };
  }

  // ---------- charts ----------

  const spectrum = SP.Spectrum($("spectrum"), function (pt) {
    const out = $("spectrum-readout");
    if (!pt) { out.textContent = "Point at the spectrum to read it."; return; }
    out.innerHTML = "<b>" + SP.fmt(pt.f, 4) + "</b> μHz, observed <b>" + SP.fmt(pt.obs, 3) +
      "</b>, true <b>" + SP.fmt(pt.model, 3) + "</b> ppm²/μHz";
  });
  const echelle = SP.Echelle($("echelle"));

  // ---------- requests: one in flight, latest wins ----------

  const cache = new Map();
  let inFlight = null;   // {key, controller, started}
  let queued = false;
  let debounceTimer = 0;

  function schedule(delay) {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(load, delay == null ? 50 : delay);
  }

  async function load() {
    const body = requestBody(state.obsDays, true);
    const key = JSON.stringify(body);
    if (cache.has(key)) { show(cache.get(key)); return; }
    if (inFlight) {
      if (inFlight.key === key) return;
      // A slow request for parameters nobody is looking at any more: cancel it.
      if (performance.now() - inFlight.started > 400) inFlight.controller.abort();
      queued = true;
      return;
    }
    const controller = new AbortController();
    inFlight = { key, controller, started: performance.now() };
    $("spectrum-wrap").classList.add("stale");
    $("echelle-wrap").classList.add("stale");
    try {
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: key,
        signal: controller.signal,
      });
      if (!res.ok) throw new Error("server answered " + res.status);
      const data = await res.json();
      cache.set(key, data);
      if (cache.size > 60) cache.delete(cache.keys().next().value);
      $("server-notice").hidden = true;
      show(data);
    } catch (err) {
      if (err.name !== "AbortError") {
        $("server-notice").hidden = false;
        console.warn("StarPulse request failed:", err.message);
      }
    } finally {
      inFlight = null;
      if (queued) { queued = false; load(); }
      else { $("spectrum-wrap").classList.remove("stale"); $("echelle-wrap").classList.remove("stale"); }
    }
  }

  // The same star at all five lengths (no spectra, so these are small).
  let sweepController = null, sweepTimer = 0, sweepKey = "";
  function scheduleSweep() {
    clearTimeout(sweepTimer);
    sweepTimer = setTimeout(loadSweep, 350);
  }
  async function loadSweep() {
    const key = JSON.stringify(requestBody(0, false));
    if (key === sweepKey && state.sweep) return;
    if (sweepController) sweepController.abort();
    const controller = (sweepController = new AbortController());
    try {
      const rows = await Promise.all(STOPS.map(async function (days) {
        const res = await fetch("/api/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(requestBody(days, false)),
          signal: controller.signal,
        });
        if (!res.ok) throw new Error("server answered " + res.status);
        const d = await res.json();
        return { days, pred: d.prediction, crb: d.crb, source: d.prediction_source };
      }));
      sweepKey = key;
      state.sweep = rows;
      drawSweep();
    } catch (err) {
      if (err.name !== "AbortError") console.warn("StarPulse sweep failed:", err.message);
    }
  }
  function drawSweep() {
    SP.renderSweep($("sweep-chart"), state.sweep || [], state.obsDays, setObsDays);
  }

  // ---------- rendering the reading ----------

  const MU = " μHz";

  function highLow(est, truth) {
    const d = est / truth - 1;
    if (Math.abs(d) < 0.0005) return "on the truth";
    return SP.pct(Math.abs(d)) + (d > 0 ? " high" : " low");
  }

  function renderQuantity(name, key, data) {
    const p = data.prediction, t = data.truth, box = $("q-" + key);
    const withheld = !!(p && p.abstain);
    box.classList.toggle("withheld", withheld);
    if (!p || p[key] == null) {
      $("v-" + key).textContent = "no estimate";
      $("t-" + key).textContent = "truth " + SP.fmt(t[key], 4) + MU;
    } else {
      const rel = p[key + "_rel_sigma"];
      $("v-" + key).innerHTML = SP.fmt(p[key], 4) + "<small>μHz ±" + SP.pct(rel) + (withheld ? ", withheld" : "") + "</small>";
      $("t-" + key).textContent = "truth " + SP.fmt(t[key], 4) + MU + ", estimate " + highLow(p[key], t[key]);
    }
    SP.renderStrip($("s-" + key), {
      name,
      truth: t[key],
      est: p ? p[key] : null,
      i68: p ? p[key + "_interval68"] : null,
      i95: p ? p[key + "_interval95"] : null,
      members: p && p.members ? p.members.map((m) => ({ v: m[key], s: m[key] * (m[key + "_sigma"] || 0) })) : [],
      crbRel: data.crb ? data.crb[key] : null,
      withheld,
      placeholder: data.prediction_source !== "model",
    });
  }

  function renderVerdict(data) {
    const v = $("verdict"), p = data.prediction;
    v.className = "verdict";
    const days = Math.round(data.obs_days);
    if (!p) {
      v.classList.add("none");
      v.textContent = "No estimate for this spectrum" + (data.prediction_note ? ": " + data.prediction_note + "." : ".");
      return;
    }
    const who = data.prediction_source === "model" ? "The network" : "The placeholder";
    if (p.abstain) {
      v.classList.add("abstain");
      let html = "<strong>" + who + " declines to answer.</strong> " + days +
        " days of this star do not hold enough signal to measure the spacing, and saying so is the correct result.";
      if (p.abstain_reasons && p.abstain_reasons.length) {
        const tidy = (r) => escapeHtml(String(r)).replace(/\bdnu\b/g, "Δν").replace(/\bnu_max\b/g, "ν_max").replace(/\buHz\b/g, "μHz");
        html += "<ul>" + p.abstain_reasons.map((r) => "<li>" + tidy(r) + "</li>").join("") + "</ul>";
      }
      v.innerHTML = html;
    } else {
      v.innerHTML = "<strong>" + who + " commits to an answer.</strong> From " + days + " days it puts the spacing within ±" +
        SP.pct(p.dnu_rel_sigma) + " and the hump within ±" + SP.pct(p.numax_rel_sigma) + " (68%).";
    }
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));
  }

  function renderSplit(data) {
    const p = data.prediction, host = $("split-rows");
    host.textContent = "";
    if (!p || !p.aleatoric || !p.epistemic) { $("split").hidden = true; return; }
    $("split").hidden = false;
    const n = p.n_members || (p.members ? p.members.length : 0);
    [["dnu", "Δν", ""], ["numax", "ν", "max"]].forEach(function (q) {
      const a = p.aleatoric[q[0]], e = p.epistemic[q[0]];
      if (!(a >= 0) || !(e >= 0) || a + e === 0) return;
      const share = (a * a) / (a * a + e * e);
      const row = document.createElement("div");
      row.className = "split-row";
      row.innerHTML = '<span class="q">' + q[1] + (q[2] ? "<sub>" + q[2] + "</sub>" : "") + "</span>" +
        '<div class="split-bar" role="img" aria-label="' + Math.round(100 * share) + ' percent from noise in the data, ' +
        Math.round(100 * (1 - share)) + ' percent from disagreement between networks">' +
        '<span style="width:' + (100 * share).toFixed(1) + '%"></span><span style="width:' + (100 * (1 - share)).toFixed(1) + '%"></span></div>' +
        "<span><b>" + Math.round(100 * share) + "%</b> / " + Math.round(100 * (1 - share)) + "%</span>";
      host.appendChild(row);
    });
    $("split-text").innerHTML = n === 1
      ? "Solid: noise in the data, which only a longer look can reduce. Only one network is trained so far, so there is no disagreement between networks to measure yet."
      : "Solid: noise in the data, which only a longer look can reduce. Striped: the " +
        (n || "ensemble") + " networks disagreeing with each other, which more training could reduce.";
  }

  function renderBound(data) {
    const out = $("bound-text"), p = data.prediction, c = data.crb;
    const days = Math.round(data.obs_days);
    if (!c) {
      out.textContent = "The Cramér–Rao limit is not available for this star" +
        (data.crb_note ? " (" + data.crb_note + ")." : ".");
      return;
    }
    let html = "No unbiased method can do better than <b>±" + SP.pct(c.dnu) + "</b> on the spacing and <b>±" +
      SP.pct(c.numax) + "</b> on the hump with " + days + " days of this star.";
    if (p && p.dnu_rel_sigma > 0 && p.numax_rel_sigma > 0) {
      const rd = p.dnu_rel_sigma / c.dnu, rn = p.numax_rel_sigma / c.numax;
      const times = (r) => (r >= 10 ? Math.round(r) : SP.fmt(r, 2)) + "×";
      html += " The " + (data.prediction_source === "model" ? "network" : "placeholder") + " claims <b>" + times(rd) +
        "</b> and <b>" + times(rn) + "</b> that limit.";
      if (rd < 1 || rn < 1) {
        html += " A claim tighter than the limit is a warning sign: it means the answer leans on what stars usually look like, not only on this spectrum.";
      }
    }
    out.innerHTML = html;
  }

  function plusMinus(s, unit) {
    return SP.fmt(s.median, 3) + "<small> +" + SP.fmt(s.p84 - s.median, 2) + " −" + SP.fmt(s.median - s.p16, 2) + " " + unit + "</small>";
  }

  function renderWeigh(data) {
    const t = data.truth, p = data.prediction, d = data.derived;
    const withheld = !p || p.abstain || !d;
    $("weigh").classList.toggle("withheld", withheld);
    $("t-mass").textContent = "truth " + SP.fmt(t.mass, 3) + " M☉";
    $("t-radius").textContent = "truth " + SP.fmt(t.radius, 3) + " R☉";
    if (withheld) {
      const why = !p ? "no estimate" : p.abstain ? "withheld" : "not available";
      $("v-mass").textContent = why;
      $("v-radius").textContent = why;
      $("weigh-note").textContent = p && p.abstain
        ? "Without a trusted spacing there is no mass or radius to report."
        : "";
    } else {
      $("v-mass").innerHTML = plusMinus(d.mass, "M☉");
      $("v-radius").innerHTML = plusMinus(d.radius, "R☉");
      const massRel = (d.mass.p84 - d.mass.p16) / (2 * d.mass.median);
      $("weigh-note").textContent = "Mass goes as the spacing to the power −4, so ±" + SP.pct(p.dnu_rel_sigma) +
        " on the spacing has become ±" + SP.pct(massRel) + " on the mass. Temperature is taken as exact.";
    }
    SP.renderDisc($("disc"), { trueRadius: t.radius, teff: t.teff, est: withheld ? null : d.radius });
  }

  function renderPlaceholderNotice(data) {
    const notice = $("placeholder-notice");
    const isPlaceholder = data.prediction_source === "placeholder";
    document.body.classList.toggle("is-placeholder", isPlaceholder);
    notice.hidden = !isPlaceholder;
    if (isPlaceholder) {
      const cmd = (state.meta && state.meta.train_command) || "python scripts/train_synthetic.py";
      $("placeholder-text").innerHTML =
        "<strong>The estimates on this page are a placeholder, not the trained network.</strong> " +
        "No trained model was found (" + escapeHtml(data.prediction_note || "checkpoints missing") +
        "), so the blue numbers come from a stand-in formula that never looks at the spectrum. " +
        "Train the network with <code>" + escapeHtml(cmd) + "</code> and reload. The spectrum, the truth and the Cramér–Rao limit are real.";
    }
    $("reading-title").textContent = isPlaceholder ? "What the placeholder reads" : "What the network reads";
    $("fold-who").textContent = isPlaceholder ? "placeholder" : "network";
    $("sweep-who").textContent = isPlaceholder ? "placeholder" : "network";
  }

  function foldValue(data) {
    const p = data.prediction;
    const canUseEstimate = !!(p && p.dnu != null && !p.abstain);
    $("fold-est").disabled = !canUseEstimate;
    const useEst = state.fold === "est" && canUseEstimate;
    $("fold-est").setAttribute("aria-pressed", String(useEst));
    $("fold-true").setAttribute("aria-pressed", String(!useEst));
    return useEst ? p.dnu : data.truth.dnu;
  }

  function show(data) {
    state.data = data;
    spectrum.set(data);
    echelle.set(data, foldValue(data));
    renderPlaceholderNotice(data);
    renderVerdict(data);
    renderQuantity("nu max", "numax", data);
    renderQuantity("spacing", "dnu", data);
    renderSplit(data);
    renderBound(data);
    renderWeigh(data);
    $("fact-bin").textContent = SP.fmt(data.bin_width, 2);
    $("fact-bpd").textContent = SP.fmt(data.bins_per_dnu, data.bins_per_dnu >= 100 ? 3 : 2);
    const p = data.prediction;
    $("legend-estimate").hidden = !p;
    $("legend-estimate-text").innerHTML = (data.prediction_source === "model" ? "network" : "placeholder") +
      ': <span class="q">ν<sub>max</sub></span> with 68% and 95% bands' +
      (p && p.abstain ? " (hatched: withheld)" : ', <span class="q">Δν</span> ruler pinned to the central peak');
  }

  // ---------- controls ----------

  function syncOutputs() {
    $("o-numax").textContent = SP.fmt(state.numax, 3) + MU;
    const off = state.dnuOffset;
    $("o-dnu").textContent = SP.fmt(currentDnu(), 3) + MU + (off === 0 ? "" : " (" + (off > 0 ? "+" : "−") + Math.abs(off) + "%)");
    $("o-snr").textContent = SP.fmt(state.snr, 2) + "×";
    $("o-white").textContent = SP.fmt(state.white, 2) + " ppm²/μHz";
    $("o-linewidth").textContent = state.linewidth.toFixed(2) + MU;
    $("o-teff").textContent = state.teff + " K";
    $("noise-hint").textContent = "Same star, noise realisation " + (state.seed + 1);
  }
  function syncInputs() {
    $("c-numax").value = maps.numax.toPos(state.numax);
    $("c-dnu").value = state.dnuOffset;
    $("c-snr").value = maps.snr.toPos(state.snr);
    $("c-white").value = maps.white.toPos(state.white);
    $("c-linewidth").value = state.linewidth;
    $("c-teff").value = state.teff;
    syncOutputs();
  }
  function starChanged() {
    syncOutputs();
    schedule();
    scheduleSweep();
  }

  $("c-numax").addEventListener("input", (e) => { state.numax = maps.numax.toValue(+e.target.value); starChanged(); });
  $("c-dnu").addEventListener("input", (e) => { state.dnuOffset = +e.target.value; starChanged(); });
  $("c-snr").addEventListener("input", (e) => { state.snr = maps.snr.toValue(+e.target.value); starChanged(); });
  $("c-white").addEventListener("input", (e) => { state.white = maps.white.toValue(+e.target.value); starChanged(); });
  $("c-linewidth").addEventListener("input", (e) => { state.linewidth = +e.target.value; starChanged(); });
  $("c-teff").addEventListener("input", (e) => { state.teff = +e.target.value; starChanged(); });
  $("new-noise").addEventListener("click", function () { state.seed += 1; starChanged(); });
  document.querySelectorAll("[data-preset]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      Object.assign(state, PRESETS[btn.dataset.preset]);
      syncInputs();
      starChanged();
    });
  });

  // observation length
  const stopsHost = $("obs-stops");
  STOPS.forEach(function (days) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = days + " d";
    b.dataset.days = days;
    b.style.left = maps.obs.toPos(days) / 10 + "%";
    b.setAttribute("aria-label", days + " days, " + MISSION[days]);
    b.addEventListener("click", function () { stopPlay(); setObsDays(days); });
    stopsHost.appendChild(b);
  });

  function setObsDays(days, fromSlider) {
    days = Math.round(Math.min(365, Math.max(27, days)));
    for (const s of STOPS) if (Math.abs(days / s - 1) < 0.02) days = s; // snap to the mission lengths
    state.obsDays = days;
    if (!fromSlider) $("obs-range").value = maps.obs.toPos(days);
    $("obs-out").textContent = days + " days";
    $("obs-range").setAttribute("aria-valuetext", days + " days");
    stopsHost.querySelectorAll("button").forEach(function (b) {
      b.setAttribute("aria-pressed", String(+b.dataset.days === days));
    });
    let mission = MISSION[days];
    if (!mission) mission = days < 54 ? "between one and two TESS sectors" : days < 180 ? "a few months" : "most of a year";
    $("fact-mission").textContent = mission;
    schedule(fromSlider ? 30 : 0);
    if (state.sweep) drawSweep();
  }
  $("obs-range").addEventListener("input", function (e) { stopPlay(); setObsDays(maps.obs.toValue(+e.target.value), true); });

  // "Keep watching": run the observation forward to a year.
  let playing = 0;
  function stopPlay() {
    if (!playing) return;
    cancelAnimationFrame(playing); clearInterval(playing);
    playing = 0;
    $("play").textContent = "Keep watching for a year";
  }
  $("play").addEventListener("click", function () {
    if (playing) { stopPlay(); return; }
    $("play").textContent = "Stop";
    const from = state.obsDays >= 360 ? 27 : state.obsDays;
    if (reduceMotion.matches) {
      // No continuous motion: step through the mission lengths instead.
      const steps = STOPS.filter((d) => d > from || from === 27);
      let i = 0;
      setObsDays(from);
      playing = setInterval(function () {
        if (i >= steps.length) { stopPlay(); return; }
        setObsDays(steps[i++]);
      }, 900);
      return;
    }
    const t0 = performance.now(), duration = 7000 * (Math.log(365 / from) / Math.log(365 / 27));
    (function frame(now) {
      const u = Math.min(1, (now - t0) / duration);
      setObsDays(Math.exp(Math.log(from) + u * Math.log(365 / from)));
      if (u < 1) playing = requestAnimationFrame(frame); else stopPlay();
    })(t0);
  });

  // views
  function setView(view) {
    state.view = view;
    $("view-whole").setAttribute("aria-pressed", String(view === "whole"));
    $("view-zoom").setAttribute("aria-pressed", String(view === "zoom"));
    spectrum.setView(view);
  }
  $("view-whole").addEventListener("click", () => setView("whole"));
  $("view-zoom").addEventListener("click", () => setView("zoom"));
  $("spectrum").addEventListener("dblclick", () => setView(state.view === "whole" ? "zoom" : "whole"));
  $("fold-est").addEventListener("click", function () { state.fold = "est"; if (state.data) echelle.set(state.data, foldValue(state.data)); });
  $("fold-true").addEventListener("click", function () { state.fold = "true"; if (state.data) echelle.set(state.data, foldValue(state.data)); });

  // theme
  function currentTheme() {
    return document.documentElement.dataset.theme ||
      (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  function syncThemeButton() {
    const dark = currentTheme() === "dark";
    $("theme-toggle").textContent = dark ? "Light plate" : "Dark plate";
    $("theme-toggle").setAttribute("aria-pressed", String(dark));
    $("theme-toggle").setAttribute("aria-label", "Switch to the " + (dark ? "light" : "dark") + " theme");
  }
  function redrawAll() {
    spectrum.draw(); echelle.draw();
    if (state.data) show(state.data);
    if (state.sweep) drawSweep();
  }
  $("theme-toggle").addEventListener("click", function () {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("starpulse-theme", next); } catch (e) {}
    syncThemeButton();
    redrawAll();
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () { syncThemeButton(); redrawAll(); });

  let resizeTimer = 0;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () { spectrum.draw(); echelle.draw(); drawSweep(); }, 60);
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { spectrum.draw(); echelle.draw(); });

  $("retry").addEventListener("click", function () { start(); });

  // ---------- start ----------

  async function start() {
    try {
      const res = await fetch("/api/meta");
      if (!res.ok) throw new Error("server answered " + res.status);
      state.meta = await res.json();
      $("nyquist-out").textContent = Math.round(state.meta.nyquist);
      $("server-notice").hidden = true;
    } catch (err) {
      $("server-notice").hidden = false;
      $("verdict").className = "verdict none";
      $("verdict").textContent = "Nothing to read yet: the server is not answering.";
      return;
    }
    load();
    loadSweep();
  }

  syncInputs();
  syncThemeButton();
  setObsDays(27);
  clearTimeout(debounceTimer);
  drawSweep();
  start();
})();
