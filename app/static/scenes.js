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

  /* "6.27 ± 0.28": the spread to two significant figures, the value rounded
     to the same decimal place (more digits would claim precision we lack). */
  function plusMinus(value, spread) {
    if (!(spread > 0)) return SP.fmt(value, 3);
    const decimals = Math.max(0, 1 - Math.floor(Math.log10(spread)));
    return value.toFixed(decimals) + " ± " + spread.toFixed(decimals);
  }

  /* One simulation response -> the strip's cells.
     kind: "fact" (about the observation), "net" (the network's claim),
     "withheld" (the network declined: no number is shown as a claim). */
  SP.stripCells = function (data) {
    const p = data.prediction, d = data.derived;
    const placeholder = data.prediction_source === "placeholder";
    const declined = !p || p.abstain;
    const claim = function (key, labelHtml, value, spread, unit) {
      if (declined || value == null) {
        return { key, labelHtml, value: p ? "declines" : "no estimate", unit: "", kind: "withheld" };
      }
      return {
        key, labelHtml, kind: "net",
        value: plusMinus(value, spread),
        unit: unit + (placeholder ? " (placeholder)" : ""),
      };
    };
    const dnuCell = claim("dnu", DNU, p && p.dnu, p && p.dnu * p.dnu_rel_sigma, "μHz");
    dnuCell.phone = true;
    return [
      { key: "days", labelHtml: "Watched for", value: Math.round(data.obs_days) + " d", unit: SP.missionName(data.obs_days), kind: "fact", phone: true },
      { key: "bins", labelHtml: "Frequency bins", value: SP.fmt(data.bin_width, 2), unit: "μHz wide", kind: "fact" },
      claim("numax", NU_MAX, p && p.numax, p && p.numax * p.numax_rel_sigma, "μHz"),
      dnuCell,
      claim("mass", "Mass", d && d.mass.median, d && (d.mass.p84 - d.mass.p16) / 2, "M☉"),
      // Shown on phones only, where the strip has room for three cells.
      { key: "verdict", labelHtml: "Verdict", kind: declined ? "withheld" : "net", verdict: true, phone: true,
        value: declined ? "declines" : "answers", unit: "" },
    ];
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
        cell.className = "readout-cell " + c.kind + " key-" + c.key +
          (c.verdict ? " verdict-cell" : "") + (c.phone ? " on-phone" : "");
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

  // ---------- scroll progress ----------

  /* How far a tall section has scrolled past its sticky panel: 0 when its top
     reaches the top of the screen, 1 when its bottom reaches the bottom. */
  function sceneProgress(section) {
    const r = section.getBoundingClientRect();
    const span = r.height - window.innerHeight;
    if (span <= 0) return 0;
    return Math.min(1, Math.max(0, -r.top / span));
  }

  const scrollHandlers = [];
  let scrollQueued = false;
  function runScrollHandlers() {
    scrollQueued = false;
    for (const fn of scrollHandlers) fn();
  }
  function onScroll() {
    if (scrollQueued) return;
    scrollQueued = true;
    requestAnimationFrame(runScrollHandlers);
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);

  function claimText(data) {
    const p = data.prediction, t = data.truth;
    const truth = "true " + DNU + " " + SP.fmt(t.dnu, 3) + " μHz";
    if (!p || p.dnu == null) return "No estimate. " + truth + ".";
    const sigma = SP.pct(p.dnu_rel_sigma);
    if (p.abstain) return "Network declines (its " + DNU + " uncertainty is " + sigma + "). " + truth + ".";
    return "Network: <b>" + DNU + " = " + SP.fmt(p.dnu, 3) + " μHz ± " + sigma + "</b>; " + truth + ".";
  }

  // ---------- scene 1: watching longer ----------

  const LONGER_DAYS = [27, 33, 40, 47, 54, 66, 80, 104, 135, 180, 256, 365];
  const MISSION_STEPS = [27, 54, 80, 180, 365];

  function milestone(days) {
    if (days < 80) return "A TESS sector or two. The teeth of the comb blur together.";
    if (days < 180) return "A Kepler quarter. The spacing starts to show.";
    return "Half a year and more. Every tooth stands apart.";
  }

  function setupLonger(first) {
    const section = $("scene-longer"), canvas = $("longer-canvas");
    const chart = SP.Spectrum(canvas);
    chart.setView("zoom");
    const loaded = new Map();
    if (first) loaded.set(27, first);
    let shown = null;

    function targetDays(p) {
      if (reduceMotion.matches) return MISSION_STEPS[Math.min(4, Math.floor(p * 5))];
      return 27 * Math.pow(365 / 27, p); // log scale, like the tool's slider
    }
    // The longest length already loaded that is not longer than the target,
    // so fast scrolling never waits for the server.
    function pick(target) {
      let best = null;
      for (const d of LONGER_DAYS) if (loaded.has(d) && d <= target + 1e-6) best = d;
      if (best == null) for (const d of LONGER_DAYS) if (loaded.has(d)) return d;
      return best;
    }
    function render(days) {
      const data = loaded.get(days);
      chart.set(data);
      $("longer-days").textContent = days;
      $("longer-milestone").textContent = milestone(days);
      $("longer-claim").innerHTML = claimText(data);
      const p = data.prediction;
      canvas.setAttribute("aria-label", "Spectrum around the oscillations after " + days + " days" +
        (p && p.dnu != null && !p.abstain ? "; network Δν " + SP.fmt(p.dnu, 3) + " μHz ± " + SP.pct(p.dnu_rel_sigma) : "; no network answer") + ".");
      SP.strip.set("longer", SP.stripCells(data));
    }
    function update() {
      const days = pick(targetDays(sceneProgress(section)));
      if (days == null || days === shown) return;
      shown = days;
      render(days);
    }
    async function prefetch() {
      for (const d of LONGER_DAYS) {
        if (loaded.has(d)) continue;
        try {
          loaded.set(d, await SP.api(DEFAULT_STAR, d, true));
        } catch (err) {
          console.warn("StarPulse scene 1:", err.message);
          return;
        }
        update();
      }
    }
    scrollHandlers.push(update);
    window.addEventListener("resize", function () { chart.draw(); });
    update();
    prefetch();
  }

  // ---------- scene 2: knowing when to stop ----------

  // The tool's "Faint and noisy" preset.
  const FAINT_STAR = { numax: 60, snr: 2.5, white: 120, linewidth: 0.2, teff: 4800, seed: 0 };
  const LATER_DAYS = [40, 54, 80, 180, 365];

  /* The threshold the network compared against, read from its own reason
     text ("dnu uncertainty 8.7% exceeds 5% threshold"). */
  function thresholdPct(prediction) {
    for (const reason of (prediction && prediction.abstain_reasons) || []) {
      const m = /([\d.]+)%\s*threshold/.exec(String(reason));
      if (m) return m[1];
    }
    return "5";
  }

  async function setupStop() {
    const section = $("scene-stop"), canvas = $("stop-canvas");
    const chart = SP.Spectrum(canvas);
    chart.setView("zoom");
    let first, later = null;
    try {
      first = await SP.api(FAINT_STAR, 27, true);
      if (first.prediction && first.prediction.abstain) {
        // Keep watching until the network is willing to answer.
        for (const d of LATER_DAYS) {
          const data = await SP.api(FAINT_STAR, d, true);
          if (data.prediction && !data.prediction.abstain) { later = data; break; }
          later = data; // still declining; shown as such if nothing answers
        }
      }
    } catch (err) {
      console.warn("StarPulse scene 2:", err.message);
      return;
    }
    const thr = thresholdPct(first.prediction);
    $("stop-footnote").textContent = first.prediction && first.prediction.calibrated
      ? "The " + thr + "% line was chosen on validation stars: the largest at which at most 5% of answers are more than 10% off. Error bars are conformally calibrated on the same stars."
      : "The " + thr + "% line is provisional: it will be chosen on validation stars before the final test.";

    function describe(data, isFirst) {
      const p = data.prediction, days = Math.round(data.obs_days);
      const truth = "True " + DNU + " is " + SP.fmt(data.truth.dnu, 3) + " μHz.";
      if (!p) return { text: "No estimate for this star.", claim: truth };
      if (p.abstain) {
        return {
          text: isFirst
            ? "Here the network declines. Saying “can’t tell” is the right answer."
            : "Even after " + days + " days the network still declines.",
          claim: "Its " + DNU + " uncertainty is " + SP.pct(p.dnu_rel_sigma) + ", above the " + thr + "% it may answer with. " + truth,
        };
      }
      return {
        text: isFirst
          ? "This star is answered even at " + days + " days."
          : days + " days in, it commits.",
        claim: "<b>" + DNU + " = " + SP.fmt(p.dnu, 3) + " μHz ± " + SP.pct(p.dnu_rel_sigma) + "</b>. " + truth,
      };
    }

    let shown = null;
    function update() {
      const data = sceneProgress(section) < 0.5 || !later ? first : later;
      if (data === shown) return;
      shown = data;
      const words = describe(data, data === first);
      chart.set(data);
      $("stop-days").textContent = Math.round(data.obs_days);
      $("stop-text").textContent = words.text;
      $("stop-claim").innerHTML = words.claim;
      canvas.setAttribute("aria-label", "Spectrum of a faint star after " + Math.round(data.obs_days) + " days. " +
        $("stop-text").textContent + " " + $("stop-claim").textContent);
      SP.strip.set("stop", SP.stripCells(data));
    }
    scrollHandlers.push(update);
    window.addEventListener("resize", function () { chart.draw(); });
    update();
  }

  // ---------- scene 3: against real stars ----------

  // Colours checked with the dataviz validator against the navy surface:
  // every pair is >= 15 apart for normal and colour-blind vision.
  const SERIES = [
    { key: "baseline", label: "classical method (lightkurve)", color: "#5d6f82", dash: "" },
    { key: "synthetic_only", label: "network, trained on simulations only", color: "#5679e8", dash: "6 4" },
    { key: "finetuned", label: "network, fine-tuned on real stars", color: "#a9c0ff", dash: "" },
  ];
  const el = SP.svgEl;

  function swatch(s) {
    return '<span class="swatch' + (s.dash ? " dashed" : "") + '" style="border-top-color:' + s.color + '"></span>';
  }

  function renderRealChart(host, rows, tooltip, animate) {
    host.textContent = "";
    const W = Math.max(300, Math.round(host.clientWidth || 600));
    const wide = W >= 560;
    const H = Math.round(Math.min(440, Math.max(260, W * 0.56)));
    const L = 50, R = wide ? 180 : 14, T = 14, B = 42;
    const svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": "Median error in Δν by observation length for the classical method and the two networks. The table below has the numbers." });

    const values = [];
    for (const r of rows) for (const s of SERIES) if (r[s.key] && r[s.key].dnu_median_err > 0) values.push(r[s.key].dnu_median_err);
    // Snap the axis to the 1-3-10 gridlines just outside the data.
    const steps = [];
    for (let e = -4; e <= 1; e++) steps.push(Math.pow(10, e), 3 * Math.pow(10, e));
    const vmin = Math.min.apply(null, values), vmax = Math.max.apply(null, values);
    const lo = Math.max.apply(null, steps.filter((v) => v <= vmin * 0.9));
    const hi = Math.min.apply(null, steps.filter((v) => v >= vmax * 1.1));
    const d0 = Math.log(rows[0].obs_days), d1 = Math.log(rows[rows.length - 1].obs_days);
    const X = (days) => L + 12 + ((Math.log(days) - d0) / (d1 - d0)) * (W - L - R - 24);
    const Y = (v) => T + (1 - (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * (H - T - B);

    // recessive grid: 1-3-10 steps
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      for (const m of [1, 3]) {
        const v = m * Math.pow(10, e);
        if (v < lo || v > hi) continue;
        const y = Y(v);
        svg.appendChild(el("line", { x1: L, x2: W - R, y1: y, y2: y, stroke: "var(--rule-soft)", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: L - 8, y: y + 4, "text-anchor": "end" }, +(100 * v).toPrecision(1) + "%"));
      }
    }
    for (const r of rows) {
      svg.appendChild(el("text", { x: X(r.obs_days), y: H - B + 18, "text-anchor": "middle" }, r.obs_days + " d"));
    }
    svg.appendChild(el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, "days watched (log scale)"));

    // the lines, revealed left to right through a clip
    const clipId = "real-clip";
    const defs = el("defs", {});
    const clip = el("clipPath", { id: clipId });
    const clipRect = el("rect", { x: 0, y: 0, width: animate ? 0 : W, height: H });
    clip.appendChild(clipRect);
    defs.appendChild(clip);
    svg.appendChild(defs);
    const lines = el("g", { "clip-path": "url(#" + clipId + ")" });
    const ends = [];
    for (const s of SERIES) {
      let d = "";
      for (const r of rows) {
        const v = r[s.key] && r[s.key].dnu_median_err;
        if (v > 0) d += (d ? " L" : "M") + X(r.obs_days).toFixed(1) + " " + Y(v).toFixed(1);
      }
      lines.appendChild(el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash || "none", "stroke-linejoin": "round" }));
      for (const r of rows) {
        const v = r[s.key] && r[s.key].dnu_median_err;
        if (v > 0) lines.appendChild(el("circle", { cx: X(r.obs_days), cy: Y(v), r: 4, fill: s.color, stroke: "var(--glass)", "stroke-width": 2 }));
      }
      const last = rows[rows.length - 1][s.key];
      if (last) ends.push({ s, y: Y(last.dnu_median_err) });
    }
    svg.appendChild(lines);

    // direct labels at the right end, nudged apart so they never overlap
    if (wide) {
      ends.sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
      for (const e of ends) {
        svg.appendChild(el("text", { x: W - R + 10, y: e.y + 4, style: "fill: var(--ink-2)" }, e.s.label.replace(" (lightkurve)", "")));
      }
    }

    // hover / focus columns with a tooltip
    const cross = el("line", { x1: 0, x2: 0, y1: T, y2: H - B, stroke: "var(--ink-2)", "stroke-width": 1, opacity: 0 });
    svg.appendChild(cross);
    const colW = (W - L - R) / rows.length;
    rows.forEach(function (r) {
      const x = X(r.obs_days);
      const g = el("g", { class: "col", tabindex: 0 });
      g.setAttribute("aria-label", r.obs_days + " days, " + r.chunks + " chunks: " +
        SERIES.map((s) => s.label + " " + SP.pct(r[s.key].dnu_median_err)).join(", "));
      g.appendChild(el("rect", { class: "hit", x: x - colW / 2, y: T, width: colW, height: H - T - B, fill: "transparent" }));
      function show() {
        cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("opacity", 0.5);
        tooltip.innerHTML = '<div class="head">' + r.obs_days + " days, " + r.chunks + " chunks</div>" +
          SERIES.map((s) => '<div class="row">' + swatch(s) + "<span>" + s.label + "</span><b>" + SP.pct(r[s.key].dnu_median_err) + "</b></div>").join("");
        tooltip.hidden = false;
        const box = host.getBoundingClientRect(), tip = tooltip.getBoundingClientRect();
        const px = (x / W) * box.width;
        let left = px + 14;
        if (left + tip.width > box.width) left = px - tip.width - 14;
        tooltip.style.left = Math.max(0, left) + "px";
        tooltip.style.top = host.offsetTop + 10 + "px";
      }
      function hide() { cross.setAttribute("opacity", 0); tooltip.hidden = true; }
      g.addEventListener("pointerenter", show);
      g.addEventListener("pointerleave", hide);
      g.addEventListener("focus", show);
      g.addEventListener("blur", hide);
      svg.appendChild(g);
    });

    host.appendChild(svg);
    return clipRect;
  }

  function revealLines(clipRect, width) {
    if (reduceMotion.matches) { clipRect.setAttribute("width", width); return; }
    const t0 = performance.now(), ms = 1400;
    (function frame() {
      // One clock (performance.now) for start and progress; ease out.
      const u = Math.min(1, Math.max(0, (performance.now() - t0) / ms));
      clipRect.setAttribute("width", width * (1 - Math.pow(1 - u, 3)));
      if (u < 1) requestAnimationFrame(frame);
    })();
  }

  function realTable(rows) {
    const head = "<tr><th>Days</th><th>Chunks</th>" + SERIES.map((s) => "<th>" + s.label + "</th>").join("") +
      "<th>fine-tuned declines</th></tr>";
    const body = rows.map((r) => "<tr><td>" + r.obs_days + "</td><td>" + r.chunks + "</td>" +
      SERIES.map((s) => "<td>" + SP.pct(r[s.key].dnu_median_err) + "</td>").join("") +
      "<td>" + SP.pct(r.finetuned.abstain_rate) + "</td></tr>").join("");
    return "<table><thead>" + head + "</thead><tbody>" + body + "</tbody></table>";
  }

  async function setupReal() {
    const figures = $("real-figures");
    let res;
    try {
      res = await fetch("/api/results");
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        figures.innerHTML = '<p class="error"></p>';
        figures.firstChild.textContent = body.detail || "No validation results (server answered " + res.status + ").";
        $("real-chart").hidden = true;
        return;
      }
    } catch (err) {
      console.warn("StarPulse scene 3:", err.message);
      return;
    }
    const results = await res.json();
    const rows = results.by_obs_length;
    const first = rows[0];

    figures.innerHTML =
      '<div class="figure base"><strong>' + SP.pct(first.baseline.dnu_median_err) + "</strong><span>classical method</span></div>" +
      '<div class="figure net"><strong>' + SP.pct(first.finetuned.dnu_median_err) + "</strong><span>network, fine-tuned on real stars</span></div>" +
      '<p class="context">Median error in ' + DNU + " after " + first.obs_days + " days, on " + results.n_stars +
      " real stars the networks were not trained on.</p>";

    const caveats = [
      results.n_stars + " validation stars, " + results.n_chunks.toLocaleString("en") + " chunks. Chunks of one star are not independent.",
      "The test stars have not been evaluated yet. That happens once, at the end.",
      "The fine-tuned numbers are slightly optimistic: training stopped at the step that did best on these same stars.",
      "The classical method runs with lightkurve's default settings, so the gap is not yet a fair measure.",
      "The interactive tool below runs the network trained on simulations only.",
    ];
    const list = $("real-caveats");
    for (const text of caveats) {
      const li = document.createElement("li");
      li.textContent = text;
      list.appendChild(li);
    }
    $("real-legend").innerHTML = SERIES.map((s) => "<li>" + swatch(s) + s.label + "</li>").join("");
    $("real-table").innerHTML = realTable(rows);

    SP.strip.set("real", [
      { key: "stars", labelHtml: "Validation stars", value: String(results.n_stars), unit: "real Kepler red giants", kind: "fact", phone: true },
      { key: "chunks", labelHtml: "Light-curve chunks", value: results.n_chunks.toLocaleString("en"), unit: "27 to 365 days", kind: "fact", phone: true },
      { key: "test", labelHtml: "Test stars", value: "not run yet", unit: "evaluated once, at the end", kind: "fact", phone: true },
    ]);

    const host = $("real-chart"), tooltip = $("real-tooltip");
    let revealed = false;
    let clipRect = renderRealChart(host, rows, tooltip, true);
    // Draw the lines in once, the first time the chart is well on screen.
    function maybeReveal() {
      if (revealed) return;
      const r = host.getBoundingClientRect();
      if (r.top > window.innerHeight * 0.75 || r.bottom < 0) return;
      revealed = true;
      revealLines(clipRect, host.querySelector("svg").viewBox.baseVal.width);
    }
    scrollHandlers.push(maybeReveal);
    maybeReveal();
    let resizeTimer = 0;
    window.addEventListener("resize", function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () { clipRect = renderRealChart(host, rows, tooltip, !revealed); }, 80);
    });
  }

  const ready = startHero();
  ready.then(function (first) {
    setupLonger(first);
    setupStop();
  });
  setupReal();

  SP.scenes = { DEFAULT_STAR, reduceMotion, ready };
})();
