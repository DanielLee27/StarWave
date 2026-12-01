/* StarPulse charts: hand-drawn on canvas (spectrum, echelle) and SVG (the rest).
   No dependencies. Everything hangs off window.SP. */
(function () {
  "use strict";
  const SP = (window.SP = window.SP || {});

  // ---------- small helpers ----------

  SP.cssVar = function (name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  };

  function hexToRgb(hex) {
    const h = hex.replace("#", "");
    const n = parseInt(h.length === 3 ? h.replace(/(.)/g, "$1$1") : h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function rgba(hex, a) {
    const [r, g, b] = hexToRgb(hex);
    return "rgba(" + r + "," + g + "," + b + "," + a + ")";
  }
  function palette() {
    return {
      sheet: SP.cssVar("--sheet"),
      ink: SP.cssVar("--ink"),
      ink2: SP.cssVar("--ink-2"),
      slate: SP.cssVar("--slate"),
      rule: SP.cssVar("--rule"),
      ruleSoft: SP.cssVar("--rule-soft"),
      cobalt: SP.cssVar("--cobalt"),
      amber: SP.cssVar("--amber"),
    };
  }
  const FONT = '500 11px Archivo, "Segoe UI", Arial, sans-serif';
  const SERIF_I = 'italic 13px "STIX Two Text", Cambria, "Times New Roman", serif';

  function fitCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  SP.fmt = function (x, sig) {
    if (x == null || !isFinite(x)) return "–";
    sig = sig || 3;
    const a = Math.abs(x);
    if (a === 0) return "0";
    const digits = Math.max(0, sig - 1 - Math.floor(Math.log10(a)));
    return x.toFixed(Math.min(digits, 6));
  };
  SP.pct = function (rel, sig) {
    if (rel == null || !isFinite(rel)) return "–";
    return SP.fmt(100 * rel, sig || 2) + "%";
  };

  function niceStep(span, target) {
    const raw = span / target;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / mag;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag;
  }

  function hatch(ctx, x, y, w, h, color, gap) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let d = -h; d < w + h; d += gap || 6) {
      ctx.moveTo(x + d, y + h);
      ctx.lineTo(x + d + h, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawPow10(ctx, exp, x, y) {
    // "10" with a raised exponent, right-aligned at x.
    const e = String(exp).replace("-", "−");
    ctx.save();
    ctx.font = '500 9px Archivo, "Segoe UI", Arial, sans-serif';
    const ew = ctx.measureText(e).width;
    ctx.textAlign = "right";
    ctx.fillText(e, x, y - 4);
    ctx.font = FONT;
    ctx.fillText("10", x - ew - 1, y);
    ctx.restore();
  }

  // The true radial mode closest to the true nu_max: where the ruler is pinned.
  SP.anchorMode = function (data) {
    let best = null;
    for (const m of data.modes) {
      if (m.l !== 0) continue;
      if (!best || Math.abs(m.nu - data.truth.numax) < Math.abs(best.nu - data.truth.numax)) best = m;
    }
    return best;
  };

  // ---------- power spectrum ----------

  SP.Spectrum = function (canvas, onRead) {
    const state = { data: null, view: "whole", cursor: null };

    function layout() {
      const { ctx, w, h } = fitCanvas(canvas);
      const narrow = w < 520;
      return { ctx, w, h, L: narrow ? 46 : 58, R: 12, T: 10, B: 38 };
    }

    function scales(g) {
      const d = state.data, t = d.truth;
      const bg = t.env_height / t.snr;
      let x0, x1, y0, y1, logx;
      if (state.view === "zoom") {
        x0 = Math.max(t.numax - 5 * t.dnu, 0.2);
        x1 = Math.min(t.numax + 5 * t.dnu, d.nyquist);
        logx = false;
        y0 = bg / 15;
        y1 = bg * (1 + 1.5 * t.snr) * 14;
      } else {
        x0 = 0.4; x1 = d.nyquist; logx = true;
        y0 = t.white / 40;
        y1 = Math.max(t.a1 + t.a2 + t.white, bg * (1 + 1.5 * t.snr)) * 14;
      }
      const pw = g.w - g.L - g.R, ph = g.h - g.T - g.B;
      const lx0 = Math.log(x0), lx1 = Math.log(x1), ly0 = Math.log(y0), ly1 = Math.log(y1);
      return {
        x0, x1, y0, y1, logx, pw, ph,
        x: logx ? (f) => g.L + ((Math.log(f) - lx0) / (lx1 - lx0)) * pw
                : (f) => g.L + ((f - x0) / (x1 - x0)) * pw,
        xinv: logx ? (px) => Math.exp(lx0 + ((px - g.L) / pw) * (lx1 - lx0))
                   : (px) => x0 + ((px - g.L) / pw) * (x1 - x0),
        y: (p) => g.T + (1 - (Math.log(Math.max(p, y0 * 1e-3)) - ly0) / (ly1 - ly0)) * ph,
      };
    }

    function drawAxes(g, s, c) {
      const { ctx } = g;
      const left = g.L, right = g.w - g.R, top = g.T, bottom = g.h - g.B;
      ctx.strokeStyle = c.ink; ctx.fillStyle = c.ink2; ctx.lineWidth = 1; ctx.font = FONT;
      ctx.strokeRect(left + 0.5, top + 0.5, right - left - 1, bottom - top - 1);

      function xtick(f, len, label) {
        const px = Math.round(s.x(f)) + 0.5;
        if (px < left || px > right) return;
        ctx.beginPath();
        ctx.moveTo(px, bottom); ctx.lineTo(px, bottom - len);
        ctx.moveTo(px, top); ctx.lineTo(px, top + len);
        ctx.stroke();
        if (label != null) { ctx.textAlign = "center"; ctx.fillText(label, px, bottom + 14); }
      }
      if (s.logx) {
        for (let e = -1; e <= 3; e++) {
          for (let m = 1; m <= 9; m++) {
            const f = m * Math.pow(10, e);
            if (f < s.x0 || f > s.x1) continue;
            const major = m === 1;
            const labelled = major || (m === 3 && g.w > 420);
            xtick(f, major ? 7 : 4, labelled ? String(+f.toPrecision(1)) : null);
          }
        }
      } else {
        const step = niceStep(s.x1 - s.x0, g.w < 520 ? 4 : 8);
        for (let f = Math.ceil(s.x0 / step) * step; f <= s.x1; f += step) {
          xtick(f, 7, String(+f.toPrecision(6)));
        }
        const minor = step / 5;
        for (let f = Math.ceil(s.x0 / minor) * minor; f <= s.x1; f += minor) xtick(f, 3, null);
      }
      // y: decades
      for (let e = Math.ceil(Math.log10(s.y0)); e <= Math.floor(Math.log10(s.y1)); e++) {
        const py = Math.round(s.y(Math.pow(10, e))) + 0.5;
        ctx.beginPath();
        ctx.moveTo(left, py); ctx.lineTo(left + 7, py);
        ctx.moveTo(right, py); ctx.lineTo(right - 7, py);
        ctx.stroke();
        drawPow10(ctx, e, left - 6, py + 4);
        for (let m = 2; m <= 9; m++) {
          const p = m * Math.pow(10, e);
          if (p > s.y1) break;
          const pm = Math.round(s.y(p)) + 0.5;
          ctx.beginPath();
          ctx.moveTo(left, pm); ctx.lineTo(left + 3, pm);
          ctx.moveTo(right, pm); ctx.lineTo(right - 3, pm);
          ctx.stroke();
        }
      }
      ctx.textAlign = "center";
      ctx.fillText("frequency (μHz)", (left + right) / 2, g.h - 6);
      ctx.save();
      ctx.translate(11, (top + bottom) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("power (ppm²/μHz)", 0, 0);
      ctx.restore();
    }

    function drawData(g, s, c) {
      const { ctx } = g, d = state.data;
      ctx.save();
      ctx.beginPath();
      ctx.rect(g.L, g.T, s.pw, s.ph);
      ctx.clip();
      if (state.view === "zoom") {
        const r = d.region, n = r.obs.length;
        ctx.strokeStyle = c.slate; ctx.lineWidth = 1; ctx.lineJoin = "round";
        ctx.beginPath();
        const half = r.df / 2;
        for (let i = 0; i < n; i++) {
          const f = r.df * (r.k0 + i), py = s.y(r.obs[i]);
          const xa = s.x(f - half), xb = s.x(f + half);
          if (i === 0) ctx.moveTo(xa, py); else ctx.lineTo(xa, py);
          ctx.lineTo(xb, py);
        }
        ctx.stroke();
        ctx.strokeStyle = c.ink; ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const px = s.x(r.df * (r.k0 + i)), py = s.y(r.model[i]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      } else {
        const sp = d.spectrum, n = sp.freq.length;
        ctx.fillStyle = rgba(c.slate, 0.5);
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const px = s.x(sp.freq[i]), py = s.y(sp.obs_max[i]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        for (let i = n - 1; i >= 0; i--) ctx.lineTo(s.x(sp.freq[i]), s.y(sp.obs_min[i]));
        ctx.closePath();
        ctx.fill();
        ctx.strokeStyle = c.slate; ctx.lineWidth = 1; ctx.lineJoin = "round";
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const px = s.x(sp.freq[i]), py = s.y(sp.obs_max[i]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.strokeStyle = c.ink; ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const px = s.x(sp.freq[i]), py = s.y(sp.model[i]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    function drawEstimate(g, s, c) {
      const { ctx } = g, d = state.data, p = d.prediction;
      if (!p || p.numax == null) return;
      const top = g.T + 1, bottom = g.h - g.B - 1, left = g.L, right = g.w - g.R;
      const clampX = (f) => Math.min(right, Math.max(left, s.x(Math.max(f, 1e-6))));
      const i95 = p.numax_interval95, i68 = p.numax_interval68;
      ctx.save();
      ctx.beginPath(); ctx.rect(left, g.T, s.pw, s.ph); ctx.clip();
      if (i95) {
        const a = clampX(i95[0]), b = clampX(i95[1]);
        if (p.abstain) hatch(ctx, a, top, b - a, bottom - top, rgba(c.cobalt, 0.35), 8);
        else { ctx.fillStyle = rgba(c.cobalt, 0.11); ctx.fillRect(a, top, b - a, bottom - top); }
      }
      if (i68 && !p.abstain) {
        const a = clampX(i68[0]), b = clampX(i68[1]);
        ctx.fillStyle = rgba(c.cobalt, 0.17);
        ctx.fillRect(a, top, b - a, bottom - top);
      }
      const px = s.x(p.numax);
      ctx.strokeStyle = c.cobalt; ctx.lineWidth = 1.5;
      if (p.abstain || d.prediction_source !== "model") ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, bottom); ctx.stroke();
      ctx.restore();
    }

    function drawComb(g, s, c) {
      const { ctx } = g, d = state.data, p = d.prediction;
      const left = g.L, right = g.w - g.R;
      const rowTruth = g.T + 8, rowRuler = g.T + 26;
      // true peaks: long = radial (l=0), shorter = l=1, shortest = l=2
      ctx.strokeStyle = c.ink; ctx.lineWidth = 1.2;
      for (const m of d.modes) {
        if (m.w < 0.04) continue;
        const px = s.x(m.nu);
        if (px < left + 2 || px > right - 2) continue;
        const len = m.l === 0 ? 11 : m.l === 1 ? 6 : 3;
        ctx.globalAlpha = 0.35 + 0.65 * Math.min(1, m.w);
        ctx.beginPath(); ctx.moveTo(px, rowTruth); ctx.lineTo(px, rowTruth + len); ctx.stroke();
      }
      ctx.globalAlpha = 1;
      // true nu_max: a small ink wedge on the bottom axis
      const tx = s.x(d.truth.numax), by = g.h - g.B;
      ctx.fillStyle = c.ink;
      ctx.beginPath(); ctx.moveTo(tx, by - 9); ctx.lineTo(tx - 5, by); ctx.lineTo(tx + 5, by); ctx.closePath(); ctx.fill();

      if (!p || p.abstain || p.dnu == null) return;
      const anchor = SP.anchorMode(d);
      if (!anchor) return;
      const sigma = (p.dnu_rel_sigma || 0) * p.dnu;
      ctx.strokeStyle = c.cobalt; ctx.fillStyle = rgba(c.cobalt, 0.3);
      for (let k = -6; k <= 6; k++) {
        const f = anchor.nu + k * p.dnu;
        if (f <= s.x0 || f >= s.x1) continue;
        const px = s.x(f);
        if (k !== 0 && sigma > 0) {
          const a = s.x(Math.max(f - Math.abs(k) * sigma, s.x0)), b = s.x(Math.min(f + Math.abs(k) * sigma, s.x1));
          ctx.fillRect(a, rowRuler + 3, b - a, 5);
        }
        ctx.lineWidth = k === 0 ? 2 : 1.4;
        ctx.beginPath(); ctx.moveTo(px, rowRuler); ctx.lineTo(px, rowRuler + 11); ctx.stroke();
      }
    }

    function nearest(freqTarget) {
      const d = state.data;
      if (state.view === "zoom") {
        const r = d.region;
        const i = Math.min(r.obs.length - 1, Math.max(0, Math.round(freqTarget / r.df - r.k0)));
        return { f: r.df * (r.k0 + i), obs: r.obs[i], model: r.model[i] };
      }
      const f = d.spectrum.freq;
      let lo = 0, hi = f.length - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (f[mid] < freqTarget) lo = mid; else hi = mid; }
      const i = Math.abs(f[lo] - freqTarget) < Math.abs(f[hi] - freqTarget) ? lo : hi;
      return { f: f[i], obs: d.spectrum.obs_max[i], model: d.spectrum.model[i] };
    }

    function drawCursor(g, s, c) {
      if (state.cursor == null) { if (onRead) onRead(null); return; }
      const px = g.L + state.cursor * s.pw;
      const pt = nearest(s.xinv(px));
      const { ctx } = g;
      const cx = s.x(pt.f);
      ctx.strokeStyle = rgba(c.ink, 0.55); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(cx) + 0.5, g.T); ctx.lineTo(Math.round(cx) + 0.5, g.h - g.B); ctx.stroke();
      ctx.fillStyle = c.sheet; ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5;
      const cy = Math.min(g.h - g.B, Math.max(g.T, s.y(pt.obs)));
      ctx.beginPath(); ctx.arc(cx, cy, 3.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      if (onRead) onRead(pt);
    }

    function draw() {
      const g = layout(), c = palette();
      g.ctx.clearRect(0, 0, g.w, g.h);
      if (!state.data || !state.data.spectrum) return;
      const s = scales(g);
      drawEstimate(g, s, c);
      drawData(g, s, c);
      drawAxes(g, s, c);
      // redraw the estimate line over the data so it stays visible
      const p = state.data.prediction;
      if (p && p.numax != null) {
        const px = s.x(p.numax);
        if (px > g.L && px < g.w - g.R) {
          g.ctx.save();
          g.ctx.strokeStyle = c.cobalt; g.ctx.lineWidth = 1.5;
          if (p.abstain || state.data.prediction_source !== "model") g.ctx.setLineDash([5, 4]);
          g.ctx.beginPath(); g.ctx.moveTo(px, g.T + 1); g.ctx.lineTo(px, g.h - g.B - 1); g.ctx.stroke();
          g.ctx.restore();
        }
      }
      drawComb(g, s, c);
      drawCursor(g, s, c);
    }

    function pointer(ev) {
      const rect = canvas.getBoundingClientRect();
      const g = layout();
      const frac = (ev.clientX - rect.left - g.L) / (g.w - g.L - g.R);
      state.cursor = frac >= 0 && frac <= 1 ? frac : null;
      draw();
    }
    canvas.addEventListener("pointermove", pointer);
    canvas.addEventListener("pointerdown", pointer);
    canvas.addEventListener("pointerleave", function (ev) {
      if (ev.pointerType === "mouse") { state.cursor = null; draw(); }
    });
    canvas.addEventListener("keydown", function (ev) {
      const step = ev.shiftKey ? 0.05 : 0.01;
      if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
        const cur = state.cursor == null ? 0.5 : state.cursor;
        state.cursor = Math.min(1, Math.max(0, cur + (ev.key === "ArrowRight" ? step : -step)));
        ev.preventDefault(); draw();
      } else if (ev.key === "Escape") { state.cursor = null; draw(); }
    });
    canvas.addEventListener("blur", function () { state.cursor = null; draw(); });

    return {
      set(data) { state.data = data; draw(); },
      setView(v) { state.view = v; state.cursor = null; draw(); },
      draw,
    };
  };

  // ---------- echelle (folded comb) ----------

  SP.Echelle = function (canvas) {
    const state = { data: null, fold: null };
    const ROWS_EACH_SIDE = 4;

    function draw() {
      const { ctx, w, h } = fitCanvas(canvas);
      const c = palette();
      ctx.clearRect(0, 0, w, h);
      const d = state.data;
      if (!d || !d.region || !state.fold) return;
      const L = w < 420 ? 44 : 54, R = 12, T = 22, B = 36;
      const pw = w - L - R, ph = h - T - B;
      const fold = state.fold, r = d.region, t = d.truth;
      const anchor = SP.anchorMode(d);
      const ref = (anchor ? anchor.nu : t.numax) - 0.3 * fold; // radial ridge sits 30% in
      const nRows = 2 * ROWS_EACH_SIDE + 1;
      const rowH = ph / nRows;
      // Shade from FLOOR x background (pale) to cap x background (full ink). Pure
      // noise exceeds 2.5x in about 8% of bins, so some speckle always remains.
      const FLOOR = 2.5, logFloor = Math.log(FLOOR);
      const cap = Math.max(10, 2 + 1.5 * t.snr), logCap = Math.log(cap) - logFloor;
      const [sr, sg, sb] = hexToRgb(c.sheet), [ir, ig, ib] = hexToRgb(c.ink);

      ctx.save();
      ctx.beginPath(); ctx.rect(L, T, pw, ph); ctx.clip();
      const half = r.df / 2;
      for (let i = 0; i < r.obs.length; i++) {
        const ratio = r.obs[i] / r.background[i];
        if (ratio <= FLOOR) continue;
        const tt = Math.min(1, 0.12 + 0.88 * (Math.log(ratio) - logFloor) / logCap);
        const f = r.df * (r.k0 + i);
        ctx.fillStyle = "rgb(" + Math.round(sr + (ir - sr) * tt) + "," + Math.round(sg + (ig - sg) * tt) + "," + Math.round(sb + (ib - sb) * tt) + ")";
        // a bin can straddle the fold; draw each part in its own row
        let a = f - half - ref;
        const end = f + half - ref;
        while (a < end) {
          const row = Math.floor(a / fold);
          const b = Math.min(end, (row + 1) * fold);
          if (row >= -ROWS_EACH_SIDE && row <= ROWS_EACH_SIDE) {
            const x = L + ((a - row * fold) / fold) * pw;
            const wd = Math.max(1, ((b - a) / fold) * pw);
            const y = T + (ROWS_EACH_SIDE - row) * rowH;
            ctx.fillRect(x, y + 0.5, wd + 0.3, rowH - 1);
          }
          a = b + 1e-9;
        }
      }
      ctx.restore();

      // frame + ticks
      ctx.strokeStyle = c.ink; ctx.lineWidth = 1; ctx.fillStyle = c.ink2; ctx.font = FONT;
      ctx.strokeRect(L + 0.5, T + 0.5, pw - 1, ph - 1);
      const step = niceStep(fold, w < 420 ? 4 : 6);
      ctx.textAlign = "center";
      for (let v = 0; v <= fold + 1e-9; v += step) {
        const px = Math.round(L + (v / fold) * pw) + 0.5;
        ctx.beginPath(); ctx.moveTo(px, T + ph); ctx.lineTo(px, T + ph - 6); ctx.stroke();
        ctx.fillText(String(+v.toPrecision(4)), px, T + ph + 14);
      }
      ctx.fillText("frequency modulo Δν (μHz), folded on " + SP.fmt(fold, 3) + " μHz", L + pw / 2, h - 5);
      ctx.textAlign = "right";
      for (let row = -ROWS_EACH_SIDE; row <= ROWS_EACH_SIDE; row += 2) {
        const y = T + (ROWS_EACH_SIDE - row + 0.5) * rowH;
        ctx.fillText(SP.fmt(ref + (row + 0.3) * fold, 3), L - 6, y + 4);
      }
      ctx.save();
      ctx.translate(11, T + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center";
      ctx.fillText("frequency (μHz)", 0, 0);
      ctx.restore();

      // where the true ridges are in the central row
      if (anchor) {
        ctx.fillStyle = c.ink; ctx.textAlign = "center";
        const central = d.modes.filter((m) => m.n === anchor.n);
        const yMid = T + ROWS_EACH_SIDE * rowH;
        for (const m of central) {
          let off = (m.nu - ref) % fold; if (off < 0) off += fold;
          const px = L + (off / fold) * pw;
          ctx.font = SERIF_I;
          ctx.fillText("ℓ=" + m.l, px, T - 7);
          ctx.strokeStyle = c.ink; ctx.lineWidth = 1.2;
          ctx.beginPath(); ctx.moveTo(px, T - 4); ctx.lineTo(px, T + 4); ctx.stroke();
          // small pointer on the central row
          ctx.beginPath(); ctx.moveTo(L - 1, yMid + rowH / 2); ctx.lineTo(L + 5, yMid + rowH / 2); ctx.stroke();
        }
      }
    }
    return {
      set(data, fold) { state.data = data; state.fold = fold; draw(); },
      draw,
    };
  };

  // ---------- estimate strip (SVG) ----------

  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, text) {
    const node = document.createElementNS(NS, tag);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    if (text != null) node.textContent = text;
    return node;
  }
  SP.svgEl = el;

  let uid = 0;
  function hatchPattern(svg, color) {
    const id = "hatch" + ++uid;
    const defs = el("defs", {});
    const pat = el("pattern", { id, width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    pat.appendChild(el("line", { x1: 0, y1: 0, x2: 0, y2: 5, stroke: color, "stroke-width": 1.4 }));
    defs.appendChild(pat);
    svg.appendChild(defs);
    return "url(#" + id + ")";
  }

  /* opts: {truth, est, i68, i95, members:[{v,s}], crbRel, withheld, placeholder, name} */
  SP.renderStrip = function (host, o) {
    host.textContent = "";
    const W = 360, H = 96, PAD = 14;
    const svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img" });
    const dev = (v) => v / o.truth - 1;
    let reach = 0.004;
    if (o.i95) reach = Math.max(reach, Math.abs(dev(o.i95[0])), Math.abs(dev(o.i95[1])));
    if (o.crbRel) reach = Math.max(reach, 1.3 * o.crbRel);
    for (const m of o.members || []) reach = Math.max(reach, Math.abs(dev(m.v)) + (m.s || 0) / o.truth * 0.5);
    reach = Math.min(reach * 1.12, 1.5);
    const step = niceStep(reach, 2);
    const R = Math.max(step, Math.ceil(reach / step) * step);
    const X = (rel) => PAD + ((Math.max(-R, Math.min(R, rel)) + R) / (2 * R)) * (W - 2 * PAD);
    const cob = "var(--cobalt)", ink = "var(--ink)";
    const hatchFill = o.withheld ? hatchPattern(svg, SP.cssVar("--cobalt")) : null;

    let label = o.name + ": ";
    if (o.est == null) label += "no estimate";
    else label += "estimate " + SP.fmt(o.est, 3) + " microhertz, " + SP.pct(dev(o.est)) + " from the truth";
    svg.setAttribute("aria-label", label);

    // axis
    const axisY = 76;
    svg.appendChild(el("line", { x1: PAD, x2: W - PAD, y1: axisY, y2: axisY, stroke: "var(--rule)", "stroke-width": 1 }));
    for (const v of [-R, -R / 2, 0, R / 2, R]) {
      svg.appendChild(el("line", { x1: X(v), x2: X(v), y1: axisY, y2: axisY + 4, stroke: "var(--ink-2)", "stroke-width": 1 }));
      const txt = v === 0 ? "truth" : (v > 0 ? "+" : "−") + SP.fmt(Math.abs(100 * v), 2) + "%";
      svg.appendChild(el("text", { x: X(v), y: axisY + 16, "text-anchor": "middle" }, txt));
    }

    // Cramér–Rao limit, centred on the truth
    if (o.crbRel) {
      const a = X(-o.crbRel), b = X(o.crbRel), y = 8;
      svg.appendChild(el("line", { x1: a, x2: b, y1: y, y2: y, stroke: ink, "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
      svg.appendChild(el("line", { x1: a, x2: a, y1: y - 4, y2: y + 4, stroke: ink, "stroke-width": 1.5 }));
      svg.appendChild(el("line", { x1: b, x2: b, y1: y - 4, y2: y + 4, stroke: ink, "stroke-width": 1.5 }));
    }

    if (o.est != null) {
      if (o.i95) {
        const a = X(dev(o.i95[0])), b = X(dev(o.i95[1]));
        svg.appendChild(el("rect", { x: a, y: 18, width: Math.max(1, b - a), height: 16, fill: hatchFill || "var(--cobalt-95)", stroke: "var(--cobalt-68)", "stroke-width": 1 }));
      }
      if (o.i68 && !o.withheld) {
        const a = X(dev(o.i68[0])), b = X(dev(o.i68[1]));
        svg.appendChild(el("rect", { x: a, y: 23, width: Math.max(1, b - a), height: 6, fill: cob }));
      }
      const ex = X(dev(o.est));
      svg.appendChild(el("line", { x1: ex, x2: ex, y1: 15, y2: 37, stroke: cob, "stroke-width": 2.5, "stroke-dasharray": o.placeholder ? "3 2" : "none" }));
      // members
      (o.members || []).forEach(function (m, i) {
        const y = 44 + i * 6;
        const mx = X(dev(m.v));
        if (m.s) {
          svg.appendChild(el("line", { x1: X(dev(m.v - m.s)), x2: X(dev(m.v + m.s)), y1: y, y2: y, stroke: cob, "stroke-width": 1, opacity: 0.55 }));
        }
        svg.appendChild(el("line", { x1: mx, x2: mx, y1: y - 2.5, y2: y + 2.5, stroke: cob, "stroke-width": 2 }));
      });
    }
    // truth
    svg.appendChild(el("line", { x1: X(0), x2: X(0), y1: 2, y2: axisY, stroke: ink, "stroke-width": 1.5 }));
    host.appendChild(svg);
  };

  // ---------- across observation lengths (SVG small multiples) ----------

  /* rows: [{days, pred, crb, source}] ; current: days ; onPick(days) */
  SP.renderSweep = function (host, rows, current, onPick) {
    host.textContent = "";
    const W = Math.max(300, Math.round(host.clientWidth || 360));
    const H = 220, top = 24, bottom = 180, gap = W < 480 ? 16 : 40, lead = 40;
    const svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "group", "aria-label": "Uncertainty at each observation length" });
    const half = (W - lead - gap - 6) / 2;
    const panels = [
      { key: "dnu", title: "Δν", x0: lead, x1: lead + half },
      { key: "numax", title: "ν", sub: "max", x0: lead + half + gap, x1: W - 6 },
    ];
    const vals = [];
    for (const r of rows) {
      for (const p of panels) {
        if (r.pred && r.pred[p.key + "_rel_sigma"] > 0) vals.push(r.pred[p.key + "_rel_sigma"]);
        if (r.crb && r.crb[p.key] > 0) vals.push(r.crb[p.key]);
      }
    }
    if (!vals.length) {
      svg.appendChild(el("text", { x: 0, y: 40 }, "Waiting for the five observation lengths."));
      host.appendChild(svg);
      return;
    }
    const lo = Math.max(1e-5, Math.min.apply(null, vals)), hi = Math.min(3, Math.max.apply(null, vals));
    const e0 = Math.floor(Math.log10(lo) - 0.15), e1 = Math.ceil(Math.log10(hi) + 0.05);
    const Y = (v) => bottom - ((Math.log10(Math.max(Math.min(v, Math.pow(10, e1)), Math.pow(10, e0))) - e0) / (e1 - e0)) * (bottom - top);
    const dmin = Math.log(rows[0].days), dmax = Math.log(rows[rows.length - 1].days);
    const hatchFill = hatchPattern(svg, SP.cssVar("--cobalt"));
    const placeholder = rows.some((r) => r.source === "placeholder");

    panels.forEach(function (p, pi) {
      const inset = W < 480 ? 10 : 26;
      const Xd = (days) => p.x0 + inset + ((Math.log(days) - dmin) / (dmax - dmin)) * (p.x1 - p.x0 - 2 * inset);
      svg.appendChild(el("rect", { x: p.x0, y: top, width: p.x1 - p.x0, height: bottom - top, fill: "var(--sheet)", stroke: "var(--ink)", "stroke-width": 1 }));
      const title = el("text", { x: p.x0 + 2, y: top - 7, style: "font-family: var(--serif); font-style: italic; font-size: 14px; fill: var(--ink)" }, p.title);
      if (p.sub) title.appendChild(el("tspan", { dy: 3, style: "font-size: 9px; font-style: normal" }, p.sub));
      svg.appendChild(title);
      for (let e = e0; e <= e1; e++) {
        const y = Y(Math.pow(10, e));
        svg.appendChild(el("line", { x1: p.x0, x2: p.x0 + 5, y1: y, y2: y, stroke: "var(--ink)", "stroke-width": 1 }));
        svg.appendChild(el("line", { x1: p.x1, x2: p.x1 - 5, y1: y, y2: y, stroke: "var(--ink)", "stroke-width": 1 }));
        if (pi === 0) svg.appendChild(el("text", { x: p.x0 - 4, y: y + 4, "text-anchor": "end" }, +(100 * Math.pow(10, e)).toPrecision(1) + "%"));
      }
      // current length
      if (current >= rows[0].days && current <= rows[rows.length - 1].days) {
        const cx = Xd(current);
        svg.appendChild(el("line", { x1: cx, x2: cx, y1: top, y2: bottom, stroke: "var(--ink)", "stroke-width": 1, opacity: 0.45 }));
        svg.appendChild(el("path", { d: "M" + (cx - 4) + " " + (bottom + 1) + " L" + (cx + 4) + " " + (bottom + 1) + " L" + cx + " " + (bottom - 6) + " Z", fill: "var(--ink)" }));
      }
      // Cramér–Rao
      let path = "";
      for (const r of rows) if (r.crb && r.crb[p.key] > 0) path += (path ? " L" : "M") + Xd(r.days) + " " + Y(r.crb[p.key]);
      if (path) svg.appendChild(el("path", { d: path, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
      // network
      path = "";
      for (const r of rows) if (r.pred && r.pred[p.key + "_rel_sigma"] > 0) path += (path ? " L" : "M") + Xd(r.days) + " " + Y(r.pred[p.key + "_rel_sigma"]);
      if (path) svg.appendChild(el("path", { d: path, fill: "none", stroke: "var(--cobalt)", "stroke-width": 1.5, "stroke-dasharray": placeholder ? "2 3" : "none" }));
      for (const r of rows) {
        const x = Xd(r.days);
        const sig = r.pred ? r.pred[p.key + "_rel_sigma"] : null;
        const colGroup = el("g", { class: "col", tabindex: 0, role: "button" });
        let label = r.days + " days, " + (p.key === "dnu" ? "spacing" : "nu max") + ": ";
        label += sig > 0 ? "network uncertainty " + SP.pct(sig) : "no estimate";
        if (r.pred && r.pred.abstain) label += ", abstains";
        if (r.crb && r.crb[p.key] > 0) label += ", limit " + SP.pct(r.crb[p.key]);
        colGroup.setAttribute("aria-label", label + ". Select this length.");
        colGroup.appendChild(el("rect", { x: x - 13, y: top + 1, width: 26, height: bottom - top + 22, fill: "transparent" }));
        if (sig > 0) {
          const abst = r.pred.abstain;
          colGroup.appendChild(el("circle", { cx: x, cy: Y(sig), r: 4.5, fill: abst ? "var(--sheet)" : "var(--cobalt)", stroke: "var(--cobalt)", "stroke-width": 1.5 }));
          if (abst) colGroup.appendChild(el("circle", { cx: x, cy: Y(sig), r: 4.5, fill: hatchFill }));
        }
        const lab = el("text", { x: x, y: bottom + 15, "text-anchor": "middle" }, String(r.days));
        if (Math.abs(current - r.days) < 0.5) lab.setAttribute("style", "fill: var(--ink); font-weight: 700");
        colGroup.appendChild(lab);
        colGroup.addEventListener("click", function () { onPick(r.days); });
        colGroup.addEventListener("keydown", function (ev) {
          if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); onPick(r.days); }
        });
        svg.appendChild(colGroup);
      }
      svg.appendChild(el("text", { x: (p.x0 + p.x1) / 2, y: H - 5, "text-anchor": "middle" }, "days watched"));
    });
    host.appendChild(svg);
  };

  // ---------- the star's disc next to the Sun ----------

  function starColour(teff) {
    // Rough blackbody tint between 3800 K (deep orange) and 5600 K (pale yellow).
    const t = Math.max(0, Math.min(1, (teff - 3800) / 1800));
    const a = [236, 122, 44], b = [250, 214, 132];
    return "rgb(" + a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",") + ")";
  }

  /* o: {trueRadius, teff, est: {median,p16,p84}|null} */
  SP.renderDisc = function (svg, o) {
    svg.textContent = "";
    const C = 60;
    const outer = Math.max(o.trueRadius, o.est ? o.est.p84 : 0) * 1.04;
    const k = 54 / outer; // px per solar radius
    if (o.est) {
      const r1 = o.est.p16 * k, r2 = o.est.p84 * k;
      svg.appendChild(el("circle", { cx: C, cy: C, r: (r1 + r2) / 2, fill: "none", stroke: "var(--cobalt-68)", "stroke-width": Math.max(1, r2 - r1) }));
    }
    svg.appendChild(el("circle", { cx: C, cy: C, r: o.trueRadius * k, fill: starColour(o.teff), stroke: "var(--ink)", "stroke-width": 1.2 }));
    if (o.est) {
      svg.appendChild(el("circle", { cx: C, cy: C, r: o.est.median * k, fill: "none", stroke: "var(--cobalt)", "stroke-width": 1.6 }));
    }
    const sunR = Math.max(1.2, k);
    svg.appendChild(el("circle", { cx: 8 + sunR, cy: 112 - sunR, r: sunR, fill: "var(--ink)" }));
    svg.appendChild(el("text", { x: 14 + 2 * sunR, y: 115, style: "font-size: 10px" }, "Sun"));
    svg.setAttribute("aria-label", "The star is " + SP.fmt(o.trueRadius, 3) + " times the radius of the Sun" +
      (o.est ? "; the network's estimate is " + SP.fmt(o.est.median, 3) : ""));
  };
})();
