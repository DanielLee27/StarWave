/* A real star: ask /api/star, draw the spectrum, say what the network concluded.
   Everything shown comes from the server's reply; nothing is computed here
   except the drawing. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const form = $("real-form"), canvas = $("real-canvas"), out = $("real-result");
  if (!form) return;

  $("real-mission").addEventListener("change", function () {
    const tess = this.value === "tess";
    $("real-days").value = "27";
    $("real-days").disabled = tess; // one TESS sector is about 27 days
    $("real-id").value = tess ? "31852879" : "4448777";
  });

  function draw(spec, marks) {
    const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
    const L = 56, R = 12, T = 10, B = 34;
    ctx.clearRect(0, 0, w, h);
    const f = spec.freq, p = spec.obs_max;
    const pos = p.filter((v) => v > 0);
    const lx0 = Math.log10(f[0]), lx1 = Math.log10(f[f.length - 1]);
    const ly0 = Math.log10(Math.min(...pos)), ly1 = Math.log10(Math.max(...pos));
    const X = (v) => L + (Math.log10(v) - lx0) / (lx1 - lx0) * (w - L - R);
    const Y = (v) => T + (ly1 - Math.log10(v)) / (ly1 - ly0) * (h - T - B);
    const ink = getComputedStyle(document.body).getPropertyValue("--ink") || "#e9eef4";
    ctx.strokeStyle = ink; ctx.globalAlpha = 0.8; ctx.lineWidth = 1;
    ctx.beginPath();
    f.forEach((v, i) => { if (p[i] > 0) (i ? ctx.lineTo : ctx.moveTo).call(ctx, X(v), Y(p[i])); });
    ctx.stroke(); ctx.globalAlpha = 1;
    ctx.fillStyle = ink; ctx.font = "12px sans-serif";
    [1, 10, 100].forEach((v) => { if (v >= f[0] && v <= f[f.length - 1]) ctx.fillText(v + " μHz", X(v) - 12, h - 12); });
    ctx.save(); ctx.translate(14, h / 2 + 40); ctx.rotate(-Math.PI / 2); ctx.fillText("power (log)", 0, 0); ctx.restore();
    marks.forEach(([v, colour, label, dash]) => {
      if (!(v > f[0] && v < f[f.length - 1])) return;
      ctx.strokeStyle = colour; ctx.setLineDash(dash); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(X(v), T); ctx.lineTo(X(v), h - B); ctx.stroke();
      ctx.setLineDash([]); ctx.fillStyle = colour; ctx.fillText(label, X(v) + 4, T + 12 + (dash.length ? 14 : 0));
    });
  }

  const fmt = (v, d) => (v == null ? "–" : Number(v).toFixed(d));
  const pct = (v) => (v == null ? "–" : (100 * v).toFixed(1) + "%");

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    const mission = $("real-mission").value, id = $("real-id").value, days = $("real-days").value;
    $("real-go").disabled = true;
    out.textContent = "Fetching and processing the light curve…";
    try {
      const reply = await fetch(`/api/star?mission=${mission}&id=${encodeURIComponent(id)}&obs_days=${days}`);
      const data = await reply.json();
      if (!reply.ok) throw new Error(data.detail || reply.statusText);
      const p = data.prediction, info = data.info;
      const marks = [];
      if (info.numax_cat) marks.push([info.numax_cat, "#8a94a6", "catalog ν_max", [4, 4]]);
      if (p) marks.push([p.numax, "#4f9bff", "network ν_max", []]);
      draw(data.spectrum, marks);
      const parts = [];
      if (!p) parts.push("No trained network is loaded (" + data.prediction_note + ").");
      else if (p.abstain) parts.push(`The network declines: ${p.abstain_reasons.join("; ")}. Its best guess would be Δν ${fmt(p.dnu, 3)} μHz.`);
      else {
        parts.push(`Network: ν_max ${fmt(p.numax, 1)} μHz ± ${pct(p.numax_rel_sigma)}, Δν ${fmt(p.dnu, 3)} μHz ± ${pct(p.dnu_rel_sigma)}` +
                   (p.calibrated ? " (calibrated 68%)" : "") + ".");
        if (data.derived) parts.push(`Mass ${fmt(data.derived.mass.median, 2)} M☉ (${fmt(data.derived.mass.p16, 2)}–${fmt(data.derived.mass.p84, 2)}), ` +
                                     `radius ${fmt(data.derived.radius.median, 1)} R☉ (${fmt(data.derived.radius.p16, 1)}–${fmt(data.derived.radius.p84, 1)}).`);
      }
      if (info.numax_cat) parts.push(`${info.catalog}: ν_max ${fmt(info.numax_cat, 1)}, Δν ${fmt(info.dnu_cat, 3)} μHz (from years of data).`);
      else parts.push(`Not in ${info.catalog}, so there is nothing to compare with.`);
      if (info.dataset_split) parts.push(`Note: this star is in the project's ${info.dataset_split} set` +
                                         (info.dataset_split === "train" ? ", so the network has seen it." : "."));
      if (data.teff_note) parts.push(data.teff_note + ".");
      out.textContent = parts.join(" ");
    } catch (err) {
      out.textContent = "Could not answer for this star: " + err.message;
    } finally {
      $("real-go").disabled = false;
    }
  });
})();
