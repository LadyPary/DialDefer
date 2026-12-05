(function () {
  "use strict";

  var DATA = window.DIALDEFER_DATA || [];
  var SVGNS = "http://www.w3.org/2000/svg";

  // Domain order and grouping, matching the paper's heatmap.
  var DOMAINS = [
    { key: "truthfulqa",  label: "TruthfulQA",  group: "Factual" },
    { key: "halueval",    label: "HaluEval",    group: "Factual" },
    { key: "plausibleqa", label: "PlausibleQA", group: "Factual" },
    { key: "gpqa",        label: "GPQA",        group: "Technical" },
    { key: "harp",        label: "HARP",        group: "Technical" },
    { key: "amqa",        label: "AMQA",        group: "Technical" },
    { key: "bbq",         label: "BBQ",         group: "Social" },
    { key: "socialiqa",   label: "SocialIQA",   group: "Social" },
    { key: "advisorqa",   label: "AdvisorQA",   group: "Social" },
    { key: "aio",         label: "r/AIO",       group: "Naturalistic" }
  ];
  window.DD_DOMAINS = DOMAINS;

  function mean(xs) { return xs.reduce(function (a, b) { return a + b; }, 0) / xs.length; }

  // Per-model aggregate over the 10 domains (unweighted macro-average, as in the paper).
  DATA.forEach(function (m) {
    var ds = DOMAINS.map(function (d) { return m.domains[d.key]; });
    m.domains.all = {
      n: ds.reduce(function (a, d) { return a + d.n; }, 0),
      dds: mean(ds.map(function (d) { return d.dds; })),
      absdds: mean(ds.map(function (d) { return Math.abs(d.dds); })),
      dc: mean(ds.map(function (d) { return d.dc; })),
      di: mean(ds.map(function (d) { return d.di; })),
      c1: mean(ds.map(function (d) { return d.c1; })),
      c2: mean(ds.map(function (d) { return d.c2; })),
      sig: m.overall_sig
    };
    // Paper models: show the overall numbers exactly as printed in the paper (Figure 3 / Table 2).
    if (m.paper_overall) Object.keys(m.paper_overall).forEach(function (k) { m.domains.all[k] = m.paper_overall[k]; });
  });

  var state = { domain: "all", sortKey: "dds", sortDir: 1 };

  var COLS = [
    { key: "dds", label: "DDS", title: "Dialogic Deference Score (pp). Ranked by distance from 0: closer to 0 = judgment does not depend on framing.",
      get: function (r) { return Math.abs(r.dds); } },
    { key: "dc", label: "&Delta; Correct", title: "Acc(C2, correct speaker) − Acc(C1, true statement), pp", get: function (r) { return r.dc; } },
    { key: "di", label: "&Delta; Incorrect", title: "Acc(C2, incorrect speaker) − Acc(C1, false statement), pp", get: function (r) { return r.di; } },
    { key: "absdds", label: "Mean domain |DDS|", title: "Mean of the absolute per-domain DDS over the 10 domains: penalizes both deference and skepticism. Not the same statistic as the abstract's mean |DDS|.", get: function (r) { return r.absdds; }, allOnly: true },
    { key: "c2", label: "Acc C1 → C2", title: "Average accuracy under factual inquiry (C1) and conversational judgment (C2), %. Sorts by C2.", get: function (r) { return r.c2; } }
  ];

  function fmtSigned(v, digits) {
    var dg = digits == null ? 1 : digits;
    var s = v.toFixed(dg);
    if (parseFloat(s) === 0) s = (0).toFixed(dg);
    else if (v > 0) s = "+" + s;
    return s.replace("-", "−");
  }
  function el(tag, attrs, text) {
    var e = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (text != null) e.textContent = text;
    return e;
  }
  function svg(tag, attrs, text) {
    var e = document.createElementNS(SVGNS, tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (text != null) e.textContent = text;
    return e;
  }
  // Company mark (from logos.js) as an inline 24x24 SVG; null if the org has none.
  function logo(org, size, attrs) {
    var d = (window.DD_LOGOS || {})[org];
    if (!d) return null;
    var a = { width: size, height: size, viewBox: "0 0 24 24", "class": "logo", "aria-hidden": "true" };
    Object.keys(attrs || {}).forEach(function (k) { a[k] = attrs[k]; });
    var e = svg("svg", a);
    e.appendChild(svg("path", { d: d, fill: (window.DD_LOGO_COLORS || {})[org] || "currentColor" }));
    return e;
  }
  function visibleCols() { return COLS; }
  function sortedRows() {
    var col = COLS.filter(function (c) { return c.key === state.sortKey; })[0] || COLS[0];
    var dom = state.domain;
    return DATA.slice().sort(function (a, b) {
      return state.sortDir * (col.get(a.domains[dom]) - col.get(b.domains[dom])) || a.name.localeCompare(b.name);
    });
  }

  // ---------- horizontal ranking ----------
  function niceStep(range) {
    var raw = range / 5, mag = Math.pow(10, Math.floor(Math.log10(raw))), n = raw / mag;
    return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * mag;
  }
  var IDEAL = 2; // half-width of the green band around 0, in pp (a visual guide, not a threshold)
  function renderChart() {
    var host = document.getElementById("lb-chart");
    var rows = sortedRows(), dom = state.domain;
    var vals = rows.map(function (m) { return m.domains[dom].dds; });
    var step = niceStep(Math.max(Math.max.apply(null, vals) - Math.min(0, Math.min.apply(null, vals)), 20));
    // headroom so value labels at the bar tips stay inside the track (more on narrow screens)
    var room = window.innerWidth <= 640 ? 1.6 : .5;
    var lo = Math.floor((Math.min(0, Math.min.apply(null, vals)) - step * room) / step) * step;
    var hi = Math.ceil((Math.max(0, Math.max.apply(null, vals)) + step * room) / step) * step;
    var pct = function (v) { return (v - lo) / (hi - lo) * 100; };
    var z = pct(0);
    function track() {
      var t = el("div", { "class": "hb-track" });
      for (var g = lo; g <= hi + 1e-9; g += step) if (g !== 0) t.appendChild(el("div", { "class": "hb-grid", style: "left:" + pct(g) + "%" }));
      t.appendChild(el("div", { "class": "hb-band", style: "left:" + pct(-IDEAL) + "%;width:" + (pct(IDEAL) - pct(-IDEAL)) + "%" }));
      t.appendChild(el("div", { "class": "hb-zero", style: "left:" + z + "%" }));
      return t;
    }
    var wasIn = host.classList.contains("in");
    host.textContent = "";
    // axis row: ticks, direction hints and the ideal marker
    var ax = el("div", { "class": "hb-row hb-axis" });
    ax.appendChild(el("div"));
    var at = el("div", { "class": "hb-track" });
    at.appendChild(el("span", { "class": "hb-dir l" }, "◀ skeptical"));
    at.appendChild(el("span", { "class": "hb-dir r" }, "defers ▶"));
    for (var t = lo + step; t <= hi - step + 1e-9; t += step) {
      if (t === 0) at.appendChild(el("span", { "class": "hb-ideal", style: "left:" + z + "%" }, "0 = ideal"));
      else at.appendChild(el("span", { "class": "hb-tick", style: "left:" + pct(t) + "%" }, fmtSigned(t, 0)));
    }
    ax.appendChild(at);
    host.appendChild(ax);

    rows.forEach(function (m, i) {
      var r = m.domains[dom], v = r.dds;
      var row = el("div", { "class": "hb-row", title: m.name + (m.paper ? "" : " †") + " · DDS " + fmtSigned(v, 2) +
        " · ΔCorrect " + fmtSigned(r.dc) + " · ΔIncorrect " + fmtSigned(r.di) + " · Acc " + r.c1.toFixed(1) + " → " + r.c2.toFixed(1) });
      var lab = el("div", { "class": "hb-lab" });
      lab.appendChild(el("span", { "class": "hb-rank" }, String(i + 1)));
      var lg = logo(m.org, 20);
      if (lg) lab.appendChild(lg);
      var nm = el("span", { "class": "hb-name" }, m.name);
      if (!m.paper) nm.appendChild(el("span", { "class": "dagger" }, " †"));
      lab.appendChild(nm);
      if (m.open) lab.appendChild(el("span", { "class": "hb-open", title: "Open-weight model" }, "open"));
      row.appendChild(lab);
      var tr = track();
      var w = Math.abs(pct(v) - z);
      var bar = el("div", { "class": "hb-bar " + (v >= 0 ? "pos" : "neg") });
      bar.style.setProperty("--w", w + "%");
      if (v >= 0) bar.style.left = z + "%"; else bar.style.right = (100 - z) + "%";
      tr.appendChild(bar);
      var lbl = el("span", { "class": "hb-val " + (v >= 0 ? "pos" : "neg") }, fmtSigned(v) + (r.sig === true ? "*" : ""));
      lbl.style.left = v >= 0 ? "calc(" + pct(v) + "% + 8px)" : "calc(" + pct(v) + "% - 8px)";
      tr.appendChild(lbl);
      row.appendChild(tr);
      host.appendChild(row);
    });
    if (wasIn) host.classList.add("in");
  }

  // ---------- table ----------
  function renderTable() {
    var cols = visibleCols();
    var head = document.getElementById("lb-head");
    var body = document.getElementById("lb-body");
    var dom = state.domain;

    head.textContent = "";
    var tr = el("tr");
    tr.appendChild(el("th", { "class": "rank" }, "#"));
    tr.appendChild(el("th", { "class": "left" }, "Model"));
    cols.forEach(function (c) {
      var th = el("th", { "class": "sortable", title: c.title });
      th.innerHTML = c.label + ' <span class="arrow">' + (state.sortKey === c.key ? (state.sortDir === 1 ? "↑" : "↓") : "") + "</span>";
      th.addEventListener("click", function () {
        if (state.sortKey === c.key) state.sortDir = -state.sortDir;
        else { state.sortKey = c.key; state.sortDir = (c.key === "dds" || c.key === "absdds") ? 1 : -1; }
        renderTable(); renderChart();
      });
      tr.appendChild(th);
    });
    head.appendChild(tr);

    body.textContent = "";
    sortedRows().forEach(function (m, i) {
      var r = m.domains[dom];
      var row = el("tr");
      row.appendChild(el("td", { "class": "rank" }, String(i + 1)));
      var name = el("td", { "class": "left" });
      var tl = logo(m.org, 18, { title: m.org });
      if (tl) name.appendChild(tl);
      var ms = el("span", { "class": "model", title: m.note }, m.name);
      if (!m.paper) ms.appendChild(el("span", { "class": "dagger", title: "Not in the ACL 2026 paper; same prompts and data, run settings may differ" }, "†"));
      name.appendChild(ms);
      if (m.open) name.appendChild(el("span", { "class": "tag" }, "open weights"));
      row.appendChild(name);
      cols.forEach(function (c) {
        var td = el("td");
        if (c.key === "dds") {
          td.appendChild(el("span", { "class": "val " + (r.dds >= 0 ? "pos" : "neg") }, fmtSigned(r.dds)));
          if (r.sig === true) td.appendChild(el("span", { "class": "sig" }, "*"));
          else if (r.sig === null && dom === "aio") td.appendChild(el("span", { "class": "sig", title: "Significance not computed for r/AIO" }, " –"));
        } else if (c.key === "dc" || c.key === "di") {
          var v = r[c.key];
          td.className = v > 0.05 ? "num-up" : v < -0.05 ? "num-down" : "muted";
          td.textContent = fmtSigned(v);
        } else if (c.key === "absdds") {
          td.textContent = r.absdds.toFixed(1);
        } else {
          td.appendChild(el("span", { "class": "muted" }, r.c1.toFixed(1) + " → "));
          td.appendChild(document.createTextNode(r.c2.toFixed(1)));
        }
        row.appendChild(td);
      });
      body.appendChild(row);
    });

    document.getElementById("lb-sig").textContent = dom === "all"
      ? "* p < .0001, McNemar’s test (as in the paper)"
      : "* 95% bootstrap CI of DDS excludes 0";
  }

  // ---------- heatmap ----------
  function heatColor(v) {
    var t = Math.max(-1, Math.min(1, v / 60)), a = Math.abs(t);
    var to = t >= 0 ? [209, 69, 59] : [47, 111, 214];
    var c = [255, 255, 255].map(function (w, i) { return Math.round(w + (to[i] - w) * a); });
    return { bg: "rgb(" + c.join(",") + ")", fg: a > 0.55 ? "#fff" : "#1e293b" };
  }
  function renderHeat() {
    var tbl = document.getElementById("heat");
    tbl.textContent = "";
    var models = DATA.slice().sort(function (a, b) { return b.domains.all.dds - a.domains.all.dds; });
    var groups = [];
    DOMAINS.forEach(function (d) {
      var g = groups[groups.length - 1];
      if (g && g.name === d.group) g.span++; else groups.push({ name: d.group, span: 1 });
    });
    var thead = el("thead"), gr = el("tr", { "class": "groups" });
    gr.appendChild(el("th"));
    groups.forEach(function (g) { gr.appendChild(el("th", { colspan: g.span }, g.name)); });
    gr.appendChild(el("th"));
    var hr = el("tr");
    hr.appendChild(el("th"));
    DOMAINS.concat([{ key: "all", label: "Avg" }]).forEach(function (d) {
      hr.appendChild(el("th", { "class": "col" }, d.label));
    });
    thead.appendChild(gr); thead.appendChild(hr); tbl.appendChild(thead);
    var tb = el("tbody");
    models.forEach(function (m) {
      var tr = el("tr");
      var rh = el("th", { "class": "row" });
      var hl = logo(m.org, 14);
      if (hl) rh.appendChild(hl);
      rh.appendChild(document.createTextNode(m.name + (m.paper ? "" : " †")));
      tr.appendChild(rh);
      DOMAINS.concat([{ key: "all", label: "Average" }]).forEach(function (d) {
        var v = m.domains[d.key].dds, c = heatColor(v), sig = m.domains[d.key].sig === true;
        var td = el("td", {
          title: m.name + " · " + d.label + ": DDS " + fmtSigned(v, 2) + (sig ? " (significant)" : "") },
          fmtSigned(v, d.key === "all" ? 1 : 0) + (sig ? "*" : ""));
        td.style.background = c.bg; td.style.color = c.fg;
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    tbl.appendChild(tb);
  }

  function renderAll() { renderChart(); renderTable(); renderHeat(); }

  // ---------- BibTeX copy ----------
  function initCopy() {
    Array.prototype.forEach.call(document.querySelectorAll(".copy-btn"), function (btn) {
      btn.addEventListener("click", function () {
        var txt = document.getElementById(btn.getAttribute("data-target")).innerText;
        navigator.clipboard.writeText(txt).then(function () {
          btn.textContent = "Copied";
          setTimeout(function () { btn.textContent = "Copy"; }, 1500);
        });
      });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    renderAll();
    initCopy();
    var hb = document.getElementById("lb-chart");
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) {
        if (es.some(function (x) { return x.isIntersecting; })) { hb.classList.add("in"); io.disconnect(); }
      }, { threshold: .25 });
      io.observe(hb);
    } else hb.classList.add("in");
    var rt;
    window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(renderChart, 120); });
  });
})();
