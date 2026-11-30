(function () {
  try {
    var D = window.HM_DATA; if (!D || document.getElementById('scores')) return;
    var f2 = function (v) { return Number(v).toFixed(2); };
    var mean = D.perCity.mean, first = D.metrics.models.rows[0];
    var rows = D.perCity.cities.slice().sort(function (a, b) { return b.R2_within - a.R2_within; });
    var jaipurHot = D.metrics.hotspot_detection.cities.Jaipur, jaipurCool = D.cooling.rows[0];

    /* ---- score towers: one scale for all three, full outline = 1.0, one brick = 0.1 ---- */
    var H = 200;
    function plus(now, before) { return '▲ +' + f2(now - before) + ' vs first model (' + f2(before) + ')'; }
    function tower(o) {
      var px = o.v * H, whole = Math.floor(px / 20 + 1e-6), rest = px - whole * 20, bricks = '', i;
      for (i = 0; i < whole; i++) bricks += '<div class="tower-brick"></div>';
      if (rest > 0.5) bricks += '<div class="tower-brick" style="height:' + rest.toFixed(1) + 'px' + (rest < 8 ? ';box-shadow:none' : '') + '"></div>';
      return '<div class="tower" style="--c:' + o.c + ';--c-dark:' + o.dark + '"><div class="tower-card"><div class="v">' + f2(o.v) + '</div><div class="l">' + o.label + '</div><div class="s">' + o.sub + '</div><div class="d">' + o.delta + '</div></div>' +
        '<div class="tower-shaft" role="img" aria-label="' + o.label + ' ' + f2(o.v) + ' on a scale from 0 to 1">' + (o.ref != null ? '<div class="tower-ref" style="bottom:' + (o.ref * H) + 'px"><span>' + o.refText + '</span></div>' : '') + '<div class="tower-fill" style="animation-delay:' + o.delay + 's">' + bricks + '</div></div><div class="tower-base"></div></div>';
    }
    var kpis = document.getElementById('kpis');
    if (kpis) {
      var box = document.createElement('div'); box.className = 'scores'; box.id = 'scores';
      box.innerHTML =
        tower({v: mean.R2_within, label: 'R² inside the city', sub: f2(mean.R2_anomaly) + ' with each city’s offset removed', delta: plus(mean.R2_anomaly, first.R2_anomaly) + ', offset removed', c: '#0a66c2', dark: '#08508f', delay: 0}) +
        tower({v: mean.hot_AUC, label: 'Hotspot AUC', sub: 'finds each city’s hottest 10 % of pixels', delta: plus(mean.hot_AUC, first.hot_AUC), c: '#c91a09', dark: '#a31407', ref: 0.5, refText: 'random = 0.50', delay: 0.15}) +
        tower({v: mean.spearman, label: 'Rank match (Spearman)', sub: 'orders places from cool to hot', delta: plus(mean.spearman, first.spearman), c: '#237841', dark: '#1b5f33', delay: 0.3});
      kpis.parentNode.insertBefore(box, kpis);
      box.appendChild(kpis);
      var note = document.createElement('p'); note.className = 'tower-note';
      note.textContent = 'Means of the 10 held-out cities. All towers use one scale: the dashed outline is 1.00 and each full brick is 0.10.';
      box.appendChild(note);
    }

    /* ---- badges beside the India map ---- */
    var stage = document.querySelector('.hero-stage');
    if (stage) {
      [['b1', '#f2cd37', 'Top held-out city', rows[0].city + ' · R² ' + f2(rows[0].R2_within)],
       ['b2', '#c91a09', 'Jaipur hotspots', 'recall ' + f2(jaipurHot.recall) + ' · precision ' + f2(jaipurHot.precision)],
       ['b3', '#237841', jaipurCool.veg_dose_pct + ' % trees', 'close Jaipur’s modelled ' + Number(jaipurCool.pred_gap_C).toFixed(1) + ' °C gap']].forEach(function (b) {
        var el = document.createElement('div'); el.className = 'map-badge ' + b[0]; el.style.setProperty('--c', b[1]);
        el.innerHTML = '<i aria-hidden="true"></i><div><b>' + b[2] + '</b><span>' + b[3] + '</span></div>';
        stage.appendChild(el);
      });
    }

    /* ---- closing block ---- */
    var main = document.querySelector('main');
    if (main) {
      var stack = '<svg class="closing-stack" viewBox="0 0 280 190" aria-hidden="true">';
      [['#c91a09', 40, 140, 200], ['#f2cd37', 60, 103, 160], ['#0a66c2', 80, 66, 120], ['#237841', 100, 29, 80]].forEach(function (s) {
        var i, n = Math.round(s[3] / 40);
        for (i = 0; i < n; i++) stack += '<rect x="' + (s[1] + i * 40 + 9) + '" y="' + (s[2] - 9) + '" width="22" height="11" rx="3" fill="' + s[0] + '" stroke="#0a1020" stroke-width="2"/>';
        stack += '<rect x="' + s[1] + '" y="' + s[2] + '" width="' + s[3] + '" height="37" rx="5" fill="' + s[0] + '" stroke="#0a1020" stroke-width="2.5"/>';
      });
      stack += '</svg>';
      var sec = document.createElement('section'); sec.className = 'closing';
      sec.innerHTML = '<div class="wrap"><div class="closing-box"><div><span class="k">ISRO problem statement</span><h2>Want to check the work?</h2>' +
        '<p>Optimizing urban heat mitigation and cooling strategies via AI/ML. The code, the pipeline and the README tables behind these numbers are in the repository.</p>' +
        '<div class="closing-actions"><a class="main" href="https://github.com/Rounaksondawale/Heat_Map" target="_blank" rel="noopener">Open the repository</a><a class="alt" href="#top">Back to the top</a></div></div>' + stack + '</div></div>';
      main.appendChild(sec);
    }
  } catch (e) { console.error('finish', e); }
})();
