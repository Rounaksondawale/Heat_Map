(function () {
  try {
    var results = document.getElementById('results'), wrap = results && results.querySelector('.wrap');
    if (!wrap || document.getElementById('rt-bar')) return;
    var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
    var byId = function (id) { return document.getElementById(id); };
    var figure = function (name) { return document.querySelector('figure[data-name="' + name + '"]'); };

    var TABS = [
      {k: 'accuracy', t: 'Accuracy', s: 'Did the model improve?', cards: ['v5', 'v6']},
      {k: 'cities', t: 'Cities', s: 'Scores city by city', cards: ['v4']},
      {k: 'hotspots', t: 'Hotspots', s: 'Where it is hot, and why', cards: ['v7', 'v7fig'], figs: ['fig_delhi_drivers.png']},
      {k: 'cooling', t: 'Cooling', s: 'What closes the gap', cards: ['v8'], figs: ['fig_cooling_curves.png']}
    ];

    /* ---- build the tab bar and panels, then move the existing cards into them ---- */
    var bar = document.createElement('div'); bar.className = 'rt-bar'; bar.id = 'rt-bar';
    bar.innerHTML = '<div class="rt-list" role="tablist" aria-label="Results topics">' + TABS.map(function (x, i) {
      return '<button type="button" class="rt-tab" role="tab" id="rt-tab-' + x.k + '" aria-controls="rt-' + x.k + '" aria-selected="' + (i === 0) + '" tabindex="' + (i === 0 ? 0 : -1) + '"><b>' + x.t + '</b><span>' + x.s + '</span></button>';
    }).join('') + '</div>';
    var panels = document.createElement('div'); panels.className = 'rt-panels';
    TABS.forEach(function (x, i) {
      var p = document.createElement('div'); p.className = 'rt-panel' + (i === 0 ? ' on' : ''); p.id = 'rt-' + x.k;
      p.setAttribute('role', 'tabpanel'); p.setAttribute('aria-labelledby', 'rt-tab-' + x.k);
      var grid = document.createElement('div'); grid.className = 'g12'; p.appendChild(grid);
      x.cards.forEach(function (id) { var c = byId(id); if (c) grid.appendChild(c); });
      (x.figs || []).forEach(function (name) {
        var f = figure(name); if (!f) return;
        var card = document.createElement('div'); card.className = 'card s12 rt-figure'; card.id = 'rt-fig-' + x.k; card.appendChild(f); grid.appendChild(card);
      });
      if (i < TABS.length - 1) {
        var n = document.createElement('div'); n.className = 'rt-next';
        n.innerHTML = '<button type="button" class="pf-go" data-rt="' + TABS[i + 1].k + '">Next: ' + TABS[i + 1].t + ' →</button>';
        p.appendChild(n);
      }
      panels.appendChild(p);
    });
    var after = byId('findings') || wrap.querySelector('.g12');
    after.parentNode.insertBefore(bar, after.nextSibling);
    bar.parentNode.insertBefore(panels, bar.nextSibling);

    /* the old figure gallery and its heading are now empty */
    [byId('figures-h'), byId('figs'), byId('figs-src')].forEach(function (e) { if (e) e.style.display = 'none'; });
    var lead = byId('figures-h'); if (lead && lead.nextElementSibling && lead.nextElementSibling.tagName === 'P') lead.nextElementSibling.style.display = 'none';

    var tabs = Array.prototype.slice.call(bar.querySelectorAll('.rt-tab'));
    function select(k) {
      TABS.forEach(function (x, i) {
        var on = x.k === k;
        byId('rt-' + x.k).classList.toggle('on', on);
        tabs[i].setAttribute('aria-selected', String(on)); tabs[i].tabIndex = on ? 0 : -1;
        if (on && tabs[i].parentNode.scrollWidth > tabs[i].parentNode.clientWidth) tabs[i].parentNode.scrollLeft = tabs[i].offsetLeft - 8;
      });
    }
    /* jump so the tab bar sits just under the top menu */
    function toTabs() {
      var nav = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--nav-h')) || 60;
      var y = panels.getBoundingClientRect().top + window.scrollY - bar.offsetHeight - nav;
      window.scrollTo({top: Math.max(0, y), behavior: reduce ? 'auto' : 'smooth'});
    }
    bar.addEventListener('click', function (e) {
      var b = e.target.closest('.rt-tab'); if (!b) return;
      var below = panels.getBoundingClientRect().top < bar.getBoundingClientRect().bottom - 4;
      select(b.id.replace('rt-tab-', ''));
      if (below) toTabs();                      /* only move if the reader had scrolled into the panel */
    });
    bar.addEventListener('keydown', function (e) {
      var i = tabs.indexOf(document.activeElement); if (i < 0) return;
      var j = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : null;
      if (j === null) return;
      e.preventDefault(); j = (j + tabs.length) % tabs.length; tabs[j].focus(); select(TABS[j].k);
    });
    panels.addEventListener('click', function (e) { var b = e.target.closest('[data-rt]'); if (b) { select(b.dataset.rt); toTabs(); } });

    /* ---- problem-first overview cards: a question, a one-line answer, a way to the evidence ---- */
    var cards = document.querySelectorAll('#vz-tools .vz-card');
    var D = window.HM_DATA, jh = D.metrics.hotspot_detection.cities.Jaipur, top = D.metrics.group_importance.rows[0], cool = D.cooling.rows[0];
    [
      ['Where is it hot?', 'Ranked hotspot clusters. In Jaipur, recall is ' + Number(jh.recall).toFixed(2) + ' against hotspots found on observed temperature.', 'hotspots', 'See the hotspot results'],
      ['Why is it hot?', 'The model leans most on ' + top.group + ': shuffling it lowers R² by ' + Number(top.R2_drop).toFixed(2) + '.', 'hotspots', 'See what drives it'],
      ['What cools it?', 'In the model, ' + cool.veg_dose_pct + ' % trees close Jaipur’s ' + Number(cool.pred_gap_C).toFixed(1) + ' °C hotspot gap.', 'cooling', 'See the cooling doses']
    ].forEach(function (q, i) {
      var c = cards[i]; if (!c) return;
      var h = c.querySelector('h3'); h.textContent = q[0];
      var a = document.createElement('p'); a.className = 'pf-answer'; a.textContent = q[1]; h.parentNode.insertBefore(a, h.nextSibling);
      var b = document.createElement('button'); b.type = 'button'; b.className = 'pf-go pf-gap'; b.textContent = q[3] + ' →';
      b.addEventListener('click', function () {
        select(q[2]);
        var target = i === 1 ? byId('rt-fig-hotspots') : null;
        if (!target) return toTabs();
        target.style.scrollMarginTop = '150px'; target.scrollIntoView({behavior: reduce ? 'auto' : 'smooth', block: 'start'});
      });
      c.appendChild(b);
    });
  } catch (e) { console.error('flow', e); }
})();
