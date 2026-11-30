(function () {
  'use strict';
  try {
    var stage = document.getElementById('r3Stage'); if (!stage || stage.dataset.ready) return; stage.dataset.ready = '1';
    var GUIDE = true;                       /* set to false to remove the scientist from the replay */
    var D = window.HM_DATA;
    var HOT = D.metrics.hotspot_detection.cities.Jaipur;
    var J = D.cooling.rows[0];
    var COOL = {observed: J.obs_gap_C, modelled: J.pred_gap_C, dose: J.veg_dose_pct};
    /* Delhi's biggest hotspot, from the README figure docs/fig_delhi_drivers.png (not in the data files) */
    var DRIVERS = [['Vegetation', 2.11, 'veg'], ['Built-up', 1.10, 'built'], ['Terrain', 0.03], ['Land cover', -0.04], ['Albedo', -0.40], ['Water', -0.63, 'water']];
    var CHANNELS = [['Surface', 4, '#4f8a4c'], ['Terrain', 2, '#9aa3ad'], ['Urban form', 3, '#b13f3c'], ['Distances', 2, '#c9a96a'], ['Neighbourhood', 6, '#5598e7'], ['Surroundings', 28, '#256abf'], ['City-relative copies', 6, '#f0731a']];

    var $ = function (id) { return document.getElementById(id); };
    var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
    function isSmall() { return window.innerWidth <= 980; }
    var small = isSmall(), N = window.innerWidth < 600 ? 12 : 16;

    /* ---------------- the illustrative city ---------------- */
    var seed = 20; function rnd() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }
    var C1 = {x: N * 0.64, z: N * 0.40, r: N * 0.215}, C2 = {x: N * 0.47, z: N * 0.77, r: N * 0.135};
    function inC(c, x, z) { return Math.hypot(x + 0.5 - c.x, z + 0.5 - c.z) <= c.r; }
    var cells = [], spots = [];
    for (var z = 0; z < N; z++) for (var x = 0; x < N; x++) {
      var water = Math.abs((x + 0.5) - (z * 0.28 + N * 0.06)) < 0.8;
      var h1 = !water && inC(C1, x, z), h2 = !water && inC(C2, x, z), r = rnd(), type, floors = 0;
      if (water) type = 'water';
      else if (h1 || h2) { type = r < 0.55 ? 'build' : r < 0.95 ? 'open' : 'tree'; if (type === 'build') floors = 1 + Math.floor(rnd() * 3); }
      else if (x % 5 === 4 || z % 6 === 5) type = 'road';
      else { type = r < 0.28 ? 'build' : r < 0.68 ? 'tree' : 'open'; if (type === 'build') floors = 1 + (rnd() < 0.25 ? 1 : 0); }
      var base = {water: 0.04, tree: 0.2, road: 0.5, open: 0.5, build: 0.48}[type] + (rnd() - 0.5) * 0.07, bump = 0;
      if (h1 || h2) { var cc = h1 ? C1 : C2, d = Math.hypot(x + 0.5 - cc.x, z + 0.5 - cc.z) / cc.r; bump = (h1 ? 0.52 : 0.4) * (1 - 0.35 * d * d); base = 0.5; }
      var cell = {x: x, z: z, type: type, floors: floors, base: base, bump: bump, c1: h1, c2: h2};
      cells.push(cell);
      if (h1 && type === 'open') [[-0.23, -0.23], [0.23, -0.23], [-0.23, 0.23], [0.23, 0.23]].forEach(function (o) { spots.push({cell: cell, dx: o[0], dz: o[1], k: rnd()}); });
    }
    spots.sort(function (a, b) { return a.k - b.k; });

    var NATURAL = {water: [62, 146, 214], tree: [150, 196, 128], road: [128, 134, 146], open: [214, 192, 150], build: [232, 228, 218]};
    var RAMP = [[42, 111, 214], [143, 192, 232], [239, 227, 166], [238, 138, 60], [201, 26, 9]];
    var DIM = [196, 198, 204];
    function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
    function ramp(h) { h = Math.max(0, Math.min(0.999, h)); var k = h * 4, i = Math.floor(k); return mix(RAMP[i], RAMP[i + 1], k - i); }

    /* ---------------- state: everything the picture depends on ---------------- */
    var S = {step: 0, sat: 0, lift: 0, scan: 0, heat: 0, rank: 0, dose: 0, focus: null};
    function left() { return Math.max(0, 1 - S.dose / COOL.dose); }
    function cellHeat(c) { return c.base + c.bump * (c.c1 ? left() : 1); }
    function planted() { return Math.round(spots.length * S.dose / 100); }
    function heatAt(c) { var front = S.scan * (N + 2) - 1; return S.heat * Math.max(0, Math.min(1, front - c.x)); }
    function inFocus(c) { return S.focus === 'veg' ? (c.c1 && c.type === 'open') : S.focus === 'built' ? (c.c1 && c.type === 'build') : S.focus === 'water' ? c.type === 'water' : false; }
    var FOCUS_COL = {veg: [92, 200, 110], built: [230, 70, 55], water: [40, 130, 235]};
    function tone(c, natural) {                       /* the colour of a cell or building right now */
      var col = mix(natural, ramp(cellHeat(c)), heatAt(c) * (c.type === 'water' ? 0.35 : 0.88));
      if (S.focus) col = inFocus(c) ? FOCUS_COL[S.focus] : mix(col, DIM, 0.72);
      return col;
    }
    /* how far each layer rises in the "layers" step */
    function liftOf(kind) { return S.lift * (kind === 'tree' ? 4.4 : kind === 'build' ? 2.2 : 0); }

    /* ---------------- 3D view ---------------- */
    var view = $('r3View'), three = null;
    function build3d() {
      var T = window.THREE; if (!T) return null;
      var renderer;
      try { renderer = new T.WebGLRenderer({antialias: true, alpha: true}); } catch (e) { return null; }
      renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap;
      view.insertBefore(renderer.domElement, view.firstChild);
      var scene = new T.Scene(), cam = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 400);
      scene.add(new T.HemisphereLight(0xffffff, 0x8d93a5, 0.72));
      var sun = new T.DirectionalLight(0xffffff, 0.62); sun.position.set(-14, 26, 10); sun.castShadow = true;
      sun.shadow.mapSize.set(2048, 2048); var sc = sun.shadow.camera; sc.left = sc.bottom = -N; sc.right = sc.top = N; sc.far = 90; sun.shadow.bias = -0.0008;
      scene.add(sun);

      var dummy = new T.Object3D(), col = new T.Color(), off = N / 2 - 0.5;
      function inst(geo, count, cast) { var m = new T.InstancedMesh(geo, new T.MeshLambertMaterial({color: 0xffffff}), count); m.castShadow = !!cast; m.receiveShadow = true; m.frustumCulled = false; scene.add(m); return m; }
      function place(m, i, px, py, pz, s) { dummy.position.set(px, py, pz); var k = s == null ? 1 : s; dummy.scale.set(k, k, k); dummy.updateMatrix(); m.setMatrixAt(i, dummy.matrix); }
      function paintAt(m, i, c) { m.setColorAt(i, col.setRGB(c[0] / 255, c[1] / 255, c[2] / 255)); }
      function flatMat(hex, o) { return new T.MeshLambertMaterial(Object.assign({color: hex}, o || {})); }

      var plate = new T.Mesh(new T.BoxGeometry(N + 0.8, 0.5, N + 0.8), flatMat(0x232a3f)); plate.position.y = -0.45; plate.receiveShadow = true; scene.add(plate);
      var tiles = inst(new T.BoxGeometry(0.95, 0.4, 0.95), cells.length, false);
      var floorsTotal = cells.reduce(function (a, c) { return a + c.floors; }, 0);
      var blocks = inst(new T.BoxGeometry(0.8, 0.46, 0.8), Math.max(1, floorsTotal), true);
      var groundStuds = inst(new T.CylinderGeometry(0.13, 0.13, 0.1, 14), cells.length * 4, false);
      var built = cells.filter(function (c) { return c.floors; });
      var roofStuds = inst(new T.CylinderGeometry(0.13, 0.13, 0.1, 14), Math.max(1, built.length * 4), false);
      var treeCells = cells.filter(function (c) { return c.type === 'tree'; });
      var trunk = inst(new T.CylinderGeometry(0.07, 0.07, 0.28, 8), treeCells.length, true);
      var crown = inst(new T.ConeGeometry(0.34, 0.74, 10), treeCells.length, true);
      var newTrunk = inst(new T.CylinderGeometry(0.045, 0.045, 0.18, 7), spots.length, true);
      var newCrown = inst(new T.ConeGeometry(0.2, 0.46, 9), spots.length, true);
      var CORNERS = [[-1, -1], [1, -1], [-1, 1], [1, 1]];

      var outlines = [];
      [['c1', C1], ['c2', C2]].forEach(function (pair) {
        var key = pair[0], group = new T.Group(), mat = new T.MeshBasicMaterial({color: 0x232a3f, depthTest: false, transparent: true});
        cells.filter(function (c) { return c[key]; }).forEach(function (c) {
          [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(function (d) {
            if (cells.some(function (o) { return o[key] && o.x === c.x + d[0] && o.z === c.z + d[1]; })) return;
            var m = new T.Mesh(new T.BoxGeometry(d[0] ? 0.11 : 1.08, 0.07, d[0] ? 1.08 : 0.11), mat);
            m.position.set(c.x - off + d[0] * 0.5, 0.16, c.z - off + d[1] * 0.5); m.renderOrder = 5; group.add(m);
          });
        });
        scene.add(group); outlines.push({group: group, mat: mat});
      });
      var scanBar = new T.Mesh(new T.BoxGeometry(0.16, 2.6, N + 0.6), new T.MeshBasicMaterial({color: 0x35c6ff, transparent: true, opacity: 0.42})); scene.add(scanBar);

      /* a brick satellite with a soft scanning beam */
      var sat = new T.Group(), body = new T.Mesh(new T.BoxGeometry(1.1, 0.8, 0.8), flatMat(0xeef1f7)); sat.add(body);
      var band = new T.Mesh(new T.BoxGeometry(1.14, 0.2, 0.84), flatMat(0xd4a936)); sat.add(band);
      [-1, 1].forEach(function (side) {
        var arm = new T.Mesh(new T.BoxGeometry(0.1, 0.1, 0.5), flatMat(0xc9a24a)); arm.position.z = side * 0.62; sat.add(arm);
        var panel = new T.Mesh(new T.BoxGeometry(0.9, 0.08, 1.7), flatMat(0x2f6bff, {emissive: 0x0c2a80, emissiveIntensity: 0.35})); panel.position.z = side * 1.7; sat.add(panel);
        for (var k = -1; k <= 1; k++) { var line = new T.Mesh(new T.BoxGeometry(0.92, 0.1, 0.04), flatMat(0xdbe7ff)); line.position.z = side * 1.7 + k * 0.42; sat.add(line); }
      });
      var dish = new T.Mesh(new T.ConeGeometry(0.34, 0.26, 18, 1, true), flatMat(0xdfe4ef, {side: T.DoubleSide})); dish.position.y = -0.55; sat.add(dish);
      [[-0.28, -0.2], [0.28, -0.2], [-0.28, 0.2], [0.28, 0.2]].forEach(function (o) { var s = new T.Mesh(new T.CylinderGeometry(0.11, 0.11, 0.12, 12), flatMat(0xeef1f7)); s.position.set(o[0], 0.45, o[1]); sat.add(s); });
      scene.add(sat);
      var beam = new T.Mesh(new T.ConeGeometry(2.6, 1, 40, 1, true), new T.MeshBasicMaterial({color: 0x35c6ff, transparent: true, opacity: 0.17, side: T.DoubleSide, depthWrite: false})); scene.add(beam);
      var SAT_Y = 8.2; sat.scale.set(1.3, 1.3, 1.3);
      function satX() { return -N / 2 - 1 + S.sat * (N + 2); }

      function paint() {
        var gi = 0, bi = 0, ri = 0;
        cells.forEach(function (c, i) {
          var px = c.x - off, pz = c.z - off, topY = c.type === 'water' ? -0.1 : 0;
          place(tiles, i, px, topY - 0.2, pz);
          /* the ground under a lifted layer turns pale so the layer above reads clearly */
          var g = tone(c, NATURAL[c.type]);
          if (S.lift > 0 && (c.type === 'tree' || c.type === 'build')) g = mix(g, [214, 206, 188], S.lift);
          paintAt(tiles, i, g);
          CORNERS.forEach(function (o) { place(groundStuds, gi, px + o[0] * 0.23, topY + 0.05, pz + o[1] * 0.23, c.type === 'water' || c.type === 'road' || (c.floors && S.lift < 0.05) ? 0.001 : 1); paintAt(groundStuds, gi++, g); });
          if (c.floors) {
            var up = liftOf('build'), b = tone(c, NATURAL.build);
            if (S.lift > 0) b = mix(b, [214, 96, 72], S.lift * 0.75);
            for (var f = 0; f < c.floors; f++) { place(blocks, bi, px, 0.23 + f * 0.47 + up, pz); paintAt(blocks, bi++, b); }
            CORNERS.forEach(function (o) { place(roofStuds, ri, px + o[0] * 0.2, c.floors * 0.47 + 0.05 + up, pz + o[1] * 0.2); paintAt(roofStuds, ri++, b); });
          }
        });
        var treeTone = function (c) { return S.focus ? mix([46, 133, 72], DIM, 0.72) : [46, 133, 72]; };
        treeCells.forEach(function (c, i) { var px = c.x - off, pz = c.z - off, up = liftOf('tree'); place(trunk, i, px, 0.14 + up, pz); place(crown, i, px, 0.62 + up, pz); paintAt(trunk, i, [122, 84, 51]); paintAt(crown, i, treeTone(c)); });
        var n = S.step === 4 ? planted() : 0;
        spots.forEach(function (s, i) {
          var px = s.cell.x - off + s.dx, pz = s.cell.z - off + s.dz, k = i < n ? 1 : 0.001;
          place(newTrunk, i, px, 0.12, pz, k); place(newCrown, i, px, 0.4, pz, k); paintAt(newTrunk, i, [122, 84, 51]); paintAt(newCrown, i, [33, 173, 77]);
        });
        [tiles, blocks, groundStuds, roofStuds, trunk, crown, newTrunk, newCrown].forEach(function (m) { if (m.instanceColor) m.instanceColor.needsUpdate = true; m.instanceMatrix.needsUpdate = true; });
        outlines.forEach(function (o, i) { var v = S.rank * (S.step === 3 && i === 1 ? 0.25 : 1); o.group.visible = v > 0.02; o.mat.opacity = v; if (i === 0) o.mat.color.set(S.step === 4 && left() < 0.05 ? 0x237841 : 0x232a3f); });
        scanBar.visible = S.scan > 0.001 && S.scan < 0.999; scanBar.position.set(-N / 2 - 0.3 + S.scan * (N + 0.6), 1.2, 0);
        sat.visible = beam.visible = S.step === 0;
        if (S.step === 0) { var sx = satX(); sat.position.set(sx, SAT_Y, 0); beam.position.set(sx, (SAT_Y - 0.9) / 2, 0); beam.scale.set(1, SAT_Y - 0.9, 1); beam.material.opacity = (S.sat > 0.03 && S.sat < 0.97) ? 0.17 : 0.05; }
      }

      var az = Math.PI / 4, elev = 0.62;
      function camera() {
        var w = view.clientWidth, h = view.clientHeight; if (!w || !h) return;
        var asp = w / h, extra = S.step === 0 ? 0.25 : S.lift * 0.42;   /* zoom out for the satellite and the raised layers */
        var halfH = Math.max(N * (small ? 0.5 : 0.63), N * 0.75 / asp) * (1 + extra);
        cam.left = -halfH * asp; cam.right = halfH * asp; cam.top = halfH; cam.bottom = -halfH;
        var lift = (small ? 0.5 : N * 0.15) + (S.step === 0 ? 2.4 : 0) + S.lift * 2.1;
        cam.position.set(Math.sin(az) * Math.cos(elev) * 80, Math.sin(elev) * 80 + lift, Math.cos(az) * Math.cos(elev) * 80);
        cam.lookAt(0, lift, 0); cam.updateProjectionMatrix();
        var size = renderer.getSize(new T.Vector2()); if (size.x !== w || size.y !== h) renderer.setSize(w, h, false);
      }
      var v3 = new T.Vector3();
      function screen(px, py, pz) { v3.set(px, py, pz).project(cam); return [(v3.x + 1) / 2 * view.clientWidth, (1 - v3.y) / 2 * view.clientHeight]; }
      var drag = null, el = renderer.domElement;
      el.addEventListener('pointerdown', function (e) { drag = {x: e.clientX, az: az}; el.setPointerCapture(e.pointerId); });
      el.addEventListener('pointermove', function (e) { if (!drag) return; az = Math.max(Math.PI / 4 - 0.6, Math.min(Math.PI / 4 + 0.6, drag.az - (e.clientX - drag.x) * 0.005)); render(); });
      ['pointerup', 'pointercancel'].forEach(function (t) { el.addEventListener(t, function () { drag = null; }); });
      return {
        flat: false,
        draw: function () { camera(); paint(); renderer.render(scene, cam); },
        resize: function () { camera(); },
        cluster: function (c, y) { return screen(c.x - N / 2, y, c.z - N / 2); },
        satellite: function () { return screen(satX(), SAT_Y + 0.9, 0); },
        layer: function (kind) { return screen(-N / 2, (kind === 'tree' ? 5.0 : kind === 'build' ? 2.8 : 0.4), N / 2); }
      };
    }

    /* ---------------- flat view: used when WebGL or the 3D library is unavailable ---------------- */
    function build2d() {
      var cv = document.createElement('canvas'), ctx = cv.getContext('2d'); view.insertBefore(cv, view.firstChild); $('r3Flat').hidden = false;
      var s = 1, ox = 0, oy = 0;
      function resize() { var w = view.clientWidth, h = view.clientHeight; if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; } s = Math.min(w * 0.7, h * 0.6) / N; ox = (w - N * s) / 2; oy = (h - N * s) / 2 + (small ? 0 : 30); }
      function rgb(c) { return 'rgb(' + c.map(Math.round).join(',') + ')'; }
      function draw() {
        resize(); ctx.clearRect(0, 0, cv.width, cv.height);
        if (S.step === 1 && S.lift > 0.3) {            /* three small maps instead of three raised layers */
          var w = N * s * 0.46;
          [['tree', [46, 133, 72]], ['build', [214, 96, 72]], ['water', [62, 146, 214]]].forEach(function (k, j) {
            var bx = cv.width / 2 - 1.6 * w + j * 1.1 * w, by = oy + N * s * 0.25, u = w / N;
            cells.forEach(function (c) { ctx.fillStyle = c.type === k[0] ? rgb(k[1]) : '#e4dfd2'; ctx.fillRect(bx + c.x * u, by + c.z * u, u - 0.5, u - 0.5); });
          });
          return;
        }
        cells.forEach(function (c) { ctx.fillStyle = rgb(tone(c, c.type === 'tree' ? [70, 140, 80] : c.type === 'build' ? [190, 186, 176] : NATURAL[c.type])); ctx.fillRect(ox + c.x * s, oy + c.z * s, s - 1.5, s - 1.5); });
        if (S.step === 4) spots.slice(0, planted()).forEach(function (p) { ctx.fillStyle = '#1f9a46'; ctx.beginPath(); ctx.arc(ox + (p.cell.x + 0.5 + p.dx) * s, oy + (p.cell.z + 0.5 + p.dz) * s, s * 0.16, 0, 6.3); ctx.fill(); });
        if (S.rank > 0.02) [C1, C2].forEach(function (c, i) { ctx.strokeStyle = i === 0 && S.step === 4 && left() < 0.05 ? '#237841' : '#232a3f'; ctx.globalAlpha = S.rank; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(ox + c.x * s, oy + c.z * s, c.r * s, 0, 6.3); ctx.stroke(); ctx.globalAlpha = 1; });
        if (S.step === 0 && S.sat > 0.02 && S.sat < 0.98) { ctx.fillStyle = 'rgba(53,198,255,.35)'; ctx.fillRect(ox + S.sat * N * s - s, oy - 8, s * 2, N * s + 16); }
      }
      return {flat: true, draw: draw, resize: resize,
        cluster: function (c) { return [ox + c.x * s, oy + c.z * s]; },
        satellite: function () { return [ox + S.sat * N * s, oy - 4]; },
        layer: function (kind) { var j = kind === 'tree' ? 0 : kind === 'build' ? 1 : 2, w = N * s * 0.46; return [cv.width / 2 - 1.6 * w + j * 1.1 * w + w / 2, oy + N * s * 0.25 - 4]; }};
    }
    three = build3d() || build2d();

    /* ---------------- words and side panels ---------------- */
    var STEPS = [
      {name: 'Satellite', h: 'A satellite passes over.', see: 'It records how hot the ground and roofs are, along with the surface below.', guide: 0},
      {name: 'Layers', h: 'The city splits into layers.', see: 'Trees, buildings, then water and ground. The model reads many more layers than these three.', guide: 1},
      {name: 'Hotspots', h: 'Which blocks run hottest?', see: 'A scan crosses the city. Hot blocks turn red, then neighbouring hot blocks are grouped and ranked.', guide: 2},
      {name: 'Causes', h: 'Why is a hotspot hot?', see: 'Pick a cause in the panel to see which parts of the city it refers to.', guide: 3},
      {name: 'Cooling', h: 'Plant trees. Watch hotspot #1 cool.', see: 'Drag the slider. Trees fill the open ground in hotspot #1 and its colour falls toward its surroundings.', guide: 4}
    ];
    var N_STEPS = STEPS.length;
    function meter(label, v) { return '<div class="r3-meter"><div><span>' + label + '</span><b>' + v.toFixed(2) + '</b></div><i><em style="width:' + (v * 100) + '%"></em></i></div>'; }
    function fact(b, s) { return '<div><b>' + b + '</b><span>' + s + '</span></div>'; }
    function driverRows() {
      return DRIVERS.map(function (d) {
        var scale = 70 / 2.8, w = Math.abs(d[1]) * scale * 1.0, pos = d[1] >= 0;      /* zero sits at 30 % of the track */
        var bar = '<span class="t"><i style="' + (pos ? 'left:30%;background:var(--lego-red)' : 'right:70%;background:var(--lego-blue)') + ';width:' + Math.max(0.8, w * 1.1).toFixed(1) + '%"></i></span>';
        var inner = '<span>' + d[0] + '</span>' + bar + '<b>' + (pos ? '+' : '−') + Math.abs(d[1]).toFixed(2) + '</b>';
        return d[2] ? '<button type="button" class="r3-drv" data-focus="' + d[2] + '" aria-pressed="' + (S.focus === d[2]) + '">' + inner + '</button>' : '<div class="r3-drv">' + inner + '</div>';
      }).join('');
    }
    function panelHTML() {
      var p = $('r3Panel');
      if (S.step === 0) p.innerHTML = '<span class="r3-k">What goes in</span><div class="r3-facts">' + fact('50', 'Indian cities') + fact('40 km', 'square per city') + fact('30 m', 'per pixel') + fact('40', 'clearest scenes per city, at most') + '</div><div class="r3-src">Landsat 8 and 9, March to May, 2022 to 2025, clouds masked out. Surface temperature, not air temperature.</div>';
      else if (S.step === 1) {
        var tot = CHANNELS.reduce(function (a, c) { return a + c[1]; }, 0);
        p.innerHTML = '<span class="r3-k">' + tot + ' input channels per pixel</span><div class="r3-stack">' + CHANNELS.map(function (c) { return '<i style="width:' + (c[1] / tot * 100) + '%;background:' + c[2] + '"></i>'; }).join('') + '</div><ul class="r3-keys">' + CHANNELS.map(function (c) { return '<li><i style="background:' + c[2] + '"></i>' + c[0] + '<b>' + c[1] + '</b></li>'; }).join('') + '</ul><div class="r3-src">A land-cover class is also fed in as a learned code. A U-Net trained on 40 cities predicts how much hotter or cooler each pixel is than its city’s average.</div>';
      } else if (S.step === 2) p.innerHTML = '<span class="r3-k">How well hotspots match · Jaipur</span>' + meter('Recall: observed hotspots the model also finds', HOT.recall) + meter('Precision: flagged hotspots that are observed', HOT.precision) + '<div class="r3-src">Whole city, held out from training. Method: 600 m blocks, Gi* z of 2.58 or more, clusters at least 1 °C above their neighbours.</div>';
      else if (S.step === 3) {
        p.innerHTML = '<span class="r3-k">Delhi’s biggest hotspot, in °C</span><div id="r3Drv" style="margin-top:6px">' + driverRows() + '</div><div class="r3-src">A 2,556 ha cluster in Delhi, a <b>training city</b>. The six shares add up to the predicted gap of about +2.2 °C (observed +3.2 °C). Red adds heat, blue removes it. These show what the model relies on, not proven causes.</div>';
        $('r3Drv').addEventListener('click', function (e) {
          var b = e.target.closest('[data-focus]'); if (!b) return;
          stop(); S.focus = S.focus === b.dataset.focus ? null : b.dataset.focus; marks(); render();
        });
      } else {
        p.innerHTML = '<span class="r3-k">Jaipur’s strongest 600 m hotspot</span><label for="r3Dose" style="display:block;margin-top:10px;font-size:13px">Open ground planted: <b id="r3DoseV"></b></label><input type="range" id="r3Dose" min="0" max="' + COOL.dose + '" step="1"><div class="r3-big" id="r3Gap"></div><div class="r3-u" id="r3GapU"></div><div class="r3-split" role="img" aria-label="Observed gap split into the part the model explains and the part it does not"><i class="seen" id="r3Seen"></i><i class="gone" id="r3Gone"></i><i class="unk"></i></div><div class="r3-src">Jaipur is held out from training. The satellite saw this block ' + COOL.observed.toFixed(1) + ' °C hotter than its surroundings. The model explains ' + COOL.modelled.toFixed(1) + ' °C of that: red is what is left, green is what planting has removed, and ' + COOL.dose + ' % trees remove all of it. The striped ' + (COOL.observed - COOL.modelled).toFixed(1) + ' °C is not explained by its inputs, so planting is not shown to remove it.</div>';
        $('r3Dose').addEventListener('input', function () { stop(); S.dose = +this.value; panelValues(); render(); });
        panelValues();
      }
    }
    function marks() { var box = $('r3Drv'); if (box) Array.prototype.forEach.call(box.querySelectorAll('[data-focus]'), function (b) { b.setAttribute('aria-pressed', String(S.focus === b.dataset.focus)); }); }
    function panelValues() {
      if (S.step !== 4 || !$('r3Dose')) return;
      var gap = COOL.modelled * left();
      $('r3Dose').value = S.dose; $('r3DoseV').textContent = Math.round(S.dose) + ' %';
      $('r3Gap').textContent = gap.toFixed(1) + ' °C';
      $('r3GapU').textContent = gap < 0.05 ? 'modelled gap left: closed' : 'modelled gap left (straight-line estimate)';
      $('r3Seen').style.width = (gap / COOL.observed * 100) + '%'; $('r3Gone').style.width = ((COOL.modelled - gap) / COOL.observed * 100) + '%';
    }

    /* ---------------- labels and the dotted line to the panel ---------------- */
    var tags = [0, 1, 2].map(function () { var t = document.createElement('span'); $('r3Tags').appendChild(t); return t; });
    function tag(i, at, text, on) {
      var t = tags[i]; t.style.opacity = on ? 1 : 0; if (!on) return;
      t.textContent = text;
      var w = t.offsetWidth, x = Math.max(w / 2 + 6, Math.min(view.clientWidth - w / 2 - 6, at[0]));
      t.style.transform = 'translate(' + x.toFixed(1) + 'px,' + at[1].toFixed(1) + 'px) translate(-50%,-100%)';
    }
    function overlay() {
      var anchor = null, ranked = S.rank > 0.5;
      tags.forEach(function (t) { t.style.opacity = 0; });
      if (S.step === 0) { var sp = three.satellite(); tag(0, sp, 'Landsat 8 / 9', S.sat > 0.04 && S.sat < 0.96); anchor = S.sat >= 0.04 && S.sat <= 0.96 ? sp : three.cluster(C1, 0.4); }
      else if (S.step === 1) { var on = S.lift > 0.75; var lt = three.layer('tree'); tag(0, small ? [lt[0], lt[1] - 14] : lt, 'Vegetation', on); tag(1, three.layer('build'), 'Buildings', on); tag(2, three.layer('water'), 'Water and ground', on); anchor = null; }
      else if (S.step === 2) { tag(0, three.cluster(C1, 2.3), '#1 hottest', ranked); tag(1, three.cluster(C2, 1.9), '#2', ranked); anchor = ranked ? three.cluster(C1, 0.4) : null; }
      else if (S.step === 3) {
        var words = {veg: 'Open ground: too few trees', built: 'Buildings in this hotspot', water: 'Water lowers the heat'};
        var at = S.focus === 'water' ? three.cluster({x: N * 0.2, z: N * 0.45}, 1.2) : three.cluster(C1, 2.3);
        tag(0, at, S.focus ? words[S.focus] : '#1 hottest', true); anchor = S.focus === 'water' ? three.cluster({x: N * 0.2, z: N * 0.45}, 0.2) : three.cluster(C1, 0.4);
      } else { tag(0, three.cluster(C1, 2.3), left() < 0.05 ? '#1 · gap closed' : '#1 · planting here', true); tag(1, three.cluster(C2, 1.9), '#2 · not treated', true); anchor = three.cluster(C1, 0.4); }
      var lead = $('r3Leader'), panel = $('r3Panel');
      if (small || !anchor) { lead.style.opacity = 0; return; }
      var vr = view.getBoundingClientRect(), pr = panel.getBoundingClientRect();
      var x2 = pr.left - vr.left, y2 = pr.top - vr.top + 64, mx = (anchor[0] + x2) / 2;
      $('r3Path').setAttribute('d', 'M' + anchor[0] + ' ' + anchor[1] + ' C ' + mx + ' ' + (anchor[1] - 10) + ', ' + mx + ' ' + y2 + ', ' + x2 + ' ' + y2);
      $('r3Dot').setAttribute('cx', anchor[0]); $('r3Dot').setAttribute('cy', anchor[1]); lead.style.opacity = 1;
    }
    function render() { three.draw(); overlay(); }

    /* ---------------- animation ---------------- */
    var raf = 0;
    function stop() { if (raf) cancelAnimationFrame(raf); raf = 0; }
    function run(ms, fn) {
      stop(); if (reduce) { fn(1); panelValues(); render(); return; }
      var t0 = performance.now();
      (function tick(now) { var p = Math.max(0, Math.min(1, (now - t0) / ms)); fn(p); panelValues(); render(); raf = p < 1 ? requestAnimationFrame(tick) : 0; })(t0);
    }
    function seg(p, a, b) { return Math.max(0, Math.min(1, (p - a) / (b - a))); }
    function ease(p) { return p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2; }
    /* where each step starts */
    function setStart(step) {
      S.sat = 0; S.lift = 0; S.dose = 0; S.focus = null;
      var found = step >= 3; S.scan = found ? 1 : 0; S.heat = found ? 1 : 0; S.rank = found ? 1 : 0;
    }
    function play() {
      var step = S.step; setStart(step); marks();
      if (step === 0) run(5200, function (p) { S.sat = ease(seg(p, 0.02, 0.98)); });
      else if (step === 1) run(2600, function (p) { S.lift = ease(seg(p, 0.1, 0.9)); });
      else if (step === 2) run(4600, function (p) { S.scan = seg(p, 0.04, 0.62); S.heat = p > 0.04 ? 1 : 0; S.rank = seg(p, 0.66, 0.9); });
      else if (step === 3) run(5400, function (p) { var f = p < 0.1 ? null : p < 0.4 ? 'veg' : p < 0.7 ? 'built' : p < 0.999 ? 'water' : 'veg'; if (S.focus !== f) { S.focus = f; marks(); } });
      else run(4200, function (p) { S.dose = COOL.dose * ease(p); });
    }
    function reset() { stop(); setStart(S.step); marks(); panelValues(); render(); }

    var guide = $('r3Guide'), IMGS = window.STORY_IMGS || [];
    /* head of the scientist in each picture: image size, then centre and box size in picture pixels */
    var HEADS = [[1024, 572, 213, 165, 190], [1024, 572, 225, 168, 190], [510, 559, 140, 235, 165], [510, 559, 132, 232, 165], [1024, 572, 222, 170, 190]];
    function setGuide(i) {
      var h = HEADS[i];
      if (!GUIDE || !IMGS[i] || !h) { guide.style.display = 'none'; return; }
      var size = guide.offsetWidth - 4, k = size / h[4];
      guide.style.backgroundImage = 'url(' + IMGS[i] + ')';
      guide.style.backgroundSize = (h[0] * k) + 'px ' + (h[1] * k) + 'px';
      guide.style.backgroundPosition = (-(h[2] - h[4] / 2) * k) + 'px ' + (-(h[3] - h[4] / 2) * k) + 'px';
    }

    var dots = $('r3Dots');
    dots.innerHTML = STEPS.map(function (s, i) { return '<button type="button" data-i="' + i + '" aria-label="Step ' + (i + 1) + ': ' + s.name + '" title="' + s.name + '"></button>'; }).join('');
    function go(step, autoplay) {
      stop(); S.step = step; setStart(step);
      $('r3Title').textContent = STEPS[step].h; $('r3See').textContent = STEPS[step].see;
      $('r3Count').textContent = '0' + (step + 1) + '/0' + N_STEPS + ' ' + STEPS[step].name;
      $('r3Back').disabled = step === 0;
      $('r3Next').innerHTML = step === N_STEPS - 1 ? 'Start over' : 'Next &#8250;';
      Array.prototype.forEach.call(dots.children, function (d, i) { d.classList.toggle('on', i < step); if (i === step) d.setAttribute('aria-current', 'step'); else d.removeAttribute('aria-current'); });
      $('r3Ramp').style.display = step >= 2 ? '' : 'none';
      setGuide(STEPS[step].guide); panelHTML(); $('r3Panel').scrollTop = 0; render();
      if (autoplay && step < 4) play();                     /* the cooling step waits for the reader */
    }
    dots.addEventListener('click', function (e) { var b = e.target.closest('button'); if (b) go(+b.dataset.i, true); });
    $('r3Next').addEventListener('click', function () { go((S.step + 1) % N_STEPS, true); });
    $('r3Back').addEventListener('click', function () { if (S.step > 0) go(S.step - 1, true); });
    $('r3Play').addEventListener('click', play);
    $('r3Replay').addEventListener('click', reset);
    function fit() { small = isSmall(); three.resize(); setGuide(STEPS[S.step].guide); render(); }
    window.addEventListener('resize', fit);
    if (window.ResizeObserver) new ResizeObserver(function () { render(); }).observe(view);

    go(0, false);
    var started = false;
    function first() { if (!started) { started = true; if (S.step === 0 && !raf) play(); } }
    if (window.IntersectionObserver) new IntersectionObserver(function (en, ob) { if (en[0].isIntersecting) { ob.disconnect(); first(); } }, {threshold: 0.35}).observe(stage); else first();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(fit);
    window.__r3 = {state: S, spots: spots, planted: planted, flat: three.flat, steps: N_STEPS};
  } catch (e) { console.error('replay', e); }
})();
