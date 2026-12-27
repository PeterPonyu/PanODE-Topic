/* The drawing of PanODE-Topic: a cell is a mixture of topics, a topic is a list of gene weights.
   The shares of the cell are its place in a triangle: the three distances to the sides always add up to the height.
   The expected profile of the genes is the sum of the topic profiles, each multiplied by its share (theta times beta in the code).
   Three topics and sixteen genes are made up for this page. */
(() => {
  const box = document.getElementById('drawing'), tri = box?.querySelector('.triangle'), bars = box?.querySelector('.profiles'); if (!tri) return;
  const NS = 'http://www.w3.org/2000/svg', make = (tag, to, a = {}) => { const e = document.createElementNS(NS, tag); set(e, a); to.append(e); return e; }, set = (e, a) => { for (const k in a) e.setAttribute(k, a[k]); };
  const still = matchMedia('(prefers-reduced-motion: reduce)'), clamp = (v, a, b) => Math.min(b, Math.max(a, v)), soft = (l) => { const e = l.map(Math.exp), s = e.reduce((a, b) => a + b); return e.map((v) => v / s); };
  // gene weights of the topics before the softmax
  const beta = [[2.2, 1.7, 2.5, 1.3, .9, .1, -1, -1.5, -1.2, -1.6, -1, -1.4, -1.1, -1.5, -.6, .5], [-1.4, -1, -1.5, -.4, 1.1, 2.1, 1.5, 2.4, 1.8, 1.2, .4, -1.1, -1.5, -1, -1.3, -1.1], [-1.2, -1.6, -1.1, -1.4, -1, -1.3, -.3, -1.2, .2, .7, 1.7, 2.3, 1.4, 2.6, 1.9, 1.2]].map(soft);
  const G = 16, names = ['topic 1', 'topic 2', 'topic 3'];
  let theta = [.56, .31, .13], corner, S, H, frame;

  function random(a) { return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  // other cells: draws from the prior, a logistic normal in place of a Dirichlet with concentration 1 (variance 2/3 for three topics)
  const r = random(11), normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.2832 * r()), others = Array.from({ length: 130 }, () => soft([0, 1, 2].map(() => Math.sqrt(2 / 3) * normal())));
  const at = (q) => [0, 1].map((d) => q[0] * corner[0][d] + q[1] * corner[1][d] + q[2] * corner[2][d]);
  const mix = (q) => `color-mix(in oklab, color-mix(in oklab, var(--t1) ${(100 * q[0] / (q[0] + q[1] + 1e-9)).toFixed(1)}%, var(--t2)) ${(100 * (q[0] + q[1])).toFixed(1)}%, var(--t3))`;
  const share = (q) => { const p = q.map((v) => Math.round(100 * v)), m = p.indexOf(Math.max(...p)); p[m] += 100 - p[0] - p[1] - p[2]; return p; };

  // ---- the triangle
  let cells, legs, hand, field;
  function frameTriangle() {
    tri.replaceChildren(); const w = tri.clientWidth, pad = 26; S = Math.min(w - 2 * pad, (tri.clientHeight - 66) / .866); H = S * .866; const cx = w / 2, top = 34;
    corner = [[cx, top], [cx - S / 2, top + H], [cx + S / 2, top + H]]; set(tri, { viewBox: `0 0 ${w} ${tri.clientHeight}` });
    field = make('path', tri, { class: 'area', d: `M${corner.map((c) => c.join(' ')).join('L')}Z` });
    const tint = make('g', tri, { class: 'tint' }), m = 14;            // every place in the colour of its mixture
    for (let i = 0; i < m; i++) for (let j = 0; j < m - i; j++) for (const up of [1, 0]) {
      if (!up && j === m - i - 1) continue; const v = up ? [[i, j], [i + 1, j], [i, j + 1]] : [[i + 1, j], [i + 1, j + 1], [i, j + 1]], q = v.map(([a, b]) => [a / m, 1 - (a + b) / m, b / m]);
      make('path', tint, { d: `M${q.map((x) => at(x).map((c) => c.toFixed(1)).join(' ')).join('L')}Z`, style: `fill:${mix([0, 1, 2].map((k) => (q[0][k] + q[1][k] + q[2][k]) / 3))}` });
    }
    let d = ''; for (const s of [.25, .5, .75]) for (let k = 0; k < 3; k++) { const a = [0, 0, 0], b = [0, 0, 0]; a[k] = b[k] = s; a[(k + 1) % 3] = 1 - s; b[(k + 2) % 3] = 1 - s; d += `M${at(a).join(' ')}L${at(b).join(' ')}`; } make('path', tri, { class: 'lines', d });
    cells = make('g', tri, { class: 'others' }); for (const q of others) { const [x, y] = at(q); make('circle', cells, { cx: x.toFixed(1), cy: y.toFixed(1), r: 4.4, style: `fill:${mix(q)}` }); }
    names.forEach((n, k) => { const t = make('text', tri, { class: 'corner t' + (k + 1), x: k ? (k === 1 ? corner[1][0] - 6 : corner[2][0] + 6) : cx, y: k ? top + H + 25 : top - 13, 'text-anchor': k ? (k === 1 ? 'start' : 'end') : 'middle' }); t.textContent = n; });
    legs = [0, 1, 2].map((k) => make('line', tri, { class: 'leg t' + (k + 1) }));
    hand = make('g', tri, { class: 'hand', tabindex: 0, role: 'slider', 'aria-label': 'The mixture of the cell. Arrow keys move the cell in the triangle.', 'aria-valuemin': 0, 'aria-valuemax': 100 });
    make('circle', hand, { r: 24, class: 'reach' }); make('circle', hand, { r: 16, class: 'ring' }); make('circle', hand, { r: 10.5, class: 'core' });
  }
  // ---- the profiles: one row per topic, and the sum
  let rows, stack, labels, geneW, L, base, scale;
  function frameProfiles() {
    bars.replaceChildren(); const w = bars.clientWidth, h = bars.clientHeight; set(bars, { viewBox: `0 0 ${w} ${h}` }); L = w > 460 ? 108 : 88; geneW = (w - L) / G; const row = h * .222, last = h - 24, peak = Math.max(...beta.flat());
    scale = [(row - 18) / peak, (last - 3 * row - 16) / peak]; base = [row, 2 * row, 3 * row, last]; rows = []; labels = [];
    for (let k = 0; k < 3; k++) {
      const g = make('g', bars, { class: 't' + (k + 1) }); make('path', g, { class: 'floor', d: `M${L} ${base[k]}H${w}` });
      const t = make('text', g, { x: 0, y: base[k] - 23, class: 'big' }), n = make('text', g, { x: 0, y: base[k] - 4 }); n.textContent = names[k]; labels.push(t);
      rows.push(beta[k].map((b, i) => { const x = L + i * geneW + geneW * .12, wide = geneW * .76, y = b * scale[0]; make('rect', g, { class: 'all', x, width: wide, y: base[k] - y, height: y }); return make('rect', g, { class: 'part', x, width: wide }); }));
    }
    const g = make('g', bars); make('path', g, { class: 'floor', d: `M${L} ${last}H${w}` }); make('text', g, { x: 0, y: last - 23, class: 'big' }).textContent = '100 %'; make('text', g, { x: 0, y: last - 4 }).textContent = 'this cell';
    stack = beta[0].map((_, i) => [0, 1, 2].map((k) => make('rect', g, { class: 'part t' + (k + 1), x: L + i * geneW + geneW * .12, width: geneW * .76 })));
    for (let i = 0; i < G; i += w > 460 ? 1 : 3) make('text', g, { x: L + (i + .5) * geneW, y: h - 5, 'text-anchor': 'middle', class: 'tick' }).textContent = i + 1; make('text', g, { x: 0, y: h - 5, class: 'tick' }).textContent = 'gene';
  }
  function draw() {
    const [x, y] = at(theta), p = share(theta), foot = [[x, corner[1][1]], null, null];
    // the foot of the perpendicular on the side opposite to each corner; its length is the share times the height
    const down = (k) => { const a = corner[(k + 1) % 3], b = corner[(k + 2) % 3], ux = (b[0] - a[0]) / S, uy = (b[1] - a[1]) / S, s = (x - a[0]) * ux + (y - a[1]) * uy; return [a[0] + s * ux, a[1] + s * uy]; }; foot[1] = down(1); foot[2] = down(2);
    legs.forEach((l, k) => set(l, { x1: x, y1: y, x2: foot[k][0], y2: foot[k][1] }));
    set(hand, { transform: `translate(${x.toFixed(2)} ${y.toFixed(2)})`, 'aria-valuenow': p[0], 'aria-valuetext': names.map((n, k) => `${n}: ${p[k]} %`).join(', ') }); hand.lastChild.style.fill = mix(theta);
    labels.forEach((t, k) => { t.textContent = p[k] + ' %'; });
    rows.forEach((row, k) => row.forEach((e, i) => { const h = theta[k] * beta[k][i] * scale[0]; set(e, { y: (base[k] - h).toFixed(2), height: h.toFixed(2) }); }));
    stack.forEach((s, i) => { let y0 = base[3]; for (const k of [2, 1, 0]) { const h = theta[k] * beta[k][i] * scale[1]; y0 -= h; set(s[k], { y: y0.toFixed(2), height: h.toFixed(2) }); } });
  }

  // ---- moving the cell
  const inside = (q) => { q = q.map((v) => Math.max(.004, v)); const s = q[0] + q[1] + q[2]; return q.map((v) => v / s); };
  function from(e) {
    const b = tri.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top, q0 = (corner[1][1] - py) / H, q2 = (px - corner[1][0]) / S - q0 / 2; let q = [q0, 1 - q0 - q2, q2];
    if (Math.min(...q) < 0) {                                         // outside: the nearest place on the border
      let best, near = 1e9; for (let k = 0; k < 3; k++) { const a = corner[k], c = corner[(k + 1) % 3], t = clamp(((px - a[0]) * (c[0] - a[0]) + (py - a[1]) * (c[1] - a[1])) / (S * S), 0, 1), d = Math.hypot(px - a[0] - t * (c[0] - a[0]), py - a[1] - t * (c[1] - a[1])); if (d < near) { near = d; best = [0, 0, 0]; best[k] = 1 - t; best[(k + 1) % 3] = t; } } q = best;
    }
    return inside(q);
  }
  function glide(to) {
    cancelAnimationFrame(frame); const a = theta, t0 = performance.now(); if (still.matches) { theta = to; return draw(); }
    const tick = (t) => { const s = clamp((t - t0) / 420, 0, 1), e = 1 - (1 - s) ** 3; theta = a.map((v, k) => v + (to[k] - v) * e); draw(); if (s < 1) frame = requestAnimationFrame(tick); }; frame = requestAnimationFrame(tick);
  }
  let held = false, finger = false;                                   // a finger beside the cell scrolls the page, a tap brings the cell there
  tri.addEventListener('touchstart', (e) => { if (e.target.closest('.hand')) e.preventDefault(); }, { passive: false });
  tri.addEventListener('click', (e) => { if (finger && e.target.closest('.area')) glide(from(e)); });
  tri.addEventListener('pointerdown', (e) => { finger = e.pointerType === 'touch'; if (!e.target.closest(finger ? '.hand' : '.area,.hand')) return; held = true; tri.classList.add('by-hand'); tri.setPointerCapture(e.pointerId); cancelAnimationFrame(frame); if (e.target.closest('.hand')) { theta = from(e); draw(); } else glide(from(e)); hand.focus({ preventScroll: true }); e.preventDefault(); });
  tri.addEventListener('pointermove', (e) => { if (!held) return; cancelAnimationFrame(frame); theta = from(e); draw(); });
  for (const n of ['pointerup', 'pointercancel']) tri.addEventListener(n, () => { held = false; });
  tri.addEventListener('keydown', () => tri.classList.remove('by-hand')); tri.addEventListener('focusout', () => tri.classList.remove('by-hand'));
  tri.addEventListener('keydown', (e) => {
    const s = e.shiftKey ? .1 : .03, d = { ArrowUp: [s, -s / 2, -s / 2], ArrowDown: [-s, s / 2, s / 2], ArrowLeft: [0, s, -s], ArrowRight: [0, -s, s], Home: null, End: null }[e.key]; if (!d) return;
    e.preventDefault(); theta = inside(theta.map((v, k) => v + d[k])); draw();
  });
  box.addEventListener('click', (e) => { const b = e.target.closest('[data-mix]'); if (b) glide(inside(b.dataset.mix.split(' ').map(Number))); });
  let was = ''; const size = () => { const now = tri.clientWidth + ' ' + bars.clientWidth; if (now === was || !tri.clientWidth) return; was = now; frameTriangle(); frameProfiles(); draw(); };
  size(); new ResizeObserver(size).observe(box);
})();
