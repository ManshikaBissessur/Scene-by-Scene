// Video demos: scene boundaries from Test-Human, MovieNet-SSeg and SbS drawn on the
// clip as it plays. Ported from the paper's supplementary scene_examples.html.
//
// Usage: <div class="ex-grid" data-examples="marigold,pianist"></div>  (omit the
// attribute value to show every example). Data: static/data/scene_examples.json.

(() => {
  const SETS = [["Reconciled", "Test-Human"], ["MovieNet", "MovieNet-SSeg"], ["EndScene", "SbS"]];
  const FLAG = {gt: "new scene", match: "new scene ✓", neutral: "not scored", fp: "extra boundary",
    fn: "missed boundary", amb: "annotators disagree"};
  const FLASH = 1.4;   // seconds a flag stays up after its cut

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  function card(d) {
    const T0 = d.shots[0][1], T1 = d.shots[d.shots.length - 1][2];
    const byIdx = new Map(d.shots.map(s => [s[0], s]));
    const cutT = b => byIdx.has(b + 1) ? byIdx.get(b + 1)[1] : byIdx.get(b)[2];   // cut after shot b
    const pct = t => (100 * (t - T0) / (T1 - T0)) + "%";

    // per set: its cuts (time, status) incl. missed ground-truth cuts
    const events = {};
    for (const [k] of SETS) {
      const s = d.sets[k];
      events[k] = s.b.map(([b, st]) => ({t: cutT(b), st, real: true}))
        .concat((s.missed || []).map(g => ({t: cutT(g), st: "fn", real: false})))
        // a -1 shot = annotators split on a boundary after it: the scene count becomes a range there
        .concat((s.ambig || []).map(a => ({t: cutT(a), st: "amb", real: false, amb: true})))
        .sort((a, b) => a.t - b.t);
    }

    const c = el("article", "ex-card");
    c.id = "ex-" + d.id;
    const meta = el("div", "meta");
    meta.append(el("h3", null, d.title),
      el("span", "sub", `shots ${d.shots[0][0]}–${d.shots[d.shots.length - 1][0]}`));

    const frame = el("div", "frame");
    const video = document.createElement("video");
    Object.assign(video, {src: d.clip, poster: d.poster, controls: true, preload: "none", playsInline: true});
    video.setAttribute("aria-label", `${d.title}: clip with scene boundaries`);
    const ov = el("div", "ov");
    const rowsOv = {};
    for (const [k, name] of SETS) {
      const r = el("div", "r"), sc = el("span", "sc"), flag = el("span", "flag");
      r.append(el("span", "n", name), sc, flag);
      ov.append(r);
      rowsOv[k] = {sc, flag};
    }
    const slugov = el("div", "slugov");
    const fs = el("button", "fs", "⛶");
    fs.title = "Full screen (keeps the labels)";
    fs.setAttribute("aria-label", fs.title);
    fs.addEventListener("click", () => document.fullscreenElement ? document.exitFullscreen() : frame.requestFullscreen());
    frame.append(video, ov, slugov, fs);

    const strip = el("div", "strip");
    // bands = Test-Human scenes on every row, so all rows share band edges; each set's
    // own boundaries are the ticks (a correct tick one shot off sits next to an edge)
    const bs = events.Reconciled.map(e => e.t);
    for (const [k, name] of SETS) {
      const tr = el("div", "track"), s = d.sets[k];
      let start = T0, alt = false;
      for (const t of bs.concat([T1])) {
        if (alt) { const b = el("div", "band"); b.style.left = pct(start); b.style.width = `calc(${pct(t)} - ${pct(start)})`; tr.append(b); }
        alt = !alt; start = t;
      }
      for (const a of s.ambig || []) {
        const b = el("div", "amb"), [, l, r] = byIdx.get(a);
        b.style.left = pct(l); b.style.width = `calc(${pct(r)} - ${pct(l)})`; b.title = `shot ${a}: annotators disagree`; tr.append(b);
      }
      for (const e of events[k]) {
        const t = el("div", "tick " + e.st); t.style.left = pct(e.t); t.title = FLAG[e.st]; tr.append(t);
      }
      const row = el("div", "row"); row.append(el("div", "lab", name), tr); strip.append(row);
    }
    const ph = el("div", "ph"); strip.append(ph);

    function render(t) {
      for (const [k] of SETS) {
        const ev = events[k];
        const n = 1 + ev.filter(e => e.real && e.t <= t + 1e-3).length;
        const m = n + ev.filter(e => e.amb && e.t <= t + 1e-3).length;
        rowsOv[k].sc.textContent = m > n ? `scene ${n}–${m}` : `scene ${n}`;
        const last = ev.filter(e => e.t <= t + 1e-3 && t - e.t < FLASH).pop();
        const f = rowsOv[k].flag;
        f.className = "flag" + (last ? " on " + last.st : "");
        f.textContent = last ? FLAG[last.st] : "";
      }
      const shot = d.shots.find(s => t >= s[1] && t < s[2]) || d.shots[d.shots.length - 1];
      const sl = d.slugs.find(s => shot[0] >= s.a && shot[0] <= s.b);
      slugov.replaceChildren();
      if (sl && sl.line) slugov.append(sl.line, el("small", null, sl.new ? "screenplay: new scene" : "screenplay: same scene continues"));
      slugov.style.visibility = slugov.childNodes.length ? "visible" : "hidden";
      const tr = strip.querySelector(".track"), sr = strip.getBoundingClientRect(), r = tr.getBoundingClientRect();
      const f = Math.min(Math.max((t - T0) / (T1 - T0), 0), 1);
      ph.style.left = (r.left - sr.left + f * r.width - 1) + "px";
    }
    let raf = 0;
    const loop = () => { render(video.currentTime); raf = video.paused ? 0 : requestAnimationFrame(loop); };
    video.addEventListener("play", () => { if (!raf) raf = requestAnimationFrame(loop); });
    for (const ev of ["seeked", "timeupdate", "loadedmetadata"]) video.addEventListener(ev, () => { if (!raf) render(video.currentTime); });
    new ResizeObserver(() => render(video.currentTime)).observe(strip);

    let drag = false;
    const seek = ev => {
      const r = strip.querySelector(".track").getBoundingClientRect();
      const t = T0 + Math.min(Math.max((ev.clientX - r.left) / r.width, 0), 1) * (T1 - T0);
      if (video.readyState === 0) video.preload = "auto";
      video.currentTime = Math.min(t, T1 - 0.05);
      render(t);
    };
    strip.addEventListener("pointerdown", ev => { drag = true; strip.setPointerCapture(ev.pointerId); seek(ev); });
    strip.addEventListener("pointermove", ev => { if (drag) seek(ev); });
    strip.addEventListener("pointerup", () => { drag = false; });

    c.append(meta, frame, strip);
    if (d.note) c.append(el("p", "note", d.note));
    requestAnimationFrame(() => render(T0));
    return c;
  }

  const grids = document.querySelectorAll("[data-examples]");
  if (grids.length) {
    fetch("static/data/scene_examples.json").then(r => r.json()).then(data => {
      const byId = new Map(data.map(d => [d.id, d]));
      grids.forEach(g => {
        const ids = g.dataset.examples ? g.dataset.examples.split(",").map(s => s.trim()) : data.map(d => d.id);
        ids.forEach(id => byId.has(id) && g.append(card(byId.get(id))));
      });
      if (location.hash) document.querySelector(location.hash)?.scrollIntoView();
    });
  }
  // only one clip plays at a time
  document.addEventListener("play", ev => {
    document.querySelectorAll("video").forEach(v => { if (v !== ev.target) v.pause(); });
  }, true);
  const box = document.getElementById("slugs");
  if (box) {
    const sync = () => document.body.classList.toggle("show-slugs", box.checked);
    box.addEventListener("change", sync);
    sync();
  }
})();
