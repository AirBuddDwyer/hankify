/* Song Studio: replace the vocals of a song with an RVC voice, stage by stage. Loaded by index.html; uses its
   helpers ($, el, button, api, send, toast, fmt). Server side: webui/studio_api.py + studio/project.py. */
(() => {
  const root = $("studio");
  const STAGES = ["ingest", "separate", "stems", "split", "cleanup", "convert", "mix", "master"];
  const STAGE_LABEL = { ingest: "Import", separate: "Separate vocals", stems: "Split instruments", split: "Lead and backing",
    cleanup: "Clean up the lead", convert: "Convert the voice", mix: "Mix", master: "Master" };
  const TRACK_LABEL = { original: "Original song", final: "Final master", instrumental: "Instrumental", drums: "Drums", bass: "Bass",
    other: "Other", guitar: "Guitar", piano: "Piano", lead: "New lead", lead_fx: "Lead effects", backing: "Backing vocals",
    original_lead: "Original lead", original_reverb: "Removed ambience", cmp_vocals: "Imported vocals",
    cmp_instrumental: "Imported instrumental", cmp_drums: "Imported drums", cmp_bass: "Imported bass", cmp_other: "Imported other" };
  const TRACK_NOTE = { lead: "converted, processed", lead_fx: "reverb and delay", original_lead: "for comparison",
    original_reverb: "what cleanup took out", backing: "harmonies and doubles" };
  const DEFAULT_OFF = new Set(["original_lead", "original_reverb", "cmp_vocals", "cmp_instrumental", "cmp_drums", "cmp_bass", "cmp_other"]);
  // which stage a setting change makes out of date
  const AFFECTS = { preset: "separate", overrides: "separate", mode: "stems", stems_model: "stems", voice: "convert", pitch: "convert",
    index_rate: "convert", protect: "convert", rms_mix_rate: "convert", f0_method: "convert", backing: "convert",
    dereverb_model: "cleanup", debleed_model: "cleanup", denoise_model: "cleanup", vocal_fx: "mix", mixer: "mix", master: "master" };
  const OVERRIDE_AFFECTS = { vocal_models: "separate", ensemble: "separate", overlap: "separate", precision: "separate",
    split_backing: "split", karaoke_models: "split", dereverb: "cleanup", debleed: "cleanup", denoise: "cleanup", rvc_fp32: "convert", stems_overlap: "stems" };

  const S = { visible: false, view: "list", pid: null, p: null, list: [], sys: null, models: [], voices: [], presets: {}, notes: {},
    timer: null, tick: 0, pollSeq: 0, staleFrom: null, built: null, settingsSig: "", voicesSig: "", unavail: null, uploads: new Map() };
  const P = { ctx: null, bufs: new Map(), loading: new Map(), gains: new Map(), srcs: [], t0: 0, off: 0, playing: false,
    mode: "mix", dur: 0, solo: new Set(), raf: 0, peaks: new Map(), wave: null, scrub: null, playGen: 0, ro: null };

  window.Studio = { show, hide, upload };
  const box = (tag, cls, ...kids) => { const e = el(tag, cls); e.append(...kids.filter(k => k != null && k !== "")); return e; };

  /* ---------------------------------------------------------------- data */
  async function loadState() {
    const d = await api("/api/studio/state");
    S.list = d.projects; S.sys = d.system; S.voices = d.voices; S.models = d.models; S.presets = d.presets; S.notes = d.preset_notes;
  }
  async function loadProject(pid) {
    const p = await api(`/api/studio/projects/${pid}`);
    if (S.view !== "project" || S.pid !== pid) return false;
    const first = !S.p || S.p.id !== p.id;
    if (!first && mixTimer && S.p && S.p.settings && S.p.settings.mixer) {
      p.settings.mixer = S.p.settings.mixer;         // keep unsent local mixer moves during debounce
    }
    S.p = p;
    S.staleFrom = p.stale_from || null;            // the server keeps track of what is out of date
    if (first) { S.built = null; S.settingsSig = ""; rememberTemplate(); }
    return true;
  }
  function show() {
    const wasVisible = S.visible;
    S.visible = true;
    S.unavail = null;
    const m = location.hash.match(/^#studio\/([0-9a-f]{12})/);
    const hashPid = m ? m[1] : null;
    if (hashPid && (S.view !== "project" || S.pid !== hashPid)) { S.view = "project"; S.pid = hashPid; }
    else if (!hashPid && S.view !== "project") S.view = "list";
    if (!wasVisible) poll(true);
  }
  function hide() { S.visible = false; clearTimeout(S.timer); P.playGen++; pause(); }
  function drawUnavailable(msg) {
    S.built = "unavail";
    const card = el("div", "panel");
    card.append(el("h3", "", "Song Studio isn't set up yet"),
      el("p", "note", msg),
      el("p", "note", "Run ./studio/install.sh in the Hankify folder, then restart Hankify Web to enable the Studio tab."));
    root.replaceChildren(card);
  }
  async function poll(now) {
    clearTimeout(S.timer);
    if (!S.visible) return;
    const seq = ++S.pollSeq, view = S.view, pid = S.pid;
    try {
      if (view === "list" || !S.list.length || S.tick % 4 === 0) await loadState();
      if (seq !== S.pollSeq || !S.visible || S.view !== view || S.pid !== pid) return;
      if (view === "project") {
        if (!(await loadProject(pid))) return;
      } else if (S.tick % 2 === 0) {
        S.sys = await api("/api/studio/system");
      }
      if (seq !== S.pollSeq || !S.visible || S.view !== view || S.pid !== pid) return;
      S.unavail = null;
      draw();
    } catch (e) {
      if (seq !== S.pollSeq || !S.visible) return;
      if (/isn't installed|not installed|disabled in the config|unavailable/i.test(e.message || "")) {
        S.unavail = e.message;
        drawUnavailable(e.message);
        return;
      }
      if (S.view === "project" && /no such project/.test(e.message)) { openList(); toast("That project is gone.", true); return; }
    }
    S.tick++;
    const busy = S.p && S.p.running;
    S.timer = setTimeout(() => poll(), busy ? 1200 : 3000);
  }
  async function saveSettings(change, affects) {
    if (!S.p || !S.pid) return;
    const pid = S.pid;
    setTimeout(rememberTemplate, 0);
    if (affects) markStale(affects);
    try {
      const updated = await api(`/api/studio/projects/${pid}/settings`,
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(change) });
      if (S.pid !== pid || !S.p) return;
      S.p = Object.assign(S.p, updated);
      S.staleFrom = S.p.stale_from || null;
    } catch (e) { toast(e.message, true); }
    if (S.pid === pid && S.p) drawProject();
  }
  function markStale(stage) {
    const st = S.p.stages[stage];
    if (!st || st.status !== "done") return;
    if (S.staleFrom === null || STAGES.indexOf(stage) < STAGES.indexOf(S.staleFrom)) S.staleFrom = stage;
  }
  async function run(stages) {
    try {
      await api(`/api/studio/projects/${S.pid}/run`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ stages }) });
      S.staleFrom = null;
      poll(true);
    } catch (e) { toast(e.message, true); }
  }

  /* ---------------------------------------------------------------- uploads */
  const template = () => { try { return JSON.parse(localStorage.getItem("hankify.studioTemplate") || "null"); } catch { return null; } };
  function rememberTemplate() {
    if (!S.p || !S.p.settings.voice) return;
    const t = JSON.parse(JSON.stringify(S.p.settings)); delete t.mixer;
    try { localStorage.setItem("hankify.studioTemplate", JSON.stringify({ title: S.p.title, settings: t })); } catch {}
  }
  async function upload(files) {
    const st = startSettings();
    for (const f of files) {
      const id = Math.random().toString(16).slice(2);
      S.uploads.set(id, { name: f.name, sent: 0, total: f.size });
      if (files.length > 1) S.view = "list";
      draw();
      const q = { name: f.name, settings: JSON.stringify(st.settings) };
      if (st.run) q.run = "all";
      try {
        const p = await send("/api/studio/projects?" + new URLSearchParams(q), f,
          (a, b) => { const u = S.uploads.get(id); if (u) { u.sent = a; u.total = b; drawUploads(); } });
        S.uploads.delete(id);
        if (files.length === 1) openProject(p.id);
      } catch (e) { S.uploads.delete(id); toast(`${f.name}: ${e.message}`, true); }
      draw();
    }
  }

  /* ---------------------------------------------------------------- navigation */
  function resetPlayer() {
    P.playGen++;
    pause();
    clearTimeout(mixTimer); mixTimer = 0;
    if (P.ro) { P.ro.disconnect(); P.ro = null; }
    P.bufs.clear(); P.loading.clear(); P.peaks.clear(); P.solo.clear();
    P.off = 0; P.dur = 0; P.wave = null; P.scrub = null;
    trackSig = "";
    S.settingsSig = "";
  }
  function openProject(id) {
    resetPlayer();
    S.view = "project"; S.pid = id; S.p = null; S.built = null;
    try { history.replaceState(null, "", "#studio/" + id); } catch {}
    root.replaceChildren(el("div", "note", "Loading…"));
    poll(true);
  }
  function openList() {
    resetPlayer();
    S.view = "list"; S.pid = null; S.p = null; S.built = null;
    try { history.replaceState(null, "", "#studio"); } catch {}
    poll(true);
  }

  /* ---------------------------------------------------------------- drawing: list */
  function draw() { S.view === "project" && S.p ? drawProject() : drawList(); }
  function badge(p) {
    if (p.running) return el("span", "badge run", p.step ? `${STAGE_LABEL[p.step.name] || p.step.name} ${Math.round(100 * (p.step.progress || 0))}%` : "Working");
    return { done: el("span", "badge ok", p.final ? "Ready" : "Done"), failed: el("span", "badge bad", "Failed"),
      cancelled: el("span", "badge", "Cancelled"), new: el("span", "badge", "New"), stopped: el("span", "badge", "Stopped") }[p.status] || el("span", "badge", p.status);
  }
  function drawList() {
    const vSig = S.voices.map(v => v.file).join("\n");
    if (S.built !== "list") {
      S.built = "list";
      S.voicesSig = vSig;
      root.replaceChildren(buildHero());
      const hero = root.firstChild;
      const list = el("div", "st-list"); list.id = "stList";
      const sys = el("div", "panel"); sys.id = "stSys"; sys.style.marginTop = "22px";
      const models = el("details", "panel adv"); models.id = "stModels";
      models.append(el("summary", "", "Separation models"));
      models.ontoggle = () => { if (models.open) drawModels(); };
      root.replaceChildren(hero, list, sys, models);
    } else if (vSig !== S.voicesSig) {
      S.voicesSig = vSig;
      const sel = $("stNewVoice");
      if (sel) {
        const cur = sel.value || newOpts().voice || "";
        sel.replaceChildren(new Option("Pick a voice…", ""), ...S.voices.map(v => new Option(v.name, v.file)));
        sel.value = S.voices.some(v => v.file === cur) ? cur : "";
      }
    }
    const list = $("stList");
    const cards = S.list.map(p => {
      const c = el("div", "st-card");
      c.onclick = () => openProject(p.id);
      const left = el("div");
      left.append(el("div", "title", p.title), el("div", "meta", [p.seconds ? fmt(p.seconds) : null, p.voice ? p.voice.replace(/\.pth$/, "") : "no voice yet",
        { fast: "Fast", high: "High quality", max: "Maximum quality" }[p.preset] || ""].filter(Boolean).join(" · ")));
      const right = el("div");
      right.append(badge(p));
      c.append(left, right);
      return c;
    });
    const ups = [...S.uploads.entries()].map(([id, u]) => {
      const c = el("div", "st-card"); c.dataset.upload = id;
      c.append(el("div", "title", u.name), el("div", "meta", "Uploading…"));
      return c;
    });
    list.replaceChildren(...ups, ...cards);
    if (!cards.length && !ups.length) list.append(el("div", "empty", "No projects yet."));
    drawSystem($("stSys"));
  }
  /* the "new project" panel: one link bar, a file button, and the voice / quality new songs start with */
  const newOpts = () => {
    let o = null;
    try { o = JSON.parse(localStorage.getItem("hankify.studioNew") || "null"); } catch {}
    const t = template();
    o = Object.assign({ voice: t ? t.settings.voice : "", preset: t ? t.settings.preset : "high", run: true }, o || {});
    if (o.voice && !S.voices.some(v => v.file === o.voice)) o.voice = "";
    return o;
  };
  const saveNewOpts = o => { try { localStorage.setItem("hankify.studioNew", JSON.stringify(o)); } catch {} };
  function startSettings() {             // what a new project gets: the last project's settings, this panel's choices on top
    const o = newOpts(), t = template();
    const settings = Object.assign(t ? JSON.parse(JSON.stringify(t.settings)) : {}, { voice: o.voice, preset: o.preset });
    if (t && t.settings.preset !== o.preset) settings.overrides = {};       // a different preset starts clean
    return { settings, run: o.run && !!o.voice };
  }
  function buildHero() {
    const hero = el("section", "st-hero");
    const file = el("input"); file.type = "file"; file.hidden = true; file.multiple = true;
    file.accept = "audio/*,video/*,.flac,.wav,.mp3,.m4a,.aiff,.aif,.ogg,.opus,.mp4,.mkv,.mov";
    file.onchange = () => { upload([...file.files]); file.value = ""; };
    // the link bar
    const bar = el("form", "st-source"); bar.autocomplete = "off";
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("viewBox", "0 0 24 24"); icon.setAttribute("aria-hidden", "true");
    icon.innerHTML = '<path d="M10 14a4.5 4.5 0 0 0 6.4 0l3-3a4.5 4.5 0 0 0-6.4-6.4l-1 1M14 10a4.5 4.5 0 0 0-6.4 0l-3 3a4.5 4.5 0 0 0 6.4 6.4l1-1" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>';
    const url = el("input"); url.type = "url"; url.placeholder = "Paste a YouTube link"; url.spellcheck = false;
    url.setAttribute("aria-label", "Song link (YouTube or another site)");
    const go = el("button", "btn primary", "Get song"); go.type = "submit";
    bar.append(icon, url, go);
    bar.onsubmit = async e => {
      e.preventDefault();
      const u = url.value.trim();
      if (!u) return url.focus();
      const st = startSettings();
      if (newOpts().run && !st.settings.voice) { toast("Pick a voice for new songs first, or turn off “Replace vocals right away”.", true); return voiceSel.focus(); }
      go.disabled = true; go.textContent = "Looking it up…"; bar.classList.add("busy");
      try {
        const p = await api("/api/studio/projects/from-url", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url: u, settings: st.settings, run: st.run ? "all" : null }) });
        url.value = "";
        openProject(p.id);
      } catch (err) { toast(err.message, true); }
      finally { go.disabled = false; go.textContent = "Get song"; bar.classList.remove("busy"); }
    };
    const alt = el("div", "st-alt");
    const pick = el("button", "st-link", "choose a file"); pick.type = "button"; pick.onclick = () => file.click();
    alt.append("or ", pick, " · or drop songs anywhere on this page");
    // what new songs start with
    const o = newOpts();
    const opts = el("div", "st-new");
    const voiceSel = el("select", "input"); voiceSel.id = "stNewVoice";
    voiceSel.append(new Option("Pick a voice…", ""), ...S.voices.map(v => new Option(v.name, v.file)));
    voiceSel.value = o.voice || "";
    voiceSel.onchange = () => saveNewOpts(Object.assign(newOpts(), { voice: voiceSel.value }));
    const q = seg([["fast", "Fast"], ["high", "High"], ["max", "Maximum"]], o.preset, v => {
      saveNewOpts(Object.assign(newOpts(), { preset: v }));
      note.textContent = S.notes[v] || "";
    });
    const go2 = sw("Replace vocals right away", o.run, v => saveNewOpts(Object.assign(newOpts(), { run: v })));
    go2.classList.add("st-run");
    go2.style.marginBottom = "";
    const note = el("p", "st-note", S.notes[o.preset] || "");
    const vf = el("label", "st-opt"); vf.append(el("span", "", "Voice"), voiceSel);
    const qf = el("div", "st-opt"); qf.append(el("span", "", "Quality"), q);
    opts.append(vf, qf, go2);
    hero.append(el("h1", "", "Song Studio"),
      el("p", "st-lede", "Replace the lead vocal of any song with your RVC voice. Every stem is kept for your DAW."),
      bar, alt, file, el("div", "st-rule"), el("p", "st-label", "New songs start with"), opts, note);
    return hero;
  }

  function drawUploads() {
    for (const [id, u] of S.uploads) {
      const node = root.querySelector(`[data-upload="${id}"] .meta`);
      if (node) node.textContent = `Uploading… ${u.total ? Math.round(100 * u.sent / u.total) : 0}%`;
    }
  }
  const boxOf = (tag, cls, kids) => box(tag, cls, ...kids);
  let modelsTimer = 0;
  async function drawModels() {
    clearTimeout(modelsTimer);
    const panel = $("stModels");
    if (!panel) return;
    try {
      const { models } = await api("/api/studio/models");
      const rows = models.map(m => {
        const r = el("div", "stage");
        const mv = (m.benchmarks || []).find(b => b.vocals || b.drums);
        const ours = m.measured ? Object.values(m.measured)[0] : null;
        r.append(el("span", "dot"), el("span", "name", m.name), el("span"));
        if (m.installed) r.classList.add("done");
        const bits = [m.task, (m.architecture || "").replaceAll("_", "-"), m.license];
        if (mv) bits.push(`MVSep ${mv.vocals ? "vocals " + mv.vocals : "drums " + mv.drums} dB`);
        if (ours) bits.push(`our test: vocals ${ours.vocals_sdr_mean} dB, ${ours.realtime_x}x realtime, ${ours.peak_vram_mib} MiB`);
        if (m.install && m.install.running) bits.push(`downloading ${Math.round(100 * (m.install.progress || 0))}%`);
        if (m.install && m.install.error) bits.push("error: " + m.install.error);
        r.append(el("span", "detail", bits.join(" · ")));
        const mid = encodeURIComponent(m.id);
        const act = m.installed
          ? button("Remove", "ghost danger", async () => {
              if (!confirm(`Remove ${m.name}?`)) return;
              try { await api(`/api/studio/models/${mid}`, { method: "DELETE" }); drawModels(); }
              catch (e) { toast(e.message, true); }
            })
          : button("Install", "ghost", async () => {
              try { await api(`/api/studio/models/${mid}/install`, { method: "POST" }); modelsTimer = setTimeout(drawModels, 800); }
              catch (e) { toast(e.message, true); }
            });
        r.children[2].replaceWith(act);
        return r;
      });
      panel.replaceChildren(el("summary", "", "Separation models"), el("p", "note", "Models download when a run first needs them, and are checked against their published SHA-256. Add more without code changes: see docs/studio.md."), boxOf("div", "stages", rows));
      panel.open = true;
      if (models.some(m => m.install && m.install.running)) modelsTimer = setTimeout(drawModels, 1500);
    } catch (e) { toast(e.message, true); }
  }

  /* ---------------------------------------------------------------- drawing: project */
  function settingsSig(p) {
    const s = p.settings || {};
    return JSON.stringify([s.preset, s.mode, s.overrides, s.backing, s.voice, s.pitch, s.f0_method, s.dereverb_model,
      s.index_rate, s.protect, s.rms_mix_rate, S.voices.map(v => v.file)]);
  }
  function drawProject() {
    const p = S.p;
    if (!p) return;
    if (S.built !== p.id) buildProject();
    else {
      const ssig = settingsSig(p);
      const stBox = $("stSettings");
      const dragging = stBox && stBox.contains(document.activeElement) && document.activeElement.type === "range";
      if (ssig !== S.settingsSig && !dragging) { S.settingsSig = ssig; drawSettings(); }
    }
    drawHeader(); drawStages(); drawTracksIfChanged(); drawSystem($("stSys")); drawExport();
  }
  function buildProject() {
    const p = S.p;
    S.built = p.id;
    const head = el("div", "st-head"); head.id = "stHead";
    const grid = el("div", "st-grid");
    const left = el("div"), right = el("div");
    const player = el("div", "panel"); player.id = "stPlayer";
    const settings = el("div", "panel"); settings.id = "stSettings";
    const fx = el("div", "panel"); fx.id = "stFx";
    const stages = el("div", "panel"); stages.id = "stStages";
    const exp = el("div", "panel"); exp.id = "stExport";
    const sys = el("div", "panel"); sys.id = "stSys";
    left.append(player, fx);
    right.append(settings, stages, exp, sys);
    grid.append(left, right);
    root.replaceChildren(head, grid);
    S.settingsSig = settingsSig(p);
    buildPlayer(); drawSettings(); drawFx();
  }
  function drawHeader() {
    const p = S.p, head = $("stHead");
    if (!head.firstChild) {
      const left = el("div");
      const back = el("button", "st-back", "← Projects"); back.onclick = openList;
      const title = el("div", "st-title", p.title); title.id = "stTitle"; title.contentEditable = "true"; title.spellcheck = false;
      title.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); title.blur(); } };
      title.onblur = () => { const t = title.textContent.trim(); if (t && t !== S.p.title) saveSettings({ title: t }); else title.textContent = S.p.title; };
      const sub = el("div", "st-sub"); sub.id = "stSub";
      left.append(back, title, sub);
      const right = el("div", "actions"); right.id = "stActs";
      head.append(left, right);
    }
    const info = p.info || {};
    const bits = [badge(p), " ", [info.seconds ? fmt(info.seconds) : null, info.sr ? (info.sr / 1000) + " kHz" : null,
      info.lufs != null && isFinite(info.lufs) ? info.lufs + " LUFS" : null, info.bpm ? Math.round(info.bpm) + " BPM" : null].filter(Boolean).join(" · ")];
    if (p.source_url && /^https?:\/\//i.test(p.source_url)) {
      const a = el("a", "", (p.source_meta && p.source_meta.site) || "source");
      a.href = p.source_url; a.target = "_blank"; a.rel = "noopener noreferrer"; a.style.color = "inherit";
      bits.push(" · from ", a);
    }
    $("stSub").replaceChildren(...bits);
    const acts = $("stActs");
    const want = p.running ? "run" : "idle";
    if (acts.dataset.state !== want) {
      acts.dataset.state = want;
      if (p.running) acts.replaceChildren(button("Cancel", "ghost danger", () =>
        api(`/api/studio/projects/${S.pid}/cancel`, { method: "POST" }).then(() => poll(true)).catch(e => toast(e.message, true))));
      else {
        const go = button("Replace Vocals", "primary big", () => {
          if (!S.p.settings.voice) return toast("Pick a voice first.", true);
          run("all");
        }, "Runs every step with these settings; steps whose inputs and settings haven't changed are reused");
        const del = button("Delete", "ghost danger", async () => {
          if (!confirm(`Delete the project "${S.p.title}"? Its cached stems stay until the cache is cleared.`)) return;
          try { await api(`/api/studio/projects/${S.pid}`, { method: "DELETE" }); openList(); }
          catch (e) { toast(e.message, true); }
        });
        acts.replaceChildren(del, go);
      }
    }
    const t = $("stTitle");
    if (document.activeElement !== t && t.textContent !== p.title) t.textContent = p.title;
  }

  /* settings */
  function seg(options, value, onPick) {
    const box = el("div", "seg");
    let cur = String(value);
    for (const [v, label] of options) {
      const b = el("button", "", label); b.type = "button"; b.dataset.v = v;
      b.setAttribute("aria-pressed", String(v) === cur);
      b.onclick = () => {
        if (String(v) === cur) return;
        cur = String(v);
        for (const x of box.children) x.setAttribute("aria-pressed", x.dataset.v === cur);
        onPick(v);
      };
      box.append(b);
    }
    return box;
  }
  function field(label, control, note) {
    const f = el("label", "field");
    f.append(el("span", "", label), control);
    if (note) f.append(el("small", "", note));
    return f;
  }
  function sw(label, checked, onChange, note) {
    const l = el("label", "opt");
    const s = el("span", "switch"), i = el("input"); i.type = "checkbox"; i.checked = !!checked;
    i.onchange = () => onChange(i.checked);
    s.append(i, el("span"));
    const t = el("span", "opt-text", label);
    if (note) t.append(el("small", "", note));
    l.append(s, t);
    l.style.marginBottom = "10px";
    return l;
  }
  function slider(label, value, min, max, step, fmtv, onChange) {
    const row = el("label", "sl"), inp = el("input"), out = el("output");
    inp.type = "range"; inp.min = min; inp.max = max; inp.step = step; inp.value = value;
    out.textContent = fmtv(+value);
    inp.oninput = () => { out.textContent = fmtv(+inp.value); };
    inp.onchange = () => onChange(+inp.value);
    row.append(el("span", "", label), inp, out);
    return row;
  }
  function override(key, value) {
    const ov = Object.assign({}, S.p.settings.overrides || {}, { [key]: value });
    saveSettings({ overrides: ov }, OVERRIDE_AFFECTS[key]);
  }
  function drawSettings() {
    const p = S.p, s = p.settings, e = p.effective, box = $("stSettings");
    const voice = el("select", "input");
    voice.append(new Option("Pick a voice…", ""), ...S.voices.map(v => new Option(v.name, v.file)));
    voice.value = s.voice || "";
    voice.onchange = () => saveSettings({ voice: voice.value }, "convert");
    const pitch = el("select", "input");
    for (let k = -12; k <= 12; k++) pitch.append(new Option((k > 0 ? "+" : "") + k + " semitones", k));
    pitch.value = s.pitch || 0;
    pitch.onchange = () => saveSettings({ pitch: +pitch.value }, "convert");
    const row = el("div", "row2");
    row.append(field("Voice", voice), field("Pitch", pitch, "Shift when the voice's range differs from the singer's."));
    const kids = [el("h3", "", "Settings"), row,
      field("Quality", seg([["fast", "Fast"], ["high", "High quality"], ["max", "Maximum"]], s.preset, v => saveSettings({ preset: v, overrides: {} }, "separate")), S.notes[s.preset]),
      field("Stems", seg([["2", "2 stems"], ["4", "4 stems"], ["6", "6 stems"]], s.mode, v => saveSettings({ mode: v }, "stems")),
        { "2": "Vocals and instrumental.", "4": "Vocals, drums, bass, other.", "6": "Vocals, drums, bass, guitar, piano, other." }[s.mode]),
      sw("Split lead and backing vocals", e.split_backing, v => override("split_backing", v), "Only the lead is converted unless you choose otherwise below."),
      field("Backing vocals", seg([["keep", "Keep original"], ["convert", "Convert"], ["mute", "Leave out"]], s.backing,
        v => {
          const prev = S.p.settings.backing;
          saveSettings({ backing: v }, v === "convert" || prev === "convert" ? "convert" : "mix").then(() => updateGains());
        })),
      sw("Remove reverb and echo before converting", e.dereverb, v => override("dereverb", v), "RVC converts a dry voice more cleanly; add space back with the effects."),
      sw("Remove instrument bleed from the vocal", e.debleed, v => override("debleed", v)),
      sw("Reduce noise in the vocal", e.denoise, v => override("denoise", v)),
    ];
    // advanced
    const adv = el("details", "adv");
    adv.append(el("summary", "", "Advanced"));
    const vocalModels = S.models.filter(m => m.task === "vocals"), karaoke = S.models.filter(m => m.task === "karaoke");
    adv.append(field("Vocal separation models", checks(vocalModels, e.vocal_models, v => override("vocal_models", v)),
      "Two or more are combined with the ensemble method below; on two GPUs they run side by side."));
    const ens = el("select", "input");
    for (const [v, l] of [["avg_wave", "Average (waveform)"], ["avg_fft", "Average (spectrum)"], ["min_fft", "Least energy per bin (cleanest)"], ["max_fft", "Most energy per bin (fullest)"],
      ["median_fft", "Median per bin (3+ models)"], ["median_wave", "Median (waveform, 3+ models)"], ["confidence_fft", "Confidence-weighted (spectrum)"]]) ens.append(new Option(l, v));
    ens.value = e.ensemble; ens.onchange = () => override("ensemble", ens.value);
    const ov = el("select", "input");
    for (const k of [1, 2, 4, 8]) ov.append(new Option(k + "×", k));
    ov.value = e.overlap; ov.onchange = () => override("overlap", +ov.value);
    const r1 = el("div", "row2"); r1.append(field("Ensemble method", ens), field("Window overlap", ov, "More overlap: smoother joins, slower."));
    const prec = el("select", "input");
    for (const [v, l] of [["fp16", "Half precision (fast)"], ["bf16", "bfloat16"], ["fp32", "Full precision"]]) prec.append(new Option(l, v));
    prec.value = e.precision; prec.onchange = () => override("precision", prec.value);
    const f0 = el("select", "input");
    for (const [v, l] of [["rmvpe", "RMVPE (best)"], ["fcpe", "FCPE"], ["pm", "Parselmouth (fast)"]]) f0.append(new Option(l, v));
    f0.value = s.f0_method; f0.onchange = () => saveSettings({ f0_method: f0.value }, "convert");
    const r2 = el("div", "row2"); r2.append(field("Separation precision", prec), field("Pitch tracking", f0));
    const drv = el("select", "input");
    for (const m of S.models.filter(m => m.task === "dereverb")) drv.append(new Option(m.name + (m.installed ? "" : " (downloads on first use)"), m.id));
    drv.value = s.dereverb_model; drv.onchange = () => saveSettings({ dereverb_model: drv.value }, "cleanup");
    adv.append(r1, r2, field("Lead / backing models", checks(karaoke, e.karaoke_models, v => override("karaoke_models", v)),
      "These run on the whole song; backing = all vocals minus the lead."),
      field("Reverb removal model", drv, "anvuew's model removes room and reverb; Sucial's also removes echo and delay."),
      slider("Index strength", s.index_rate, 0, 1, 0.05, v => v.toFixed(2), v => saveSettings({ index_rate: v }, "convert")),
      slider("Protect breaths", s.protect, 0, 0.5, 0.01, v => v.toFixed(2), v => saveSettings({ protect: v }, "convert")),
      slider("Keep dynamics", 1 - s.rms_mix_rate, 0, 1, 0.05, v => Math.round(v * 100) + "%", v => saveSettings({ rms_mix_rate: +(1 - v).toFixed(2) }, "convert")),
      sw("Full-precision voice conversion", e.rvc_fp32, v => override("rvc_fp32", v)),
      button("Back to the preset's choices", "ghost", () => saveSettings({ overrides: {} }, "separate")));
    kids.push(adv);
    const open = box.querySelector("details.adv")?.open;
    box.replaceChildren(...kids);
    if (open) adv.open = true;
  }
  function checks(models, chosen, onChange) {
    const box = el("div", "checks");
    for (const m of models) {
      const l = el("label"), i = el("input"); i.type = "checkbox"; i.checked = chosen.includes(m.id);
      i.onchange = () => {
        const now = [...box.querySelectorAll("input")].map((x, k) => x.checked ? models[k].id : null).filter(Boolean);
        if (!now.length) { i.checked = true; return toast("Keep at least one model.", true); }
        onChange(now);
      };
      l.append(i, el("span", "", m.name), el("small", "", m.installed ? "" : "downloads on first use"));
      box.append(l);
    }
    return box;
  }

  /* vocal effects + master */
  function drawFx() {
    const s = S.p.settings, fx = s.vocal_fx, ms = s.master, box = $("stFx");
    const setFx = (k, v) => saveSettings({ vocal_fx: { [k]: v } }, "mix");
    const db = v => (v > 0 ? "+" : "") + v.toFixed(1) + " dB", pct = v => Math.round(v * 100) + "%";
    const loud = seg([["match", "Match original"], ["target", "−14 LUFS"], ["off", "As mixed"]], ms.loudness,
      v => saveSettings({ master: { loudness: v, target_lufs: -14 } }, "master"));
    box.replaceChildren(el("h3", "", "Vocal sound"),
      sw("Match the original vocal's level", fx.match_level, v => setFx("match_level", v)),
      slider("Level", fx.gain_db, -12, 12, 0.5, db, v => setFx("gain_db", v)),
      slider("Presence", fx.presence_db, -6, 8, 0.5, db, v => setFx("presence_db", v)),
      slider("Air", fx.air_db, -6, 8, 0.5, db, v => setFx("air_db", v)),
      slider("Mud cut", fx.mud_db, 0, 8, 0.5, v => (v ? "-" : "") + v.toFixed(1) + " dB", v => setFx("mud_db", v)),
      slider("De-ess", fx.deess_db, 0, 10, 0.5, v => v ? "up to -" + v.toFixed(1) + " dB" : "off", v => setFx("deess_db", v)),
      slider("Compression", fx.compress, 0, 1, 0.05, pct, v => setFx("compress", v)),
      slider("Reverb", fx.reverb, 0, 1, 0.05, pct, v => setFx("reverb", v)),
      slider("Delay", fx.delay, 0, 1, 0.05, pct, v => setFx("delay", v)),
      el("h3", "", "Master"), field("Loudness", loud),
      slider("Peak ceiling", ms.ceiling_db, -3, -0.1, 0.1, v => v.toFixed(1) + " dBTP", v => saveSettings({ master: { ceiling_db: v } }, "master")),
      el("p", "note", "Effects and the mixer apply when the mix is rendered: they never redo separation or conversion."));
  }

  /* stages */
  function stageDetail(name, st) {
    const i = st.info || {};
    const secs = st.cached ? "reused from an earlier run" : st.seconds != null ? st.seconds.toFixed(1) + " s" : "";
    const bits = [];
    if (name === "ingest" && i.sr) bits.push(`${(i.sr / 1000)} kHz, ${i.codec || ""}`);
    if (name === "separate" && i.models) {
      bits.push(i.models.map(m => (S.models.find(x => x.id === m) || {}).name || m).join(" + ") + (i.ensemble ? ` · ${i.ensemble}` : ""));
      const rt = (i.members || []).filter(Boolean).map(m => m.realtime_x).filter(Boolean);
      if (rt.length) bits.push(rt.map(x => x + "× realtime").join(", "));
    }
    if (name === "stems" && i.residual_db != null) bits.push(`residual ${i.residual_db} dB (added to "other")`);
    if (name === "split" && i.models) bits.push(i.models.map(m => (S.models.find(x => x.id === m) || {}).name || m).join(" + "));
    if (name === "cleanup" && i.chain) bits.push(i.chain.map(c => c[0]).join(", "));
    if (name === "convert" && i.alignment) bits.push(`${(i.rvc || {}).seconds || "?"} s RVC · aligned ${i.alignment.offset_ms} ms (confidence ${i.alignment.confidence})`);
    if (name === "mix" && i.vocal) bits.push(`level ${i.vocal.match_gain_db > 0 ? "+" : ""}${i.vocal.match_gain_db ?? 0} dB · pan ${i.vocal.pan}`);
    if (name === "master" && i.output_lufs != null) bits.push(`${i.output_lufs} LUFS · ${i.output_true_peak_db} dBTP`);
    if (st.status === "running") bits.unshift(st.message || "working");
    if (st.status === "skipped") bits.push("not needed with these settings");
    if (secs && st.status === "done") bits.push(secs);
    return bits.filter(Boolean).join(" · ");
  }
  function drawStages() {
    const p = S.p, box = $("stStages");
    const rows = STAGES.map(name => {
      const st = p.stages[name] || { status: "idle" };
      const stale = S.staleFrom && STAGES.indexOf(name) >= STAGES.indexOf(S.staleFrom) && st.status === "done";
      const r = el("div", "stage " + st.status + (stale ? " stale" : ""));
      r.append(el("span", "dot"), el("span", "name", STAGE_LABEL[name]));
      const runBtn = button(st.status === "done" ? "Redo" : "Run", "ghost", () => run([name]),
        "Run just this step (its inputs must exist)");
      runBtn.disabled = p.running;
      r.append(runBtn, el("span", "detail", stageDetail(name, st) || (stale ? "settings changed" : "")));
      if (st.status === "running") { const bar = el("span", "pbar"), b = el("b"); b.style.width = Math.round(100 * (st.progress || 0)) + "%"; bar.append(b); r.append(bar); }
      if (st.status === "failed" && st.error) r.append(el("span", "err", st.error));
      return r;
    });
    const kids = [el("h3", "", "Steps"), boxOf("div", "stages", rows)];
    if (S.staleFrom && !p.running) {
      const bar = el("div", "stale-bar");
      bar.append(el("span", "", `Settings changed: ${STAGE_LABEL[S.staleFrom].toLowerCase()} onwards is out of date.`),
        button("Update", "primary", () => run(STAGES.slice(STAGES.indexOf(S.staleFrom)))));
      kids.push(bar);
    }
    if (p.status === "failed" && p.last_error) kids.push(el("p", "note", "Stopped: " + p.last_error.split("\n")[0]));
    box.replaceChildren(...kids);
  }

  /* export */
  function drawExport() {
    const box = $("stExport"), p = S.p;
    if (box.dataset.sig === String(!!p.tracks.find(t => t.name === "final")) + p.tracks.length) return;
    box.dataset.sig = String(!!p.tracks.find(t => t.name === "final")) + p.tracks.length;
    const hasFinal = !!p.tracks.find(t => t.name === "final");
    const song = fmt => `/api/studio/projects/${S.pid}/tracks/final?format=${fmt}&download=1`;
    const wav = el("a", "btn primary", "WAV · 24-bit"), mp3 = el("a", "btn", "MP3 · 320 kbps");
    wav.href = song("wav24"); mp3.href = song("mp3");
    wav.title = "Lossless, at the song's own sample rate: for listening, mastering or a DAW";
    mp3.title = "Small and plays everywhere: for sending and sharing";
    const quick = el("div", "actions"); quick.style.justifyContent = "flex-start"; quick.append(wav, mp3);
    const fmtSel = el("select", "input");
    for (const [v, l] of [["wav24", "WAV 24-bit"], ["flac24", "FLAC 24-bit"], ["wav32f", "WAV 32-bit float"], ["wav16", "WAV 16-bit"], ["flac16", "FLAC 16-bit"], ["mp3", "MP3 320 kbps"]]) fmtSel.append(new Option(l, v));
    fmtSel.value = (() => { try { return localStorage.getItem("hankify.studioFormat") || "wav24"; } catch { return "wav24"; } })();
    const finalA = el("a", "btn small", "The song"), zipA = el("a", "btn small", "All stems (.zip)");
    const upd = () => {
      try { localStorage.setItem("hankify.studioFormat", fmtSel.value); } catch {}
      finalA.href = song(fmtSel.value);
      zipA.href = `/api/studio/projects/${S.pid}/export?format=${fmtSel.value}`;
    };
    fmtSel.onchange = upd; upd();
    const acts = el("div", "actions"); acts.style.justifyContent = "flex-start"; acts.append(finalA, zipA);
    const more = el("details", "adv");
    more.append(el("summary", "", "Other formats and stems"), field("Format", fmtSel), acts,
      el("p", "note", "The zip has the final song, every stem (original and converted vocals, backing, instruments) and a project.json with every setting and model used, ready for Logic Pro or any DAW."));
    more.style.marginTop = "12px";
    box.replaceChildren(el("h3", "", "Export"),
      hasFinal ? quick : el("p", "note", "Replace the vocals first: the song appears here when the master step is done."),
      hasFinal ? el("p", "note", "WAV is lossless at the song's own sample rate. MP3 is for sharing: small, plays everywhere, tagged with the title and voice.") : "",
      more);
  }

  /* system */
  function drawSystem(box) {
    if (!box || !S.sys) return;
    const gpus = (S.sys.gpus || []).map(g => {
      const d = el("div", "gpu-st"), top = el("div", "top");
      top.append(el("span", "", `GPU ${g.index}`), el("b", "", g.name || ""), el("span", "", g.util != null ? g.util + "% busy" : ""));
      const bar = el("div", "meterbar"), used = el("b"), ours = el("i");
      const tot = g.mem_total || 1;
      used.style.width = (100 * (g.mem_used || 0) / tot) + "%";
      bar.append(used, ours);
      const kv = el("div", "kv");
      kv.append(el("span", "", "Memory"), el("b", "", g.mem_total ? `${((g.mem_used || 0) / 1024).toFixed(1)} of ${(tot / 1024).toFixed(1)} GiB (${(g.reserve_mib / 1024).toFixed(1)} GiB always kept free${g.display ? ", drives a display" : ""})` : "—"),
        el("span", "", "Now"), el("b", "", g.holder ? g.holder.replace("studio:", "studio · ").replace("job:", "Hankify job ") : "idle"),
        el("span", "", "Workers"), el("b", "", (g.workers || []).filter(w => w.alive).map(w => `${w.kind}${w.busy ? " (busy)" : ""}`).join(", ") || "none loaded"));
      d.append(top, bar, kv);
      return d;
    });
    const recent = (S.sys.recent || []).slice(-6).reverse().map(t => `${t.op} ${t.gpu != null ? "on GPU " + t.gpu : "on CPU"}: ${t.seconds} s`);
    box.replaceChildren(el("h3", "", "Processing"), boxOf("div", "gpus-st", gpus), recent.length ? el("p", "note", "Recent: " + recent.join(" · ")) : "");
  }

  /* ---------------------------------------------------------------- player */
  function buildPlayer() {
    const box = $("stPlayer");
    const play = el("button", "btn small primary play"); play.id = "stPlay";
    play.append(el("i"), el("span", "", "Play"));
    play.onclick = () => P.playing ? pause() : startPlay();
    const time = el("span", "time", "0:00"); time.id = "stTime";
    const modes = el("div", "seg"); modes.id = "stModes";
    const ov = el("div", "overview"), cv = el("canvas"); cv.id = "stWave"; ov.append(cv);
    ov.tabIndex = 0;
    ov.setAttribute("role", "slider");
    ov.setAttribute("aria-label", "Playback position: click or drag to move, arrow keys skip 5 seconds");
    // click to jump, drag to scrub: the playhead follows the pointer and playback moves where it's let go
    const tAt = e => { const r = cv.getBoundingClientRect(); return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (P.dur || 0); };
    ov.onpointerdown = e => {
      if (e.button > 0) return;
      e.preventDefault();
      ov.focus({ preventScroll: true });
      ov.setPointerCapture(e.pointerId);
      P.scrub = tAt(e);
      drawWave(); showTime(P.scrub);
    };
    ov.onpointermove = e => { if (P.scrub == null) return; P.scrub = tAt(e); drawWave(); showTime(P.scrub); };
    ov.onpointerup = e => { if (P.scrub == null) return; P.scrub = null; seek(tAt(e)); };
    ov.onpointercancel = () => { P.scrub = null; drawWave(); };
    ov.onkeydown = e => {
      const step = e.shiftKey ? 15 : 5;
      if (e.key === "ArrowLeft") { e.preventDefault(); seek(pos() - step); }
      else if (e.key === "ArrowRight") { e.preventDefault(); seek(pos() + step); }
      else if (e.key === "Home") { e.preventDefault(); seek(0); }
      else if (e.key === " ") { e.preventDefault(); P.playing ? pause() : startPlay(); }
    };
    P.dur = P.dur || (S.p.info && S.p.info.seconds) || 0;
    const tr = el("div", "transport"); tr.append(play, time, modes);
    const ab = el("div", "actions ab"); ab.id = "stAB"; ab.style.justifyContent = "flex-start";
    const tracks = el("div", "tracks"); tracks.id = "stTracks";
    const cmp = el("details", "adv");
    cmp.append(el("summary", "", "Compare with stems from elsewhere"));
    const cmpRow = el("div", "actions"); cmpRow.style.justifyContent = "flex-start";
    for (const stem of ["vocals", "instrumental"]) {
      const inp = el("input"); inp.type = "file"; inp.hidden = true; inp.accept = "audio/*,.wav,.aif,.aiff,.flac,.m4a,.caf";
      inp.onchange = async () => {
        const f = inp.files[0]; inp.value = "";
        if (!f) return;
        toast(`Importing ${f.name}…`);
        try {
          S.p = Object.assign(S.p, await send(`/api/studio/projects/${S.pid}/compare?` + new URLSearchParams({ stem, name: f.name }), f));
          const c = (S.p.compare_info || {})[stem] || {};
          toast(`Imported. Lined up ${c.applied_samples ? `by ${c.offset_ms} ms` : "as it was"} (confidence ${c.confidence ?? "?"}). Solo it to compare.`);
          drawTracksIfChanged();
        } catch (e) { toast(e.message, true); }
      };
      cmpRow.append(button(`Import ${stem}…`, "ghost", () => inp.click()), inp);
    }
    cmp.append(el("p", "note", "Bring in stems made elsewhere, such as Logic Pro's Stem Splitter (export them from the start of the song). They're lined up with ours and added to the mixer muted: solo them against ours to compare. With MUSDB18 tracks, studio/bench.py compare scores them against the true stems."), cmpRow);
    box.replaceChildren(el("h3", "", "Listen"), tr, ov, ab, tracks,
      el("p", "note", "Original, Mix and Final stay in sync: switch while it plays to compare. Mute (M), solo (S) and the faders change what you hear right away; render the mix to put them in the final song."), cmp);
    drawModes();
    if (P.ro) P.ro.disconnect();
    P.ro = new ResizeObserver(() => drawWave());
    P.ro.observe(cv);
  }
  function mixerTracks() { return S.p.tracks.filter(t => !["original", "final"].includes(t.name)); }
  function drawModes() {
    const box = $("stModes");
    if (!box) return;
    const has = n => S.p.tracks.some(t => t.name === n);
    const opts = [["original", "Original"], ["mix", "Mix"]].concat(has("final") ? [["final", "Final"]] : []);
    if (P.mode === "final" && !has("final")) P.mode = "mix";
    box.replaceChildren(...seg(opts, P.mode, m => setMode(m)).children);
    const ab = $("stAB");
    const lead = has("lead"), orig = has("original_lead");
    ab.replaceChildren();
    if (lead && orig) {
      ab.append(button("Hear the original vocal", "ghost", () => compareVocal("original_lead")),
        button("Hear the new vocal", "ghost", () => compareVocal("lead")),
        button("Both in the mix", "ghost", () => { P.solo.clear(); updateGains(); drawTracks(true); }));
    }
  }
  function compareVocal(name) {
    if (P.mode !== "mix") setMode("mix");
    P.solo = new Set([name]);
    const m = S.p.settings.mixer || {};
    if (name === "original_lead" && (m.original_lead || {}).mute !== false) { /* soloing plays it even though the mix leaves it out */ }
    updateGains(); drawTracks(true);
    if (!P.playing) startPlay();
  }
  let trackSig = "";
  function drawTracksIfChanged() {
    const sig = S.p.tracks.map(t => t.name + "@" + t.v).join("|");
    if (sig !== trackSig) {
      trackSig = sig;
      for (const [k] of P.bufs) if (!S.p.tracks.some(t => k === t.name + "@" + t.v)) P.bufs.delete(k);
      drawModes(); drawTracks(true); loadPeaks();
      if (P.playing) restart();
    }
  }
  function mixState(name) {
    const m = (S.p.settings.mixer || {})[name] || {};
    return { gain: m.gain_db ?? 0, mute: m.mute ?? DEFAULT_OFF.has(name) };
  }
  let mixTimer = 0;
  function setMix(name, change) {
    const pid = S.pid;
    const mixer = JSON.parse(JSON.stringify(S.p.settings.mixer || {}));
    mixer[name] = Object.assign({ gain_db: 0, mute: DEFAULT_OFF.has(name) }, mixer[name] || {}, change);
    S.p.settings.mixer = mixer;
    updateGains();
    clearTimeout(mixTimer);
    mixTimer = setTimeout(() => { mixTimer = 0; if (S.pid === pid && S.p) saveSettings({ mixer }, "mix"); }, 500);
  }
  function drawTracks(force) {
    const box = $("stTracks");
    if (!box) return;
    if (!force && box.contains(document.activeElement)) return;
    const rows = mixerTracks().map(t => {
      const st = mixState(t.name);
      const r = el("div", "trk"); r.dataset.name = t.name;
      if (P.loading.has(t.name + "@" + t.v)) r.classList.add("loading");
      const nm = el("span", "tname", TRACK_LABEL[t.name] || t.name);
      if (TRACK_NOTE[t.name]) nm.append(el("small", "", TRACK_NOTE[t.name]));
      const m = el("button", "ms m", "M"), s = el("button", "ms s", "S");
      m.title = "Mute"; s.title = "Solo";
      m.setAttribute("aria-pressed", st.mute); s.setAttribute("aria-pressed", P.solo.has(t.name));
      m.onclick = () => { setMix(t.name, { mute: !mixState(t.name).mute }); m.setAttribute("aria-pressed", mixState(t.name).mute); };
      s.onclick = () => { P.solo.has(t.name) ? P.solo.delete(t.name) : P.solo.add(t.name); s.setAttribute("aria-pressed", P.solo.has(t.name)); updateGains();
        if (P.mode !== "mix") setMode("mix"); };
      const f = el("input"); f.type = "range"; f.min = -24; f.max = 12; f.step = 0.5; f.value = st.gain;
      const dbo = el("span", "db", (st.gain > 0 ? "+" : "") + st.gain.toFixed(1) + " dB");
      f.oninput = () => { dbo.textContent = (+f.value > 0 ? "+" : "") + (+f.value).toFixed(1) + " dB"; setMix(t.name, { gain_db: +f.value }); };
      f.ondblclick = () => { f.value = 0; f.oninput(); };
      const dl = el("a", "dl", "↓"); dl.href = `/api/studio/projects/${S.pid}/tracks/${t.name}?format=wav24&download=1`; dl.title = "Download this stem (WAV 24-bit)";
      r.append(nm, m, s, f, dbo, dl);
      return r;
    });
    box.replaceChildren(...rows);
    if (!rows.length) box.append(el("p", "note", "Stems appear here as the steps finish."));
  }
  async function loadPeaks() {
    const name = S.p.tracks.some(t => t.name === "final") && P.mode !== "original" ? "final" : "original";
    if (!S.p.tracks.some(t => t.name === name)) return;
    const t = S.p.tracks.find(x => x.name === name), key = name + "@" + t.v;
    if (!P.peaks.has(key)) {
      try { P.peaks.set(key, await api(`/api/studio/projects/${S.pid}/peaks/${name}`)); } catch { return; }
    }
    P.wave = P.peaks.get(key);
    P.dur = P.dur || P.wave.seconds;
    drawWave();
  }
  function drawWave() {
    const cv = $("stWave");
    if (!cv) return;
    const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1;
    const tw = Math.max(1, Math.round(r.width * dpr)), th = Math.max(1, Math.round(r.height * dpr));
    if (cv.width !== tw || cv.height !== th) { cv.width = tw; cv.height = th; }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = r.width, H = r.height, css = getComputedStyle(document.documentElement);
    const colPlayed = css.getPropertyValue("--accent"), colRest = css.getPropertyValue("--line-2"), colHead = css.getPropertyValue("--text");
    g.clearRect(0, 0, W, H);
    const pk = P.wave && P.wave.peaks;
    if (pk && pk.length) {
      const mid = H / 2, at = P.dur ? (P.scrub != null ? P.scrub : pos()) / P.dur : 0;
      for (let i = 0; i < W; i++) {
        const [lo, hi] = pk[Math.min(pk.length - 1, Math.floor(i / W * pk.length))];
        g.fillStyle = i / W <= at ? colPlayed : colRest;
        g.fillRect(i, mid - hi * (mid - 4), 1, Math.max(1, (hi - lo) * (mid - 4)));
      }
      g.fillStyle = colHead;
      g.fillRect(Math.round(at * W), 0, 1.5, H);
    }
  }

  // Web Audio: every track in the current view starts on the same clock tick, so they stay sample-locked
  function actx() { return P.ctx || (P.ctx = new (window.AudioContext || window.webkitAudioContext)()); }
  function activeTracks() {
    if (P.mode === "original") return S.p.tracks.filter(t => t.name === "original");
    if (P.mode === "final") return S.p.tracks.filter(t => t.name === "final");
    return mixerTracks();
  }
  async function getBuf(t) {
    const pid = S.pid, key = t.name + "@" + t.v;
    if (P.bufs.has(key)) return P.bufs.get(key);
    if (!P.loading.has(key)) {
      P.loading.set(key, (async () => {
        drawTracks();
        const r = await fetch(`/api/studio/projects/${pid}/tracks/${t.name}?format=flac16&v=${t.v}`);
        if (!r.ok) throw new Error(`couldn't load ${TRACK_LABEL[t.name] || t.name}`);
        const buf = await actx().decodeAudioData(await r.arrayBuffer());
        if (S.pid === pid) P.bufs.set(key, buf);
        P.loading.delete(key);
        if (S.pid === pid) drawTracks();
        return buf;
      })().catch(e => { P.loading.delete(key); throw e; }));
    }
    return P.loading.get(key);
  }
  function gainNode(name) {
    if (!P.gains.has(name)) { const g = actx().createGain(); g.connect(actx().destination); P.gains.set(name, g); }
    return P.gains.get(name);
  }
  function effGain(name) {
    if (P.mode !== "mix") return 1;
    const st = mixState(name);
    if (P.solo.size) return P.solo.has(name) ? 10 ** (st.gain / 20) : 0;
    if (name === "backing" && S.p && S.p.settings.backing === "mute") return 0;
    return st.mute ? 0 : 10 ** (st.gain / 20);
  }
  function updateGains() {
    for (const [name, g] of P.gains) g.gain.setTargetAtTime(effGain(name), actx().currentTime, 0.015);
  }
  function pos() { return P.playing ? actx().currentTime - P.t0 : P.off; }
  async function startPlay() {
    const tracks = activeTracks();
    if (!tracks.length) return toast("Nothing to play yet: run the first steps.", true);
    const gen = ++P.playGen, pid = S.pid, mode = P.mode;
    const btn = $("stPlay");
    if (btn) btn.lastChild.textContent = "Loading…";
    try {
      await actx().resume();
      const bufs = await Promise.all(tracks.map(getBuf));
      if (gen !== P.playGen || !S.visible || S.view !== "project" || S.pid !== pid || P.mode !== mode) return;
      P.dur = Math.max(...bufs.map(b => b.duration));
      begin(tracks, bufs, P.off >= P.dur - 0.05 ? 0 : P.off);
    } catch (e) {
      if (gen !== P.playGen) return;
      toast(e.message, true);
      const b = $("stPlay"); if (b) b.lastChild.textContent = "Play";
    }
  }
  function begin(tracks, bufs, at) {
    stopSources();
    for (const a of document.querySelectorAll("audio")) a.pause();
    const c = actx(), when = c.currentTime + 0.08;
    tracks.forEach((t, i) => {
      const src = c.createBufferSource(); src.buffer = bufs[i];
      const g = gainNode(t.name); g.gain.value = effGain(t.name);
      src.connect(g); src.start(when, Math.min(at, bufs[i].duration));
      P.srcs.push(src);
    });
    for (const [name, g] of P.gains) if (!tracks.some(t => t.name === name)) g.gain.value = 0;
    P.t0 = when - at; P.playing = true;
    const btn = $("stPlay"); if (btn) { btn.classList.add("on"); btn.lastChild.textContent = "Pause"; }
    cancelAnimationFrame(P.raf); frame();
  }
  function frame() {
    if (!P.playing) return;
    const t = pos();
    if (t >= P.dur) { pause(); P.off = 0; drawWave(); return; }
    if (P.scrub == null) showTime(t);
    drawWave();
    P.raf = requestAnimationFrame(frame);
  }
  function stopSources() { for (const s of P.srcs) { try { s.stop(); } catch {} } P.srcs = []; }
  function pause() {
    P.playGen++;
    if (P.playing) P.off = pos();
    P.playing = false; stopSources(); cancelAnimationFrame(P.raf);
    const btn = $("stPlay"); if (btn) { btn.classList.remove("on"); btn.lastChild.textContent = "Play"; }
  }
  async function restart() { const t = pos(); pause(); P.off = t; await startPlay(); }
  function showTime(t) { const tm = $("stTime"); if (tm) tm.textContent = `${fmt(t)} / ${fmt(P.dur || 0)}`; }
  function loadedBufs(tracks) {        // the decoded buffers for these tracks, or null if any isn't loaded yet
    const out = [];
    for (const t of tracks) { const b = P.bufs.get(t.name + "@" + t.v); if (!b) return null; out.push(b); }
    return out;
  }
  function seek(t) {
    t = Math.max(0, Math.min(t, Math.max(0, (P.dur || 0) - 0.05)));
    if (P.playing) {
      const tracks = activeTracks(), bufs = loadedBufs(tracks);
      if (bufs) return begin(tracks, bufs, t);        // instant: every track restarts at t on one clock tick
      pause(); P.off = t; startPlay();                 // something still to load: play from t once it is
      return;
    }
    P.off = t;
    drawWave(); showTime(t);
  }
  function setMode(m) {
    const t = pos();
    P.mode = m;
    drawModes(); loadPeaks();
    if (P.playing) { pause(); P.off = t; startPlay(); }
  }
})();
