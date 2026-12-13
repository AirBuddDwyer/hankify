"""Song Studio inside Hankify Web: the GPU scheduler, the persistent workers, and the /api/studio/* routes.

GPU scheduling. Each GPU is a slot that one thing uses at a time: a studio GPU step, or one of Hankify's own song /
recording jobs (server.py's worker holds the same slot while its pipeline runs, and asks the studio workers on that
card to give their VRAM back first). A studio step goes to the free GPU with the most free memory; ensemble members
and other independent steps of one project run on different GPUs at once. Each card keeps a VRAM reserve that the
workers never allocate into (3 GiB on a card driving a display, 1.5 GiB otherwise; "studio_vram_reserve_mib" in the
config overrides both); a step that still runs out of memory is retried once on another GPU. Workers stop after
"studio_worker_idle_s" (default 600) seconds without work so the memory goes back to whatever shares the machine.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import zipfile

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "studio"))
sys.path.insert(0, os.path.join(REPO, "song-pipeline"))
import hankify_config as cfg  # noqa: E402
import project as studio_project  # noqa: E402
import registry  # noqa: E402
from workers import WorkerError, WorkerProcess, python_for  # noqa: E402

AUDIO_TYPES = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}
EXPORT_FORMATS = {"wav24": ("wav", "wav24"), "wav16": ("wav", "wav16"), "wav32f": ("wav", "wav32f"),
                  "flac24": ("flac", "flac24"), "flac16": ("flac", "flac16"), "mp3": ("mp3", "mp3")}


def nvidia_stats():
    q = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,display_active"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 8:
            continue
        num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None
        rows.append({"index": f[0], "name": f[1], "util": num(f[2]), "mem_used": num(f[3]), "mem_total": num(f[4]),
                     "temp": num(f[5]), "power": num(f[6]), "display": f[7].lower() == "enabled"})
    return rows


class Scheduler:
    def __init__(self, gpu_ids, log_dir, log=print):
        self.log = log
        self.log_dir = log_dir
        self.gpus = [str(g) for g in gpu_ids]
        self.cond = threading.Condition()
        self.holder = {g: None for g in self.gpus}       # what is using each GPU right now
        self.workers = {}
        self.wlock = threading.Lock()
        self._stats, self._stats_t = [], 0.0
        stats = {s["index"]: s for s in self.stats()}
        reserve_cfg = cfg.get("studio_vram_reserve_mib")
        self.reserve = {}
        for g in self.gpus:
            if isinstance(reserve_cfg, dict) and str(g) in reserve_cfg:
                self.reserve[g] = int(reserve_cfg[str(g)])
            elif isinstance(reserve_cfg, (int, float, str)) and str(reserve_cfg).isdigit():
                self.reserve[g] = int(reserve_cfg)
            else:
                self.reserve[g] = 3072 if (stats.get(g) or {}).get("display") else 1536
        self.idle_stop = int(cfg.get("studio_worker_idle_s", 600))
        self.timings = []
        threading.Thread(target=self._housekeeping, daemon=True).start()

    def stats(self, max_age=1.5):
        if time.time() - self._stats_t > max_age:
            self._stats, self._stats_t = nvidia_stats(), time.time()
        return self._stats

    def worker(self, kind, gpu):
        with self.wlock:
            w = self.workers.get((kind, gpu))
            if w is None:
                py, script = python_for(kind)
                env = {"STUDIO_VRAM_RESERVE_MIB": str(self.reserve.get(gpu, 1536))}
                if gpu is None:
                    env["CUDA_VISIBLE_DEVICES"] = ""
                w = WorkerProcess(kind, py, script, gpu, os.path.join(self.log_dir, f"{kind}-{'cpu' if gpu is None else 'gpu' + gpu}.log"),
                                  env=env, idle_stop=self.idle_stop)
                self.workers[(kind, gpu)] = w
            return w

    # -- GPU slots
    def acquire(self, who, cancel=None, exclude=()):
        with self.cond:
            while True:
                free = [g for g in self.gpus if self.holder[g] is None and g not in exclude]
                if free:
                    # the least busy card first (a card that also draws a desktop can be busy on its own),
                    # then the one with the most free memory
                    st = {s["index"]: s for s in self.stats()}
                    def score(x):
                        s = st.get(x) or {}
                        return (-int((s.get("util") or 0) // 15), (s.get("mem_total") or 0) - (s.get("mem_used") or 0))
                    g = max(free, key=score)
                    self.holder[g] = who
                    return g
                if cancel is not None and cancel.is_set():
                    raise WorkerError("cancelled", cancelled=True)
                self.cond.wait(0.5)

    def release(self, g):
        with self.cond:
            self.holder[g] = None
            self.cond.notify_all()

    def hold_for_job(self, g, who):
        """Called by Hankify's own job worker: wait for the GPU, then free the studio workers' VRAM on it."""
        if g not in self.holder:
            return False
        with self.cond:
            while self.holder[g] is not None:
                self.cond.wait(0.5)
            self.holder[g] = who
        for kind in ("separation", "rvc"):
            w = self.workers.get((kind, g))
            if w is not None and w.alive():
                try:
                    w.request("release", timeout=60)
                except WorkerError:
                    w.stop()
        return True

    def run(self, kind, op, args, gpu=True, progress=None, cancel=None):
        t0 = time.time()
        if not gpu:
            res = self.worker("separation", None).request(op, args, progress=progress, cancel=cancel)
            self.timings.append({"op": op, "gpu": None, "seconds": round(time.time() - t0, 2), "at": time.time()})
            return res
        tried = []
        while True:
            g = self.acquire(f"studio:{op}", cancel, exclude=tried)
            try:
                res = self.worker(kind, g).request(op, dict(args, reserve_mib=self.reserve[g]), progress=progress, cancel=cancel)
                self.timings.append({"op": op, "gpu": g, "seconds": round(time.time() - t0, 2), "at": time.time()})
                self.timings = self.timings[-200:]
                return res
            except WorkerError as e:
                tried.append(g)
                if e.oom and len(tried) < len(self.gpus):
                    self.log(f"studio: {op} ran out of memory on GPU {g}; trying another GPU")
                    continue
                raise
            finally:
                self.release(g)

    def _housekeeping(self):
        while True:
            time.sleep(30)
            for w in list(self.workers.values()):
                try:
                    if w.maybe_idle_stop():
                        self.log(f"studio: stopped idle {w.kind} worker (GPU {w.gpu})")
                except Exception:  # noqa: BLE001
                    pass

    def status(self):
        stats = {s["index"]: s for s in self.stats()}
        gpus = []
        for g in self.gpus:
            s = dict(stats.get(g) or {"index": g})
            s["holder"] = self.holder.get(g)
            s["reserve_mib"] = self.reserve.get(g)
            s["workers"] = [{"kind": k, "alive": w.alive(), "busy": w.busy, "idle_s": round(time.time() - w.last_used)}
                            for (k, wg), w in self.workers.items() if wg == g]
            gpus.append(s)
        return {"gpus": gpus, "recent": self.timings[-12:]}


class StudioAPI:
    def __init__(self, state_dir, gpu_ids, list_voices, log=print):
        self.root = os.path.join(state_dir, "studio")
        self.upload_dir = os.path.join(self.root, "incoming")
        self.preview_dir = os.path.join(self.root, "previews")
        for d in (self.root, self.upload_dir, self.preview_dir):
            os.makedirs(d, exist_ok=True)
        self.list_voices = list_voices
        self.sched = Scheduler(gpu_ids, os.path.join(self.root, "logs"), log=log)
        self.studio = studio_project.Studio(self.root, self.sched, log=log)
        self.installs = {}            # model id -> {"progress", "error", "done"}
        self.log = log

    # ---------------------------------------------------------------- helpers
    def summary(self, p):
        run = self.studio.runs.get(p["id"])
        return {"id": p["id"], "title": p["title"], "created": p["created"], "status": p["status"],
                "running": bool(run and run.thread.is_alive()), "voice": p["settings"].get("voice"),
                "preset": p["settings"].get("preset"), "seconds": (p.get("info") or {}).get("seconds"),
                "final": (p["stages"].get("master") or {}).get("status") == "done",
                "step": next(({"name": k, "progress": v.get("progress", 0)} for k, v in p["stages"].items()
                              if v.get("status") == "running"), None)}

    def detail(self, p):
        run = self.studio.runs.get(p["id"])
        eff = studio_project.effective(p["settings"])
        r = studio_project.Run(self.studio, p, None)
        tracks = r.tracks(eff)
        if (p["stages"].get("ingest") or {}).get("status") == "done":
            tracks = dict({"original": p["stages"]["ingest"]["outputs"]["mix"]}, **tracks)
        if (p["stages"].get("master") or {}).get("status") == "done":
            tracks["final"] = p["stages"]["master"]["outputs"]["final"]
        listed = []
        for name, path in tracks.items():
            try:
                st = os.stat(path)
            except OSError:
                continue
            listed.append({"name": name, "v": studio_project.hkey(path, st.st_size, int(st.st_mtime))[:10]})
        out = dict(p, running=bool(run and run.thread.is_alive()), effective=eff, tracks=listed)
        out.pop("source", None)
        return out

    def track_path(self, p, name):
        eff = studio_project.effective(p["settings"])
        tracks = studio_project.Run(self.studio, p, None).tracks(eff)
        st = p["stages"]
        if name == "original" and (st.get("ingest") or {}).get("status") == "done":
            return st["ingest"]["outputs"]["mix"]
        if name == "final" and (st.get("master") or {}).get("status") == "done":
            return st["master"]["outputs"]["final"]
        if name == "mix" and (st.get("mix") or {}).get("status") == "done":
            return st["mix"]["outputs"]["mix"]
        return tracks.get(name)

    def rendition(self, path, fmt, metadata=None):
        """A cached WAV/FLAC/MP3 rendition of an internal float32 track (for the browser or for export)."""
        ext, op_fmt = EXPORT_FORMATS[fmt]
        st = os.stat(path)
        key = studio_project.hkey(path, st.st_size, int(st.st_mtime), fmt, metadata if fmt == "mp3" else None)
        out = os.path.join(self.preview_dir, f"{key}.{ext}")
        if not os.path.isfile(out):
            self.sched.run("separation", "export", {"input": path, "output": out, "format": op_fmt, "metadata": metadata}, gpu=False)
        return out

    def names(self, p, track):
        """Download file name (no extension) and tags for a track of a project."""
        voice = os.path.splitext(p["settings"].get("voice") or "")[0]
        safe = lambda t: "".join(c if c not in '\\/:*?"<>|' else "_" for c in t).strip()
        if track == "final":
            title = f"{p['title']} ({voice})" if voice else p["title"]
        else:
            title = f"{p['title']} - {track}"
        return safe(title), {"title": title, "comment": "Made with Hankify Studio" + (f", voice: {voice}" if voice else "")}

    def peaks(self, path):
        st = os.stat(path)
        key = studio_project.hkey("peaks", path, st.st_size, int(st.st_mtime))
        out = os.path.join(self.preview_dir, f"{key}.json")
        if not os.path.isfile(out):
            res = self.sched.run("separation", "analyze", {"input": path, "buckets": 1200}, gpu=False)
            with open(out, "w") as f:
                json.dump({"peaks": res["peaks"], "lufs": res["lufs"], "true_peak_db": res["true_peak_db"], "seconds": res["seconds"]}, f)
        with open(out) as f:
            return json.load(f)

    def models(self):
        out = []
        for m in registry.load().values():
            s = registry.status(m)
            out.append({k: s.get(k) for k in ("id", "name", "author", "architecture", "task", "license", "source", "benchmarks",
                                              "installed", "disk_bytes", "measured", "params")} | {"install": self.installs.get(m["id"])})
        return out

    def install(self, mid):
        if (self.installs.get(mid) or {}).get("running"):
            return
        state = {"running": True, "progress": 0.0, "error": None}
        self.installs[mid] = state

        def go():
            try:
                self.sched.run("separation", "install", {"model": mid}, gpu=False,
                               progress=lambda v, m=None: state.update(progress=v, message=m))
            except Exception as e:  # noqa: BLE001
                state["error"] = str(e)
            state["running"] = False
        threading.Thread(target=go, daemon=True).start()

    def export_zip(self, p, fmt):
        ext, _ = EXPORT_FORMATS[fmt]
        eff = studio_project.effective(p["settings"])
        tracks = studio_project.Run(self.studio, p, None).tracks(eff)
        st = p["stages"]
        files = {}
        if (st.get("master") or {}).get("status") == "done":
            files["final"] = st["master"]["outputs"]["final"]
        if (st.get("convert") or {}).get("status") == "done":
            files["lead_converted_dry"] = st["convert"]["outputs"]["lead"]
        for name, path in tracks.items():
            files.setdefault({"lead": "lead_converted_processed", "lead_fx": "lead_converted_fx_sends",
                              "original_lead": "lead_original", "original_reverb": "lead_original_removed_by_cleanup"}.get(name, name), path)
        if (st.get("separate") or {}).get("status") == "done":
            files["vocals_original_all"] = st["separate"]["outputs"]["vocals"]
            files.setdefault("instrumental", st["separate"]["outputs"]["instrumental"])
        safe = "".join(c if c.isalnum() or c in " -_()" else "_" for c in p["title"]).strip() or "song"
        out = os.path.join(self.root, "projects", p["id"], f"{safe} ({fmt}).zip")
        with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_STORED) as z:
            for name, path in files.items():
                z.write(self.rendition(path, fmt, self.names(p, name)[1]), f"{safe}/{safe} - {name}.{ext}")
            report = {"title": p["title"], "settings": p["settings"], "effective": eff, "info": p.get("info"),
                      "stages": {k: {kk: vv for kk, vv in v.items() if kk not in ("outputs",)} for k, v in st.items()},
                      "models": {mid: {"name": registry.get(mid)["name"], "files": [f["name"] for f in registry.get(mid)["files"]]}
                                 for mid in set(eff["vocal_models"]) | set(eff["karaoke_models"]) | {eff["stems_model"], eff["dereverb_model"]}
                                 if mid in registry.load()}}
            z.writestr(f"{safe}/project.json", json.dumps(report, indent=1))
        os.replace(out + ".part", out)
        return out

    def import_compare(self, h, p, query):
        """Stems made elsewhere (Logic Pro's Stem Splitter, another separator) for side-by-side listening. Decoded to
        float32 at the song's rate, trimmed/padded to its length and lined up with our stem of the same kind."""
        stem = query.get("stem", "vocals")
        if stem not in ("vocals", "instrumental", "drums", "bass", "other"):
            return h.fail(400, "stem must be vocals, instrumental, drums, bass or other")
        st = p["stages"]
        if (st.get("ingest") or {}).get("status") != "done":
            return h.fail(409, "import the song first")
        folder = os.path.join(self.root, "projects", p["id"], "compare")
        os.makedirs(folder, exist_ok=True)
        raw = os.path.join(folder, f"{stem}.upload{os.path.splitext(query.get('name', ''))[1].lower() or '.wav'}")
        if not h.receive(raw):
            return True
        sr = (p.get("info") or {}).get("sr") or 44100
        dec = os.path.join(folder, f"{stem}.decoded.wav")
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", raw, "-vn", "-ac", "2", "-ar", str(sr),
                            "-c:a", "pcm_f32le", "-f", "wav", dec], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        os.remove(raw)
        if r.returncode != 0:
            return h.fail(400, "couldn't read that file: " + r.stderr[-300:])
        ours = None
        if stem == "vocals" and (st.get("separate") or {}).get("status") == "done":
            ours = st["separate"]["outputs"]["vocals"]
        elif stem == "instrumental" and (st.get("separate") or {}).get("status") == "done":
            ours = st["separate"]["outputs"]["instrumental"]
        elif (st.get("stems") or {}).get("status") == "done" and stem in st["stems"]["outputs"]:
            ours = st["stems"]["outputs"][stem]
        out = os.path.join(folder, f"{stem}.wav")
        ref = ours or st["ingest"]["outputs"]["mix"]
        res = self.sched.run("separation", "align", {"reference": ref, "input": dec, "output": out, "max_ms": 500,
                                                       "length_of": st["ingest"]["outputs"]["mix"]}, gpu=False)
        os.remove(dec)
        p.setdefault("compare", {})[stem] = out
        p.setdefault("compare_info", {})[stem] = res
        self.studio.save(p)
        return h.send_json(self.detail(p))

    # ---------------------------------------------------------------- HTTP
    def handle(self, h, method, parts, query):
        """parts start after "studio": e.g. ["projects", id, "run"]. Returns True if handled."""
        try:
            return self._handle(h, method, parts, query)
        except KeyError:
            h.fail(404, "no such project")
            return True
        except registry.RegistryError as e:
            h.fail(404, str(e))
            return True

    def _handle(self, h, method, parts, query):
        S = self.studio
        if method == "GET" and parts == ["state"]:
            return h.send_json({
                "projects": sorted((self.summary(p) for p in S.projects.values()), key=lambda x: -x["created"]),
                "presets": studio_project.PRESETS, "preset_notes": studio_project.PRESET_NOTES,
                "defaults": studio_project.DEFAULTS, "voices": self.list_voices(),
                "models": [{"id": m["id"], "name": m["name"], "task": m["task"], "installed": m["installed"]} for m in self.models()],
                "system": self.sched.status()})
        if method == "GET" and parts == ["system"]:
            return h.send_json(self.sched.status())
        if method == "GET" and parts == ["models"]:
            return h.send_json({"models": self.models()})
        if len(parts) == 3 and parts[0] == "models" and parts[2] == "install" and method == "POST":
            registry.get(parts[1])
            self.install(parts[1])
            return h.send_json({"ok": True})
        if len(parts) == 2 and parts[0] == "models" and method == "DELETE":
            registry.remove(parts[1])
            return h.send_json({"ok": True})
        if parts == ["projects", "from-url"] and method == "POST":
            body = h.read_json()
            if body is None:
                return True
            import url_fetch
            try:
                meta = url_fetch.probe(body.get("url", ""))       # fails fast on a bad or unsupported link
            except url_fetch.FetchError as e:
                return h.fail(400, str(e))
            except subprocess.TimeoutExpired:
                return h.fail(504, "the site took too long to answer")
            p = S.create_from_url(body["url"], meta)
            tmpl = body.get("settings") or {}
            if isinstance(tmpl, dict) and tmpl:
                tmpl.pop("mixer", None)
                S.update_settings(p["id"], tmpl)
            S.start(p["id"], "all" if body.get("run") == "all" and p["settings"].get("voice") else ["ingest"])
            return h.send_json(self.summary(p))
        if parts == ["projects"] and method == "POST":
            name = os.path.basename(query.get("name", "song"))
            tmp = os.path.join(self.upload_dir, uuid.uuid4().hex[:12] + os.path.splitext(name)[1].lower())
            if not h.receive(tmp):
                return True
            p = S.create(tmp, os.path.splitext(name)[0][:120] or "Song")
            if query.get("settings"):
                try:
                    tmpl = json.loads(query["settings"])
                except ValueError:
                    tmpl = {}
                tmpl.pop("mixer", None)                # mixer moves are song-specific
                S.update_settings(p["id"], tmpl)
            # batch: with a voice already chosen, go straight through; otherwise just import
            S.start(p["id"], "all" if query.get("run") == "all" and p["settings"].get("voice") else ["ingest"])
            return h.send_json(self.summary(p))
        if len(parts) >= 2 and parts[0] == "projects":
            p = S.projects[parts[1]]
            rest = parts[2:]
            if method == "GET" and rest == []:
                return h.send_json(self.detail(p))
            if method == "DELETE" and rest == []:
                S.delete(p["id"])
                return h.send_json({"ok": True})
            if method == "POST" and rest == ["settings"]:
                body = h.read_json()
                if body is None:
                    return True
                if "title" in body:
                    p["title"] = str(body.pop("title")).strip()[:120] or p["title"]
                S.update_settings(p["id"], body)
                return h.send_json(self.detail(p))
            if method == "POST" and rest == ["run"]:
                body = h.read_json() or {}
                stages = body.get("stages") or "all"
                if stages != "all" and not all(s in studio_project.STAGES for s in stages):
                    return h.fail(400, "unknown stage")
                if not S.start(p["id"], stages):
                    return h.fail(409, "already running")
                return h.send_json(self.detail(p))
            if method == "POST" and rest == ["cancel"]:
                S.cancel(p["id"])
                return h.send_json({"ok": True})
            if method == "POST" and rest == ["compare"]:
                return self.import_compare(h, p, query)
            if method == "DELETE" and rest == ["compare"]:
                for path in (p.get("compare") or {}).values():
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                p["compare"] = {}
                S.save(p)
                return h.send_json(self.detail(p))
            if method == "GET" and len(rest) == 2 and rest[0] == "tracks":
                path = self.track_path(p, rest[1])
                if not path or not os.path.isfile(path):
                    return h.fail(404, "that track isn't made yet")
                fmt = query.get("format", "flac16")
                if fmt not in EXPORT_FORMATS:
                    return h.fail(400, "unknown format")
                fname, tags = self.names(p, rest[1])
                out = self.rendition(path, fmt, tags)
                name = f"{fname}.{EXPORT_FORMATS[fmt][0]}" if "download" in query else None
                return h.send_file(out, AUDIO_TYPES[EXPORT_FORMATS[fmt][0]], name)
            if method == "GET" and len(rest) == 2 and rest[0] == "peaks":
                path = self.track_path(p, rest[1])
                if not path or not os.path.isfile(path):
                    return h.fail(404, "that track isn't made yet")
                return h.send_json(self.peaks(path))
            if method == "GET" and rest == ["export"]:
                fmt = query.get("format", "wav24")
                if fmt not in EXPORT_FORMATS:
                    return h.fail(400, "unknown format")
                out = self.export_zip(p, fmt)
                return h.send_file(out, "application/zip", os.path.basename(out))
        return False
