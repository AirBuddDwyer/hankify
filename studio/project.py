"""Song Studio projects: settings, quality presets, the stage graph, content-addressed caching, and the runner.

Standard library only; runs inside the web server. All audio work is sent to the persistent workers through a
scheduler object with one method:

    scheduler.run(kind, op, args, gpu=True, progress=None, cancel=None) -> result dict
        kind: "separation" or "rvc"; gpu=False sends DSP work to the CPU worker.

Stages (each one runs on its own, given its inputs exist):
    ingest    decode the upload to float32 PCM at its own sample rate (ffmpeg), stereo
    separate  vocals / instrumental with one model or an ensemble (members cached on their own)
    stems     (4 or 6 stems) split the instrumental into drums, bass, (guitar, piano,) other
    split     lead / backing vocals with a karaoke model
    cleanup   dereverb / debleed / denoise the lead vocal; keeps what it removed
    convert   RVC: the lead (and optionally the backing) in the chosen voice, then measured and re-aligned
    mix       vocal chain, backing choice, mixer gains -> the song
    master    loudness and true-peak limiting
Every stage output lives in cache/<stage>/<key>/ where key hashes the stage version, the keys of its inputs and its
own settings, so the same song + settings is never computed twice (even across projects), changing the voice only
re-runs convert onwards, and changing effects only re-runs mix and master.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import registry  # noqa: E402
import url_fetch  # noqa: E402

VERSIONS = {"ingest": 1, "separate": 1, "member": 1, "stems": 1, "split": 2, "cleanup": 1, "convert": 1, "mix": 1, "master": 1}
STAGES = ["ingest", "separate", "stems", "split", "cleanup", "convert", "mix", "master"]

# Quality presets. Model choices come from the benchmark (docs/studio-benchmarks.md); see PRESET_NOTES.
PRESETS = {
    "fast": {"vocal_models": ["bs_leap_vocals"], "ensemble": "avg_wave", "overlap": 2, "precision": "fp16",
             "split_backing": False, "karaoke_models": ["bs_karaoke_frazer_becruily"], "dereverb": False, "debleed": False,
             "denoise": False, "rvc_fp32": False, "stems_overlap": 2},
    "high": {"vocal_models": ["bs_leap_xe_vocals"], "ensemble": "avg_wave", "overlap": 4, "precision": "fp16",
             "split_backing": True, "karaoke_models": ["bs_karaoke_frazer_becruily"], "dereverb": False, "debleed": False,
             "denoise": False, "rvc_fp32": False, "stems_overlap": 4},
    "max": {"vocal_models": ["bs_leap_xe_vocals", "bs_leap_vocals"], "ensemble": "avg_wave", "overlap": 4, "precision": "fp16",
            "split_backing": True, "karaoke_models": ["bs_karaoke_frazer_becruily", "mbr_karaoke_becruily"], "dereverb": True,
            "debleed": False, "denoise": False, "rvc_fp32": True, "stems_overlap": 4},
}
# Chosen from the benchmark (docs/studio-benchmarks.md, MUSDB18-HQ test subset, mean vocal SDR):
#   Leap 12.69 dB at 14.7x realtime; Leap Xe 12.78 (overlap 2) / 12.89 (overlap 4); Leap Xe + Leap averaged beats
#   every other ensemble tried (adding deux or a third model, min/max/median/confidence combining, audio-separator's
#   vocal_* presets all score lower). fp32 separation scored identically to fp16 at 2.4x the time: never used.
PRESET_NOTES = {
    "fast": "BS-RoFormer Leap, half-overlapping windows, half precision: about 15x realtime. No lead/backing split, no cleanup.",
    "high": "BS-RoFormer Leap Xe, the best single model we measured, with 4x window overlap; lead/backing split.",
    "max": "Leap Xe and Leap averaged (side by side when there are two GPUs), 4x overlap, two lead/backing models, reverb removed "
           "before conversion, full-precision RVC. Slowest; fidelity over time.",
}
DEFAULTS = {
    "preset": "high",
    "mode": "2",                    # "2", "4" or "6" stems
    "overrides": {},                # advanced: any preset key set by hand
    "dereverb_model": "bs_dereverb_anvuew_22", "debleed_model": "mbr_denoise_debleed_gabox", "denoise_model": "mbr_denoise_aufr33",
    "stems_model": "bs_roformer_sw",
    "voice": "", "pitch": 0, "index_rate": 0.75, "protect": 0.33, "rms_mix_rate": 0.25, "f0_method": "rmvpe",
    "backing": "keep",              # keep | convert | mute
    "vocal_fx": {"highpass_hz": 80, "mud_db": 0.0, "presence_db": 0.0, "air_db": 0.0, "deess_db": 0.0, "compress": 0.0,
                 "match_level": True, "gain_db": 0.0, "pan": None, "reverb": 0.0, "reverb_size": 0.35, "delay": 0.0,
                 "delay_beats": 0.5},
    "mixer": {},                    # track -> {"gain_db": 0, "mute": false}
    "master": {"loudness": "match", "target_lufs": -14.0, "ceiling_db": -1.0},
}


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def effective(settings):
    """Preset values with the advanced overrides on top, plus everything else from the settings."""
    s = deep_merge(DEFAULTS, settings)
    eff = dict(PRESETS.get(s["preset"], PRESETS["high"]))
    eff.update({k: v for k, v in (s.get("overrides") or {}).items() if k in PRESETS["high"]})
    s.update(eff)
    return s


def hkey(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class Cancelled(Exception):
    pass


class StageError(Exception):
    pass


class Studio:
    def __init__(self, root, scheduler, log=print):
        self.root = root
        self.projects_dir = os.path.join(root, "projects")
        self.cache_dir = os.path.join(root, "cache")
        os.makedirs(self.projects_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        self.scheduler = scheduler
        self.log = log
        self.lock = threading.RLock()
        self.projects = {}
        self.runs = {}                   # project id -> Run
        for pid in sorted(os.listdir(self.projects_dir)):
            p = self._read(pid)
            if p:
                if p.get("status") == "running":           # the server stopped mid-run
                    p["status"] = "stopped"
                    for st in p["stages"].values():
                        if st.get("status") == "running":
                            st["status"] = "stopped"
                self.projects[pid] = p

    # ---------------------------------------------------------------- storage
    def _pfile(self, pid):
        return os.path.join(self.projects_dir, pid, "project.json")

    def _read(self, pid):
        try:
            with open(self._pfile(pid)) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def save(self, p):
        with self.lock:
            path = self._pfile(p["id"])
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(p, f, indent=1)
            os.replace(tmp, path)

    def create(self, src_path, title):
        pid = uuid.uuid4().hex[:12]
        folder = os.path.join(self.projects_dir, pid)
        os.makedirs(folder)
        ext = os.path.splitext(src_path)[1].lower()
        dest = os.path.join(folder, "source" + ext)
        shutil.move(src_path, dest)
        p = {"id": pid, "title": title, "created": time.time(), "source": dest, "status": "new",
             "settings": deep_merge(DEFAULTS, {}), "stages": {}, "info": {}, "history": []}
        with self.lock:
            self.projects[pid] = p
        self.save(p)
        return p

    def create_from_url(self, url, meta):
        """A project whose song is still on the web: the Import step downloads it first."""
        pid = uuid.uuid4().hex[:12]
        os.makedirs(os.path.join(self.projects_dir, pid))
        p = {"id": pid, "title": (meta.get("title") or "Song")[:120], "created": time.time(), "source": None,
             "source_url": meta.get("url") or url, "source_meta": meta, "status": "new",
             "settings": deep_merge(DEFAULTS, {}), "stages": {}, "info": {}, "history": []}
        with self.lock:
            self.projects[pid] = p
        self.save(p)
        return p

    def delete(self, pid):
        self.cancel(pid)
        with self.lock:
            self.projects.pop(pid, None)
        shutil.rmtree(os.path.join(self.projects_dir, pid), ignore_errors=True)

    AFFECTS = {"preset": "separate", "mode": "stems", "stems_model": "stems", "voice": "convert", "pitch": "convert",
               "index_rate": "convert", "protect": "convert", "rms_mix_rate": "convert", "f0_method": "convert",
               "backing": "convert", "dereverb_model": "cleanup", "debleed_model": "cleanup", "denoise_model": "cleanup", "vocal_fx": "mix",
               "mixer": "mix", "master": "master"}
    OVERRIDE_AFFECTS = {"vocal_models": "separate", "ensemble": "separate", "overlap": "separate", "precision": "separate",
                        "split_backing": "split", "karaoke_models": "split", "dereverb": "cleanup", "debleed": "cleanup", "denoise": "cleanup",
                        "rvc_fp32": "convert", "stems_overlap": "stems"}

    def update_settings(self, pid, changes):
        p = self.projects[pid]
        before = effective(p["settings"])
        with self.lock:
            p["settings"] = deep_merge(p["settings"], changes)
            for k in ("mixer", "overrides"):  # replaced wholesale when given, so tracks/overrides can be reset
                if k in changes:
                    p["settings"][k] = copy.deepcopy(changes[k])
            after = effective(p["settings"])
            hit = [st for k, st in self.AFFECTS.items() if before.get(k) != after.get(k)]
            hit += [st for k, st in self.OVERRIDE_AFFECTS.items() if before.get(k) != after.get(k)]
            if before.get("backing") != after.get("backing") and "convert" not in (before.get("backing"), after.get("backing")):
                hit = [x if x != "convert" else "mix" for x in hit]       # keep <-> leave out only needs a new mix
            done = [x for x in hit if (p["stages"].get(x) or {}).get("status") == "done"]
            cands = done + ([p["stale_from"]] if p.get("stale_from") else [])
            if cands:
                p["stale_from"] = min(cands, key=STAGES.index)
        self.save(p)
        return p

    # ---------------------------------------------------------------- running
    def start(self, pid, stages=None):
        """Run the given stages (default: everything) in a background thread. Returns False if already running."""
        with self.lock:
            run = self.runs.get(pid)
            if run and run.thread.is_alive():
                return False
            run = Run(self, self.projects[pid], stages)
            self.runs[pid] = run
            run.thread.start()
            return True

    def cancel(self, pid):
        run = self.runs.get(pid)
        if run:
            run.cancel.set()

    def cache_path(self, stage, key, name=""):
        return os.path.join(self.cache_dir, stage, key, name)


class Run:
    def __init__(self, studio, project, stages):
        self.studio = studio
        self.p = project
        self.want = stages
        self.cancel = threading.Event()
        self.thread = threading.Thread(target=self.main, daemon=True)

    # -- helpers
    def check(self):
        if self.cancel.is_set():
            raise Cancelled()

    def st(self, name):
        return self.p["stages"].setdefault(name, {"status": "idle"})

    def set(self, name, **kw):
        with self.studio.lock:
            self.st(name).update(kw)
        self.studio.save(self.p)

    def progress(self, name, value, message=None):
        s = self.st(name)
        s["progress"] = round(max(0.0, min(1.0, value)), 3)
        if message:
            s["message"] = message
        # progress isn't saved to disk on every tick; the web UI reads it from memory

    def call(self, stage, kind, op, args, gpu=True, frac=(0.0, 1.0)):
        a, b = frac
        def prog(v, msg=None):
            self.progress(stage, a + (b - a) * float(v), msg)
        try:
            return self.studio.scheduler.run(kind, op, args, gpu=gpu, progress=prog, cancel=self.cancel)
        except Exception as e:  # noqa: BLE001
            if getattr(e, "cancelled", False) or self.cancel.is_set():
                raise Cancelled()
            raise StageError(str(e))

    def cached(self, stage, key, names):
        folder = self.studio.cache_path(stage, key)
        if os.path.isfile(os.path.join(folder, "done.json")) and all(os.path.isfile(os.path.join(folder, n)) for n in names):
            with open(os.path.join(folder, "done.json")) as f:
                return json.load(f)
        self.computed = True
        return None

    def finish(self, stage, key, info):
        folder = self.studio.cache_path(stage, key)
        with open(os.path.join(folder, "done.json"), "w") as f:
            json.dump(info, f, indent=1)
        return info

    def ensure_models(self, ids, stage):
        for mid in ids:
            m = registry.get(mid)
            if not registry.is_installed(m):
                self.progress(stage, 0.0, f"downloading {m['name']}")
                self.call(stage, "separation", "install", {"model": mid}, gpu=False)

    # -- the pipeline
    def main(self):
        p = self.p
        s = effective(p["settings"])
        order = [x for x in STAGES if self.want in (None, "all") or x in self.want]
        p["status"] = "running"
        p["run_started"] = time.time()
        p["last_error"] = None
        self.studio.save(p)
        try:
            for name in STAGES:
                if name not in order:
                    continue
                self.check()
                fn = getattr(self, "stage_" + name)
                t0 = time.time()
                self.computed = False
                self.set(name, status="running", progress=0.0, message="", started=t0, error=None)
                try:
                    out = fn(s)
                except Cancelled:
                    self.set(name, status="cancelled", message="Cancelled")
                    raise
                except Exception as e:  # noqa: BLE001
                    self.set(name, status="failed", error=str(e)[-3000:], message="Failed")
                    raise
                if out is None:          # not applicable with these settings
                    self.set(name, status="skipped", progress=1.0, message="", finished=time.time())
                    continue
                self.set(name, status="done", progress=1.0, message="", finished=time.time(),
                         seconds=round(time.time() - t0, 2), cached=not self.computed, **out)
            p["status"] = "done"
            sf = p.get("stale_from")
            if sf in order:            # what this run brought up to date
                rest = [x for x in STAGES[STAGES.index(sf):] if x not in order and (p["stages"].get(x) or {}).get("status") == "done"]
                p["stale_from"] = rest[0] if rest else None
        except Cancelled:
            p["status"] = "cancelled"
        except Exception as e:  # noqa: BLE001
            p["status"] = "failed"
            p["last_error"] = str(e)[-3000:]
        p["run_finished"] = time.time()
        p["history"] = (p.get("history") or [])[-20:] + [{"started": p["run_started"], "finished": p["run_finished"],
                                                          "status": p["status"], "stages": order}]
        self.studio.save(p)

    def need(self, stage):
        st = self.p["stages"].get(stage) or {}
        if st.get("status") not in ("done", "skipped"):
            raise StageError(f"run '{stage}' first")
        return st

    # -- stages
    def stage_ingest(self, s):
        src = self.p.get("source")
        if (not src or not os.path.isfile(src)) and self.p.get("source_url"):
            folder = os.path.join(self.studio.projects_dir, self.p["id"])
            try:
                src, meta = url_fetch.download(self.p["source_url"], folder, cancel=self.cancel,
                                               progress=lambda f, m: self.progress("ingest", 0.8 * f, m))
            except url_fetch.FetchError as e:
                if self.cancel.is_set():
                    raise Cancelled()
                raise StageError(f"couldn't get the song from {self.p['source_url']}: {e}")
            self.p["source"] = src
            self.p["source_meta"] = dict(self.p.get("source_meta") or {}, **meta)
            self.studio.save(self.p)
            self.progress("ingest", 0.8, "decoding the audio")
        if not src or not os.path.isfile(src):
            raise StageError("the song file is missing")
        key = hkey("ingest", VERSIONS["ingest"], file_sha256(src))
        folder = self.studio.cache_path("ingest", key)
        hit = self.cached("ingest", key, ["mix.wav"])
        if not hit:
            os.makedirs(folder, exist_ok=True)
            out = os.path.join(folder, "mix.wav")
            probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                    "stream=sample_rate,channels,codec_name,bits_per_raw_sample", "-of", "json", src],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            stream = (json.loads(probe.stdout or "{}").get("streams") or [{}])[0]
            if not stream:
                raise StageError("couldn't find an audio stream in this file")
            sr = int(stream.get("sample_rate") or 44100)
            r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", src, "-vn", "-map", "a:0",
                                "-ac", "2", "-c:a", "pcm_f32le", "-ar", str(sr), "-f", "wav", out + ".part"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                raise StageError("couldn't decode the song:\n" + r.stderr[-1500:])
            os.replace(out + ".part", out)
            info = self.call("ingest", "separation", "analyze", {"input": out, "tempo": True}, gpu=False)
            info.update(codec=stream.get("codec_name"), source_channels=stream.get("channels"),
                        source_bits=stream.get("bits_per_raw_sample"))
            with open(os.path.join(folder, "peaks.json"), "w") as f:
                json.dump(info.pop("peaks"), f)
            hit = self.finish("ingest", key, info)
        self.p["info"] = hit
        return {"key": key, "outputs": {"mix": os.path.join(folder, "mix.wav")}, "info": hit}

    def stage_separate(self, s):
        ing = self.need("ingest")
        mix = ing["outputs"]["mix"]
        models = list(s["vocal_models"])
        alg = s["ensemble"] if len(models) > 1 else None
        key = hkey("separate", VERSIONS["separate"], ing["key"], models, alg, s["overlap"], s["precision"])
        folder = self.studio.cache_path("separate", key)
        hit = self.cached("separate", key, ["vocals.wav", "instrumental.wav"])
        if not hit:
            self.ensure_models(models, "separate")
            os.makedirs(folder, exist_ok=True)
            members, infos, errors = [None] * len(models), [None] * len(models), []

            def one(i, mid):
                mkey = hkey("member", VERSIONS["member"], ing["key"], mid, s["overlap"], s["precision"])
                mfold = self.studio.cache_path("member", mkey)
                got = self.cached("member", mkey, ["vocals.wav"])
                if not got:
                    os.makedirs(mfold, exist_ok=True)
                    got = self.call("separate", "separation", "separate", {
                        "model": mid, "input": mix, "overlap": s["overlap"], "precision": s["precision"],
                        "outputs": {"target": os.path.join(mfold, "vocals.wav")}},
                        frac=(i / len(models) * 0.9, (i + 1) / len(models) * 0.9))
                    got = self.finish("member", mkey, got)
                members[i] = os.path.join(mfold, "vocals.wav")
                infos[i] = got

            threads = []
            for i, mid in enumerate(models):          # ensemble members run side by side when there are 2 GPUs
                t = threading.Thread(target=lambda i=i, mid=mid: self._guard(errors, one, i, mid), daemon=True)
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            if errors:
                raise errors[0]
            self.check()
            voc, inst = os.path.join(folder, "vocals.wav"), os.path.join(folder, "instrumental.wav")
            if len(models) == 1:
                self.call("separate", "separation", "ensemble", {"inputs": members, "algorithm": "avg_wave", "mixture": mix,
                                                                 "output": voc, "rest_output": inst}, gpu=False, frac=(0.9, 1.0))
            else:
                self.call("separate", "separation", "ensemble", {"inputs": members, "algorithm": alg, "mixture": mix,
                                                                 "output": voc, "rest_output": inst}, gpu=False, frac=(0.9, 1.0))
            hit = self.finish("separate", key, {"models": models, "ensemble": alg, "members": infos})
        return {"key": key, "outputs": {"vocals": os.path.join(folder, "vocals.wav"),
                                        "instrumental": os.path.join(folder, "instrumental.wav")}, "info": hit}

    def _guard(self, errors, fn, *a):
        try:
            fn(*a)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    def stage_stems(self, s):
        if s["mode"] not in ("4", "6"):
            return None
        sep = self.need("separate")
        model = s["stems_model"]
        names = ["drums", "bass", "other"] + (["guitar", "piano"] if s["mode"] == "6" else [])
        key = hkey("stems", VERSIONS["stems"], sep["key"], model, s["mode"], s["stems_overlap"], s["precision"])
        folder = self.studio.cache_path("stems", key)
        files = [n + ".wav" for n in names]
        hit = self.cached("stems", key, files)
        if not hit:
            self.ensure_models([model], "stems")
            os.makedirs(folder, exist_ok=True)
            hit = self.call("stems", "separation", "multistem", {
                "model": model, "input": sep["outputs"]["instrumental"], "overlap": s["stems_overlap"], "precision": s["precision"],
                "fold_into_other": [] if s["mode"] == "6" else ["guitar", "piano"], "residual_to": "other",
                "outputs": {n: os.path.join(folder, n + ".wav") for n in names}})
            hit = self.finish("stems", key, hit)
        return {"key": key, "outputs": {n: os.path.join(folder, n + ".wav") for n in names}, "info": hit}

    def stage_split(self, s):
        sep = self.need("separate")
        if not s["split_backing"]:
            return None
        models = list(s["karaoke_models"])
        key = hkey("split", VERSIONS["split"], sep["key"], models, s["overlap"], s["precision"])
        folder = self.studio.cache_path("split", key)
        hit = self.cached("split", key, ["lead.wav", "backing.wav"])
        if not hit:
            self.ensure_models(models, "split")
            os.makedirs(folder, exist_ok=True)
            vocals = sep["outputs"]["vocals"]
            # Karaoke models are trained on (and ranked on) full mixes: fed an isolated vocal, some of them call
            # nearly everything "backing" (measured on BS-RoFormer frazer/becruily). So the lead comes from the mix,
            # and backing = vocals - lead, which keeps every stem summing back to the song.
            mix = self.need("ingest")["outputs"]["mix"]
            leads, errors = [None] * len(models), []

            def one(i, mid):
                out = os.path.join(folder, f"lead_{i}.wav")
                self.call("split", "separation", "separate", {"model": mid, "input": mix, "overlap": s["overlap"],
                                                               "precision": s["precision"], "outputs": {"target": out}},
                          frac=(i / len(models) * 0.9, (i + 1) / len(models) * 0.9))
                leads[i] = out
            threads = [threading.Thread(target=lambda i=i, m=m: self._guard(errors, one, i, m), daemon=True) for i, m in enumerate(models)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if errors:
                raise errors[0]
            lv = self.call("split", "separation", "ensemble", {"inputs": leads, "algorithm": "avg_wave", "mixture": vocals,
                                                                "output": os.path.join(folder, "lead.wav"),
                                                                "rest_output": os.path.join(folder, "backing.wav")}, gpu=False, frac=(0.9, 1.0))
            for path in leads:
                os.remove(path)
            info = {"models": models, "input": "mix", "lead_db": lv.get("output_db"), "backing_db": lv.get("rest_db"), "vocals_db": lv.get("mixture_db")}
            if lv.get("output_db") is not None and lv.get("mixture_db") is not None and lv["output_db"] < lv["mixture_db"] - 15:
                info["warning"] = "almost no lead vocal was found: everything went to backing (try another lead/backing model)"
            hit = self.finish("split", key, info)
        return {"key": key, "outputs": {"lead": os.path.join(folder, "lead.wav"), "backing": os.path.join(folder, "backing.wav")}, "info": hit}

    def lead_source(self):
        split = self.p["stages"].get("split") or {}
        if split.get("status") == "done":
            return split["outputs"]["lead"], split["key"]
        sep = self.need("separate")
        return sep["outputs"]["vocals"], sep["key"]

    def stage_cleanup(self, s):
        lead, lkey = self.lead_source()
        chain = []                    # bleed first (it isn't part of the voice), then the room, then noise
        if s["debleed"]:
            chain.append(("debleed", s["debleed_model"]))
        if s["dereverb"]:
            chain.append(("dereverb", s["dereverb_model"]))
        if s["denoise"]:
            chain.append(("denoise", s["denoise_model"]))
        if not chain:
            return None
        key = hkey("cleanup", VERSIONS["cleanup"], lkey, chain, s["overlap"], s["precision"])
        folder = self.studio.cache_path("cleanup", key)
        hit = self.cached("cleanup", key, ["lead_clean.wav", "removed.wav"])
        if not hit:
            self.ensure_models([m for _, m in chain], "cleanup")
            os.makedirs(folder, exist_ok=True)
            cur = lead
            for i, (what, mid) in enumerate(chain):
                out = os.path.join(folder, f"step{i}_{what}.wav")
                self.call("cleanup", "separation", "separate", {"model": mid, "input": cur, "overlap": s["overlap"],
                                                                 "precision": s["precision"], "outputs": {"target": out}},
                          frac=(i / len(chain), (i + 1) / len(chain)))
                cur = out
            shutil.copyfile(cur, os.path.join(folder, "lead_clean.wav"))
            # what cleanup took away (reverb, bleed), so it can be mixed back in by ear
            self.call("cleanup", "separation", "mix", {"tracks": [{"path": lead}, {"path": cur, "gain_db": 0, "invert": True}],
                                                        "output": os.path.join(folder, "removed.wav")}, gpu=False)
            hit = self.finish("cleanup", key, {"chain": chain})
        return {"key": key, "outputs": {"lead_clean": os.path.join(folder, "lead_clean.wav"),
                                        "removed": os.path.join(folder, "removed.wav")}, "info": hit}

    def stage_convert(self, s):
        if not s["voice"]:
            raise StageError("pick a voice first")
        cl = self.p["stages"].get("cleanup") or {}
        if cl.get("status") == "done":
            src, skey = cl["outputs"]["lead_clean"], cl["key"]
        else:
            src, skey = self.lead_source()
        rv = {k: s[k] for k in ("voice", "pitch", "index_rate", "protect", "rms_mix_rate", "f0_method")}
        voice_stamp = registry_voice_stamp(s["voice"])
        convert_backing = s["backing"] == "convert" and (self.p["stages"].get("split") or {}).get("status") == "done"
        key = hkey("convert", VERSIONS["convert"], skey, rv, voice_stamp, s["rvc_fp32"], convert_backing)
        folder = self.studio.cache_path("convert", key)
        names = ["lead.wav"] + (["backing.wav"] if convert_backing else [])
        hit = self.cached("convert", key, names)
        if not hit:
            os.makedirs(folder, exist_ok=True)
            raw = os.path.join(folder, "lead_raw.wav")
            res = self.call("convert", "rvc", "convert", dict(rv, input=src, output=raw, fp32=s["rvc_fp32"]),
                            frac=(0.0, 0.6 if convert_backing else 0.9))
            # measure RVC's timing offset against the source and undo it
            al = self.call("convert", "separation", "align", {"reference": src, "input": raw,
                                                               "output": os.path.join(folder, "lead.wav")}, gpu=False)
            info = {"rvc": res, "alignment": al}
            if convert_backing:
                braw = os.path.join(folder, "backing_raw.wav")
                bsrc = self.p["stages"]["split"]["outputs"]["backing"]
                info["rvc_backing"] = self.call("convert", "rvc", "convert", dict(rv, input=bsrc, output=braw, stereo=True,
                                                                                  fp32=s["rvc_fp32"]), frac=(0.6, 0.95))
                info["alignment_backing"] = self.call("convert", "separation", "align", {
                    "reference": bsrc, "input": braw, "output": os.path.join(folder, "backing.wav")}, gpu=False)
            hit = self.finish("convert", key, info)
        outs = {"lead": os.path.join(folder, "lead.wav")}
        if convert_backing:
            outs["backing"] = os.path.join(folder, "backing.wav")
        return {"key": key, "outputs": outs, "info": hit}

    def tracks(self, s=None):
        """The project's mixable tracks: name -> path (whatever exists so far)."""
        st = self.p["stages"]
        s = s or effective(self.p["settings"])
        out = {}
        ok = lambda n: (st.get(n) or {}).get("status") == "done"
        if ok("stems"):
            out.update(st["stems"]["outputs"])
        elif ok("separate"):
            out["instrumental"] = st["separate"]["outputs"]["instrumental"]
        if ok("split"):
            out["backing"] = st["convert"]["outputs"]["backing"] if (s["backing"] == "convert" and ok("convert") and "backing" in st["convert"]["outputs"]) else st["split"]["outputs"]["backing"]
            out["original_lead"] = st["split"]["outputs"]["lead"]
        elif ok("separate"):
            out["original_lead"] = st["separate"]["outputs"]["vocals"]
        if ok("cleanup"):
            out["original_reverb"] = st["cleanup"]["outputs"]["removed"]
        for name, path in (self.p.get("compare") or {}).items():       # stems imported for A/B (e.g. Logic Pro)
            if os.path.isfile(path):
                out["cmp_" + name] = path
        if ok("mix"):
            out["lead"] = st["mix"]["outputs"]["lead_processed"]
            out["lead_fx"] = st["mix"]["outputs"]["lead_wet"]
        elif ok("convert"):
            out["lead"] = st["convert"]["outputs"]["lead"]
        return out

    def stage_mix(self, s):
        conv = self.need("convert")
        sep = self.need("separate")
        st = self.p["stages"]
        ref_lead, _ = self.lead_source()
        fx = dict(s["vocal_fx"])
        bpm = (self.p.get("info") or {}).get("bpm")
        base_tracks = self.tracks(s)
        mixer = s.get("mixer") or {}
        key_parts = [conv["key"], sep["key"], (st.get("stems") or {}).get("key"), (st.get("split") or {}).get("key"),
                     (st.get("cleanup") or {}).get("key"), fx, mixer, s["backing"], bpm]
        key = hkey("mix", VERSIONS["mix"], key_parts)
        folder = self.studio.cache_path("mix", key)
        hit = self.cached("mix", key, ["mix.wav", "lead_processed.wav", "lead_wet.wav"])
        if not hit:
            os.makedirs(folder, exist_ok=True)
            lead_p, lead_w = os.path.join(folder, "lead_processed.wav"), os.path.join(folder, "lead_wet.wav")
            vrep = self.call("mix", "separation", "vocal", {"input": conv["outputs"]["lead"], "reference": ref_lead,
                                                             "output": lead_p, "wet_output": lead_w, "params": fx, "bpm": bpm},
                             gpu=False, frac=(0.0, 0.6))
            tracks = []
            def gain(name, default=0.0):
                m = mixer.get(name) or {}
                return None if m.get("mute") else float(m.get("gain_db", default))
            names = [n for n in base_tracks if n not in ("original_lead", "original_reverb", "lead", "lead_fx", "backing")
                     and not n.startswith("cmp_")]
            for n in names:
                g = gain(n)
                if g is not None:
                    tracks.append({"path": base_tracks[n], "gain_db": g})
            for n, path in (("lead", lead_p), ("lead_fx", lead_w)):
                g = gain(n)
                if g is not None:
                    tracks.append({"path": path, "gain_db": g})
            if "backing" in base_tracks and s["backing"] != "mute":
                g = gain("backing")
                if g is not None:
                    tracks.append({"path": base_tracks["backing"], "gain_db": g})
            for n in ("original_reverb", "original_lead"):     # only when deliberately turned on in the mixer
                if n in base_tracks and (mixer.get(n) or {}).get("mute") is False:
                    tracks.append({"path": base_tracks[n], "gain_db": float(mixer[n].get("gain_db", 0))})
            mrep = self.call("mix", "separation", "mix", {"tracks": tracks, "output": os.path.join(folder, "mix.wav")},
                             gpu=False, frac=(0.6, 1.0))
            hit = self.finish("mix", key, {"vocal": vrep, "mix": mrep, "tracks": [os.path.basename(os.path.dirname(t["path"])) + "/" + os.path.basename(t["path"]) for t in tracks]})
        return {"key": key, "outputs": {"mix": os.path.join(folder, "mix.wav"), "lead_processed": os.path.join(folder, "lead_processed.wav"),
                                        "lead_wet": os.path.join(folder, "lead_wet.wav")}, "info": hit}

    def stage_master(self, s):
        mx = self.need("mix")
        ing = self.need("ingest")
        key = hkey("master", VERSIONS["master"], mx["key"], s["master"])
        folder = self.studio.cache_path("master", key)
        hit = self.cached("master", key, ["final.wav"])
        if not hit:
            os.makedirs(folder, exist_ok=True)
            rep = self.call("master", "separation", "master", {"input": mx["outputs"]["mix"], "output": os.path.join(folder, "final.wav"),
                                                                "params": s["master"], "reference": ing["outputs"]["mix"]}, gpu=False)
            peaks = self.call("master", "separation", "analyze", {"input": os.path.join(folder, "final.wav")}, gpu=False)
            with open(os.path.join(folder, "peaks.json"), "w") as f:
                json.dump(peaks.pop("peaks"), f)
            rep["analysis"] = peaks
            hit = self.finish("master", key, rep)
        return {"key": key, "outputs": {"final": os.path.join(folder, "final.wav")}, "info": hit}


def registry_voice_stamp(voice):
    """Size + mtime of the voice's .pth and .index, so replacing a voice file invalidates its conversions."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "song-pipeline"))
    import hankify_config as cfg
    out = []
    for path in (os.path.join(cfg.RVC_WEIGHTS_DIR, voice), os.path.join(cfg.RVC_INDICES_DIR, os.path.splitext(voice)[0] + ".index")):
        try:
            st = os.stat(path)
            out.append([os.path.basename(path), st.st_size, int(st.st_mtime)])
        except OSError:
            out.append([os.path.basename(path), None, None])
    return out
