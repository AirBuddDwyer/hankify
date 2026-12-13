#!/usr/bin/env python3
"""Hankify Web: a small network web UI for the song pipeline.

    ./run_webui.sh [--host 0.0.0.0] [--port 7860]

Drop songs on the page, pick a voice, get the cover back. Voices (.zip, or .pth + .index) can be
dropped on the same page. Each NVIDIA GPU runs one song at a time, so two cards work through the
queue two songs at once. Standard library only; it drives song-pipeline/pipeline.py exactly as the
desktop app does. There is no login: anyone who can reach the port can use it, so keep it on a
trusted network.

Microphone mode records a voice in the browser (or takes a voice memo) and converts just that: no
stems to split and no music to mix (pipeline.py --skip-stemming), then levels it into an MP3 under
<output_dir>/Recordings. Browsers only allow the microphone on an https:// page (or on localhost),
so the same port also speaks TLS with a self-signed certificate made on first start ("web_tls":
false in the config turns that off).

Each recording is kept as a clip (work/web/takes/<id>/): the original as it was made, its title and
tags, and an optional edit (the parts kept, plus cleanup: noise, rumble, long pauses, level). Edits
never touch the original; they render a new cut that later voices are made from. Every voice made
from a clip is a job that points back to it ("take").
"""
import argparse
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "song-pipeline"))
import hankify_config as cfg  # noqa: E402
import voice_import  # noqa: E402
sys.path.insert(0, os.path.join(REPO, "studio"))
import url_fetch  # noqa: E402

STATE_DIR = cfg.get("web_state_dir", os.path.join(os.path.dirname(cfg.RUNS_DIR), "web"))
UPLOAD_DIR = os.path.join(STATE_DIR, "uploads")
VOICE_DROP_DIR = os.path.join(STATE_DIR, "voice-uploads")
JOBS_FILE = os.path.join(STATE_DIR, "jobs.json")
TLS_DIR = os.path.join(STATE_DIR, "tls")
INTERMEDIATES = os.path.join(cfg.OUTPUT_DIR, "intermediates")
RECORDINGS_DIR = os.path.join(cfg.OUTPUT_DIR, "Recordings")
TAKES_DIR = os.path.join(STATE_DIR, "takes")
TAKES_FILE = os.path.join(STATE_DIR, "takes.json")

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".aiff", ".aif", ".weba"}
AUDIO_TYPES = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac", ".m4a": "audio/mp4",
               ".mp4": "audio/mp4", ".aac": "audio/aac", ".ogg": "audio/ogg", ".opus": "audio/ogg",
               ".webm": "audio/webm", ".weba": "audio/webm"}
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
VOICE_EXT = {".zip", ".pth", ".index"}
MAX_UPLOAD = 2 * 1024 ** 3
STAGE_RE = re.compile(r"^\[(\d)/(\d)\]\s*(.*)")
ID_RE = re.compile(r"^[0-9a-f]{12}$")

lock = threading.RLock()
wake = threading.Condition(lock)
jobs = {}            # id -> job dict (insertion order = age)
procs = {}           # id -> running Popen
gpus = []            # [{"index", "name", "job"}]
studio = None        # Song Studio (studio_api.StudioAPI) when its venv is installed
downloads = {}       # id -> a song/recording being fetched from a link (becomes a job with the same id)
takes = {}           # id -> clip: a recording, its tags and its edit (its voices are the jobs with this "take")
CLEANUP = ("denoise", "rumble", "pauses", "level")
MAX_JSON = 256 * 1024


# --- helpers ------------------------------------------------------------------------------------------
def clean_name(name):
    """A safe file name from whatever the browser sent."""
    name = os.path.basename(str(name).replace("\\", "/"))
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip().lstrip(".")
    return name[:180] or "file"


def list_voices():
    try:
        names = [f for f in os.listdir(cfg.RVC_WEIGHTS_DIR) if f.lower().endswith(".pth")]
    except OSError:
        names = []
    out = []
    for f in sorted(names, key=str.lower):
        stem = os.path.splitext(f)[0]
        out.append({"file": f, "name": stem,
                    "index": os.path.isfile(os.path.join(cfg.RVC_INDICES_DIR, stem + ".index"))})
    return out


def detect_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=20).stdout
        found = [line.split(",", 1) for line in out.splitlines() if "," in line]
        found = [{"index": a.strip(), "name": b.strip(), "job": None} for a, b in found]
    except (OSError, subprocess.SubprocessError):
        found = []
    only = cfg.get("web_gpus")        # e.g. "1" or "0,1": which cards the web UI may use
    if only is not None and str(only).strip() != "":
        keep = {x.strip() for x in str(only).split(",")}
        found = [g for g in found if g["index"] in keep]
    return found or [{"index": None, "name": "CPU", "job": None}]


def save_jobs():
    with lock:                                  # one writer at a time: they share the .tmp file
        data = [{k: v for k, v in j.items() if k != "log"} for j in jobs.values()]
        tmp = JOBS_FILE + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, JOBS_FILE)
        except OSError as e:
            print(f"couldn't save the song list: {e}", file=sys.stderr, flush=True)


def load_jobs():
    try:
        with open(JOBS_FILE) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return
    for j in data:
        if j.get("status") in ("queued", "running"):       # the server stopped mid-queue: pick it back up
            j.update(status="queued", stage="Waiting", step=0, gpu=None, started=None)
        j.setdefault("kind", "song")
        j["log"] = []
        jobs[j["id"]] = j
    # before takes were recorded, a recording run again kept its title: group those under the first one
    first = {}
    for j in sorted(jobs.values(), key=lambda j: j.get("created") or 0):
        key = (j["kind"], j["title"]) if j["kind"] == "voice" else j["id"]
        j.setdefault("take", first.setdefault(key, j["id"]))


def log_path(job_id):
    return os.path.join(UPLOAD_DIR, job_id, "log.txt")


def final_path(job):
    """Where the finished MP3 goes: songs in the output folder, voice recordings in its Recordings folder."""
    folder = RECORDINGS_DIR if job.get("kind") == "voice" else cfg.OUTPUT_DIR
    return os.path.join(folder, job["out_name"] + ".mp3")


def unique_out_name(base):
    with lock:
        taken = {j["out_name"] for j in jobs.values()}
    name, n = base, 2
    while name in taken or any(os.path.exists(os.path.join(d, name + ".mp3")) for d in (cfg.OUTPUT_DIR, RECORDINGS_DIR)):
        name, n = f"{base} {n}", n + 1
    return name


def new_job(src, title, voice, pitch, backing, index_rate, kind="song", take=None, extra=None):
    """kind "song": separate, convert, mix. kind "voice": the file is just a voice (a recording): convert it.
    take: the job this one was run again from (its first one), so a recording's versions stay together."""
    voice_name = os.path.splitext(voice)[0]
    label = f"{title} ({voice_name}" + (f", {pitch:+d}" if pitch else "") + ")"
    job = {
        "id": os.path.basename(os.path.dirname(src)), "title": title, "src": src, "kind": kind,
        "take": take or os.path.basename(os.path.dirname(src)),
        "voice": voice, "voice_name": voice_name, "pitch": pitch, "backing": backing and kind == "song",
        "index_rate": index_rate, "out_name": unique_out_name(re.sub(r'[\\/:*?"<>|]', "_", label)),
        "status": "queued", "stage": "Waiting", "step": 0, "steps": 2 if kind == "voice" else 3, "gpu": None,
        "created": time.time(), "started": None, "finished": None, "output": None, "error": None, "log": [],
    }
    job.update(extra or {})
    with wake:
        jobs[job["id"]] = job
        wake.notify_all()
    save_jobs()
    return job


def public(job):
    out = {k: job[k] for k in ("id", "title", "voice_name", "pitch", "backing", "index_rate", "status", "stage",
                               "step", "steps", "gpu", "created", "started", "finished", "error")}
    out["kind"] = job.get("kind", "song")
    out["take"] = job.get("take") or job["id"]
    out["voice"] = job["voice"]
    out["rev"] = job.get("rev", 0)                     # which cut of the clip it was made from
    out["order"] = job.get("order", job["created"])     # a remade voice keeps the place of the one it replaces
    out["remaking"] = bool(job.get("remaking"))
    out["file"] = os.path.basename(job["output"]) if job.get("output") else None
    out["rerunnable"] = os.path.isfile(job["src"])
    return out


# --- the queue ----------------------------------------------------------------------------------------
def job_log(job, line):
    job["log"].append(line)
    del job["log"][:-400]
    try:
        with open(log_path(job["id"]), "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def to_audio(job):
    """Videos: pull the soundtrack out first (the pipeline wants an audio file)."""
    src = job["src"]
    if os.path.splitext(src)[1].lower() not in VIDEO_EXT:
        return src
    out = os.path.splitext(src)[0] + ".flac"
    if not os.path.isfile(out):
        job_log(job, "Extracting the audio from the video...")
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vn", "-c:a", "flac", out],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError("couldn't read the audio from this video:\n" + r.stderr.strip())
    return out


def stream(job, cmd, env):
    """Run the pipeline, feeding its output into the job's log and progress. Returns (exit code, last lines)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                            start_new_session=True)
    with lock:
        procs[job["id"]] = proc
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        m = STAGE_RE.match(line)
        with lock:
            job_log(job, line)
            if m:
                job["step"], job["steps"] = int(m.group(1)), int(m.group(2))
                job["stage"] = m.group(3).split("(")[0].strip().rstrip(".") or "Working"
        tail = (tail + [line])[-25:]
    proc.wait()
    with lock:
        procs.pop(job["id"], None)
    return proc.returncode, tail


def run_job(job, gpu):
    env = dict(os.environ, PYTHONUNBUFFERED="1", HANKIFIER_FREE_GPU="0")
    if gpu["index"] is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu["index"]
    if job.get("kind") == "voice":
        return run_voice_job(job, env)
    try:
        song = to_audio(job)
    except RuntimeError as e:
        return False, str(e)
    cmd = [cfg.UVR_PYTHON, cfg.PIPELINE_SCRIPT, song,
           "--voice", job["voice"], "--outdir", cfg.OUTPUT_DIR, "--out-name", job["out_name"],
           "--f0-up-key", str(job["pitch"]), "--index-rate", str(job["index_rate"]),
           "--intermediates-dir", INTERMEDIATES, "--keep-intermediates"]
    if job["backing"]:
        cmd.append("--split-backing-vocals")
    code, tail = stream(job, cmd, env)
    out = final_path(job)
    if code == 0 and os.path.isfile(out):
        job["output"] = out
        return True, None
    return False, "\n".join(tail) or f"pipeline exited with code {code}"


def ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", *args],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.returncode, r.stderr


def level_to_mp3(src, dest, job):
    """Two-pass loudness normalisation to -16 LUFS (a quiet laptop mic comes back at a normal level), as an MP3."""
    target = "I=-16:TP=-1.5:LRA=11"
    code, err = ffmpeg("-i", src, "-af", f"loudnorm={target}:print_format=json", "-f", "null", "-")
    norm = f"loudnorm={target}"
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err) if code == 0 else None
    if m:
        try:
            meas = json.loads(m.group(0))
            if all(re.match(r"^-?[\d.]+$", str(meas[k])) for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")):
                norm += (f":measured_I={meas['input_i']}:measured_TP={meas['input_tp']}"
                         f":measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}"
                         f":offset={meas['target_offset']}:linear=true")
        except (ValueError, KeyError):
            pass                              # silence or a too-short clip: one-pass loudnorm still copes
    tmp = dest + ".part"
    code, err = ffmpeg("-i", src, "-af", norm, "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "320k",
                       "-metadata", f"title={job['title']}", "-metadata", f"artist={job['voice_name']}",
                       "-f", "mp3", tmp)
    if code != 0:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return err.strip()[-2000:] or f"ffmpeg exited with code {code}"
    os.replace(tmp, dest)
    return None


encode_lock = threading.Lock()


def original_mp3(job):
    """The recording as it was made, as an MP3 any player opens (browsers record WebM, Ogg or M4A).
    Not levelled or processed. Made the first time someone asks, kept next to the upload. None if it can't be."""
    src = job["src"]
    if os.path.splitext(src)[1].lower() == ".mp3":
        return src
    out = os.path.join(os.path.dirname(src), ".original.mp3")     # uploads never start with "."
    with encode_lock:
        if not os.path.isfile(out):
            code, err = ffmpeg("-i", src, "-vn", "-c:a", "libmp3lame", "-b:a", "320k",
                               "-metadata", f"title={job['title']} (original)", "-f", "mp3", out + ".part")
            if code != 0:
                print(f"couldn't make the original MP3 for {job['id']}: {err.strip()[-500:]}", file=sys.stderr, flush=True)
                try:
                    os.remove(out + ".part")
                except OSError:
                    pass
                return None
            os.replace(out + ".part", out)
    return out


def run_voice_job(job, env):
    """A voice on its own (a recording, a voice memo): nothing to separate and nothing to mix back in.
    RVC converts it directly (pipeline.py --skip-stemming), then it is levelled and saved as an MP3."""
    work = os.path.dirname(job["src"])
    take = os.path.join(work, ".take.wav")           # uploads never start with "." (clean_name), so no clash
    outdir = os.path.join(work, ".converted")
    try:
        with lock:
            job_log(job, "Reading the recording...")
        code, err = ffmpeg("-i", job["src"], "-vn", "-ac", "1", "-c:a", "pcm_s16le", take)
        if code != 0:
            return False, "couldn't read this recording:\n" + err.strip()[-2000:]
        cmd = [cfg.UVR_PYTHON, cfg.PIPELINE_SCRIPT, take, "--skip-stemming",
               "--voice", job["voice"], "--outdir", outdir, "--out-name", job["out_name"],
               "--f0-up-key", str(job["pitch"]), "--index-rate", str(job["index_rate"])]
        code, tail = stream(job, cmd, env)
        converted = os.path.join(outdir, job["out_name"] + " (Converted Vocal).wav")
        if code != 0 or not os.path.isfile(converted):
            return False, "\n".join(tail) or f"pipeline exited with code {code}"
        if job.get("cancel"):
            return False, None
        with lock:
            job.update(step=2, stage="Finishing")
            job_log(job, "[2/2] Levelling and saving the MP3...")
        out = final_path(job)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        error = level_to_mp3(converted, out, job)
        if error:
            return False, "couldn't save the MP3:\n" + error
        job["output"] = out
        return True, None
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
        try:
            os.remove(take)
        except OSError:
            pass


def sweep(job):
    """What a cancelled or crashed pipeline leaves behind: its scratch folder, and stale mix temp folders."""
    try:
        for name in os.listdir(cfg.RUNS_DIR):
            if name[16:] == job["out_name"] and re.match(r"\d{8}-\d{6}-", name):
                shutil.rmtree(os.path.join(cfg.RUNS_DIR, name), ignore_errors=True)
        for name in os.listdir(cfg.OUTPUT_DIR):
            path = os.path.join(cfg.OUTPUT_DIR, name)
            if name.startswith("combine_new_") and time.time() - os.path.getmtime(path) > 3600:
                shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def next_queued():
    """Oldest waiting job, but a voice recording (seconds of work) goes ahead of waiting songs."""
    waiting = [j for j in jobs.values() if j["status"] == "queued"]
    return next((j for j in waiting if j.get("kind") == "voice"), waiting[0] if waiting else None)


def worker(gpu):
    while True:
        with wake:
            job = next_queued()
            while job is None:
                wake.wait()
                job = next_queued()
            job.update(status="running", stage="Starting", step=0, gpu=gpu["index"], started=time.time(),
                       error=None, finished=None)
            gpu["job"] = job["id"]
        save_jobs()
        held = False
        try:
            if studio is not None and gpu["index"] is not None:     # one thing per GPU: wait for a studio step
                with lock:
                    job.update(stage="Waiting for the studio")
                held = studio.sched.hold_for_job(gpu["index"], f"job:{job['id']}")
                with lock:
                    job.update(stage="Starting")
            ok, error = run_job(job, gpu)
        except Exception as e:  # noqa: BLE001 - a broken job must not take the worker down
            ok, error = False, f"{type(e).__name__}: {e}"
        finally:
            if held:
                studio.sched.release(gpu["index"])
        with lock:
            gpu["job"] = None
            job["finished"] = time.time()
            if job.get("cancel"):
                job.update(status="cancelled", stage="Cancelled", error=None)
            elif ok:
                job.update(status="done", stage="Done", step=job["steps"])
            else:
                job.update(status="failed", stage="Failed", error=error)
            job.pop("cancel", None)
            gone = job.pop("delete", None)
            old = jobs.get(job.pop("replaces", None) or "")
            if old and job["status"] != "done":
                old.pop("remaking", None)             # the remake didn't work: keep the old voice, allow another try
            if job["status"] != "done" or (old and old["status"] in ("queued", "running")):
                old = None
        sweep(job)
        if gone:
            forget(job)
        if old:                               # a voice remade from a new cut: drop the one made from the old cut
            forget(old)
        save_jobs()


def cancel(job):
    with lock:
        if job["status"] == "queued":
            job.update(status="cancelled", stage="Cancelled", finished=time.time())
            return
        if job["status"] != "running":
            return
        job["cancel"] = True
        proc = procs.get(job["id"])
    if proc:
        # Ctrl-C first so the pipeline tidies its scratch folder; its stages die with it.
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            return

        def make_sure():
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        threading.Thread(target=make_sure, daemon=True).start()


def forget(job):
    """Drop a job from the list, with its upload, its kept stems and its finished MP3."""
    with lock:
        jobs.pop(job["id"], None)
    shutil.rmtree(os.path.join(UPLOAD_DIR, job["id"]), ignore_errors=True)
    shutil.rmtree(os.path.join(INTERMEDIATES, job["out_name"]), ignore_errors=True)
    if job.get("output"):
        try:
            os.remove(job["output"])
        except OSError:
            pass


# --- songs from links -----------------------------------------------------------------------------------
def public_download(d):
    return {k: d.get(k) for k in ("id", "url", "title", "kind", "progress", "message", "error", "started")}


def fetch_song(d, settings):
    """Background: get the audio of a link, then queue it exactly like an uploaded file."""
    folder = os.path.join(UPLOAD_DIR, d["id"])
    try:
        meta = url_fetch.probe(d["url"])
        d["title"] = meta["title"]
        path, meta = url_fetch.download(meta["url"], folder, cancel=d["cancel"],
                                        progress=lambda f, m: d.update(progress=round(f, 3), message=m))
        title = clean_name(re.sub(r'[\\/:*?"<>|]', "_", meta["title"]))[:150] or "song"
        dest = os.path.join(folder, title + os.path.splitext(path)[1])
        os.replace(path, dest)
        if d["kind"] == "voice":
            new_take(dest, title, d["id"])
        new_job(dest, title, *settings, kind=d["kind"], take=d["id"], extra={"rev": 0, "source_url": meta["url"]})
        with lock:
            downloads.pop(d["id"], None)
    except Exception as e:  # noqa: BLE001 - shown on the card until dismissed
        shutil.rmtree(folder, ignore_errors=True)
        with lock:
            if d["cancel"].is_set():
                downloads.pop(d["id"], None)
            else:
                d.update(error=str(e) if isinstance(e, url_fetch.FetchError) else f"{type(e).__name__}: {e}", message=None)


# --- clips (recordings) -------------------------------------------------------------------------------
def save_takes():
    with lock:
        data = list(takes.values())
        tmp = TAKES_FILE + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, TAKES_FILE)
        except OSError as e:
            print(f"couldn't save the recordings list: {e}", file=sys.stderr, flush=True)


def link_or_copy(src, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def probe_duration(path):
    """Length in seconds. Browser recordings often don't say, so decode them when ffprobe can't tell."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=60)
        d = float(r.stdout.strip())
        if d > 0:
            return round(d, 3)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-f", "null", "-progress", "pipe:1",
                            "-nostats", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=600)
        us = [int(x.split("=", 1)[1]) for x in r.stdout.split() if x.startswith("out_time_us=") and x[12:].isdigit()]
        return round(us[-1] / 1e6, 3) if us and us[-1] > 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def measure(take):
    if take.get("duration") is None and take.get("original") and os.path.isfile(take["original"]):
        d = probe_duration(take["original"])
        with lock:
            take["duration"] = d
        save_takes()


def new_take(src, title, take_id, created=None, loading=False):
    """Keep the recording as a clip of its own: its voices can come and go, the original stays."""
    dest = os.path.join(TAKES_DIR, take_id, "original" + os.path.splitext(src)[1].lower())
    link_or_copy(src, dest)
    take = {"id": take_id, "title": title, "tags": [], "created": created or time.time(), "original": dest,
            "duration": None, "edit": None, "cut": None, "cut_duration": None, "rev": 0, "last_rev": 0}
    with lock:
        takes[take_id] = take
    save_takes()
    if not loading:
        threading.Thread(target=measure, args=(take,), daemon=True).start()
    return take


def load_takes():
    try:
        with open(TAKES_FILE) as f:
            for t in json.load(f):
                takes[t["id"]] = t
    except (OSError, ValueError):
        pass
    # recordings made before clips were kept on their own: make a clip from the oldest copy of each
    groups = {}
    for j in jobs.values():
        if j.get("kind") == "voice":
            groups.setdefault(j.get("take") or j["id"], []).append(j)
    for tid, js in groups.items():
        if tid in takes:
            continue
        js.sort(key=lambda j: j.get("created") or 0)
        src = next((j["src"] for j in js if os.path.isfile(j["src"])), None)
        if src:
            new_take(src, js[0]["title"], tid, created=js[0].get("created"), loading=True)
        else:
            takes[tid] = {"id": tid, "title": js[0]["title"], "tags": [], "created": js[0].get("created") or 0,
                          "original": None, "duration": None, "edit": None, "cut": None, "cut_duration": None,
                          "rev": 0, "last_rev": 0}
    save_takes()
    missing = [t for t in takes.values() if t.get("duration") is None]
    if missing:                               # one at a time, in the background
        threading.Thread(target=lambda: [measure(t) for t in missing], daemon=True).start()


def take_source(take):
    """What a new voice is made from: the edited cut if there is one, else the original."""
    for path in (take.get("cut"), take.get("original")):
        if path and os.path.isfile(path):
            return path
    return None


def public_take(t):
    return {"id": t["id"], "title": t["title"], "tags": t.get("tags", []), "created": t.get("created"),
            "duration": t.get("duration"), "cut_duration": t.get("cut_duration") if t.get("cut") else None,
            "rev": t.get("rev", 0), "edit": t.get("edit"), "edited": bool(t.get("cut")),
            "original": bool(t.get("original") and os.path.isfile(t["original"]))}


def clean_title(value):
    title = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", "", str(value))).strip()
    return title[:120]


def clean_tags(values):
    out, seen = [], set()
    for v in values if isinstance(values, list) else []:
        tag = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f,#]", "", str(v))).strip()[:32]
        if tag and tag.lower() not in seen:
            seen.add(tag.lower())
            out.append(tag)
    return out[:20]


def clean_edit(body, duration):
    """The parts to keep (seconds into the original, sorted, merged) and the cleanup switches. ValueError if empty."""
    raw = body.get("keep")
    if not isinstance(raw, list) or not raw or len(raw) > 500:
        raise ValueError("nothing to keep")
    segs = []
    for pair in raw:
        a, b = max(0.0, float(pair[0])), float(pair[1])
        if duration:
            b = min(duration, b)
        if b - a >= 0.05:
            segs.append([a, b])
    segs.sort()
    keep = []
    for a, b in segs:
        if keep and a <= keep[-1][1] + 0.01:
            keep[-1][1] = max(keep[-1][1], b)
        else:
            keep.append([a, b])
    if sum(b - a for a, b in keep) < 0.3:
        raise ValueError("keep at least a third of a second")
    edit = {"keep": [[round(a, 3), round(b, 3)] for a, b in keep]}
    for k in CLEANUP:
        edit[k] = bool(body.get(k))
    return edit


def is_noop(edit, duration):
    k = edit["keep"]
    return (len(k) == 1 and k[0][0] <= 0.01 and duration and k[0][1] >= duration - 0.01
            and not any(edit[c] for c in CLEANUP))


def edit_graph(edit):
    """ffmpeg filter graph: cut out what isn't kept (tiny fades so the joins don't click), then the cleanup."""
    keep, n = edit["keep"], len(edit["keep"])
    head = "[0:a]aresample=48000,aformat=channel_layouts=mono"
    parts = [head + (f",asplit={n}" + "".join(f"[i{i}]" for i in range(n)) if n > 1 else "[i0]")]
    for i, (a, b) in enumerate(keep):
        d = b - a
        f = min(0.01, d / 4)
        parts.append(f"[i{i}]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d={f:.4f},afade=t=out:st={d - f:.4f}:d={f:.4f}[s{i}]")
    chain = "".join(f"[s{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1"
    if edit.get("rumble"):
        chain += ",highpass=f=80:poles=2"
    if edit.get("denoise"):
        chain += ",afftdn=nr=14:nf=-40:tn=1"
    if edit.get("pauses"):
        chain += ",silenceremove=stop_periods=-1:stop_duration=0.6:stop_threshold=-42dB:stop_silence=0.3"
    if edit.get("level"):
        chain += ",loudnorm=I=-18:TP=-1.5:LRA=9"
    parts.append(chain + ",aresample=48000[out]")
    return ";".join(parts)


def render_edit(take, edit, dest):
    """Render the edit of the original to a WAV. Returns an error message, or None."""
    code, err = ffmpeg("-i", take["original"], "-filter_complex", edit_graph(edit), "-map", "[out]",
                       "-c:a", "pcm_s16le", "-f", "wav", dest + ".part")
    if code != 0:
        try:
            os.remove(dest + ".part")
        except OSError:
            pass
        return err.strip()[-1500:] or "ffmpeg failed"
    os.replace(dest + ".part", dest)
    return None


def cached_audio(take, which):
    """An MP3 of the original or of the current cut (made once, kept in the clip's folder), or None."""
    src = take.get("original") if which == "original" else take.get("cut")
    if not src or not os.path.isfile(src):
        return None
    if which == "original" and os.path.splitext(src)[1] == ".mp3":
        return src
    out = os.path.join(TAKES_DIR, take["id"], ".original.mp3" if which == "original" else f".cut-{take['rev']}.mp3")
    with encode_lock:
        if not os.path.isfile(out):
            code, err = ffmpeg("-i", src, "-vn", "-c:a", "libmp3lame", "-b:a", "256k", "-metadata",
                               f"title={take['title']} ({which})", "-f", "mp3", out + ".part")
            if code != 0:
                print(f"couldn't make the {which} MP3 for {take['id']}: {err.strip()[-400:]}", file=sys.stderr, flush=True)
                return None
            os.replace(out + ".part", out)
    return out


def wave_file(take):
    """The original as a small exact WAV (24 kHz mono) for the editor's waveform and playback."""
    src = take.get("original")
    if not src or not os.path.isfile(src):
        return None
    out = os.path.join(TAKES_DIR, take["id"], ".wave.wav")
    with encode_lock:
        if not os.path.isfile(out):
            code, _ = ffmpeg("-i", src, "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", "-f", "wav", out + ".part")
            if code != 0:
                return None
            os.replace(out + ".part", out)
    return out


def make_version(take, voice, pitch, index_rate, replaces=None):
    """A new voice for the clip, made from its current cut. Returns the job, or None if there is nothing to convert."""
    src = take_source(take)
    if not src:
        return None
    job_id = uuid.uuid4().hex[:12]
    name = clean_name(re.sub(r'[\\/:*?"<>|]', "_", take["title"]) + os.path.splitext(src)[1])
    dest = os.path.join(UPLOAD_DIR, job_id, name)
    link_or_copy(src, dest)
    extra = {"rev": take.get("rev", 0)}
    if replaces:
        extra.update(replaces=replaces["id"], order=replaces.get("order", replaces["created"]))
    return new_job(dest, take["title"], voice, pitch, False, index_rate, kind="voice", take=take["id"], extra=extra)


def take_jobs(take):
    with lock:
        return [j for j in jobs.values() if j.get("kind") == "voice" and (j.get("take") or j["id"]) == take["id"]]


def remake_stale(take):
    """Re-make every finished (or failed) voice of the clip that was made from another cut. Returns how many."""
    n = 0
    for j in take_jobs(take):
        if j["status"] in ("done", "failed") and j.get("rev", 0) != take.get("rev", 0) and not j.get("remaking"):
            if os.path.isfile(os.path.join(cfg.RVC_WEIGHTS_DIR, j["voice"])):
                if make_version(take, j["voice"], j["pitch"], j["index_rate"], replaces=j):
                    j["remaking"] = True
                    n += 1
    save_jobs()
    return n


def delete_take(take):
    for j in take_jobs(take):
        with lock:
            running = j["status"] == "running"
            if running:
                j["delete"] = True
        if running:
            cancel(j)
        else:
            if j["status"] == "queued":
                cancel(j)
            forget(j)
    with lock:
        takes.pop(take["id"], None)
    shutil.rmtree(os.path.join(TAKES_DIR, take["id"]), ignore_errors=True)
    save_takes()
    save_jobs()


# --- HTTP ---------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HankifyWeb"

    def log_message(self, fmt, *args):
        pass

    # -- plumbing
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def fail(self, code, message):
        self.close_connection = True          # the request body may not have been read
        self.send_json({"error": message}, code)

    def receive(self, dest):
        """Stream the request body to dest. Returns False (and answers) if it can't."""
        try:
            length = int(self.headers.get("Content-Length") or -1)
        except ValueError:
            length = -1
        if length < 0:
            self.fail(411, "missing Content-Length")
            return False
        if length > MAX_UPLOAD:
            self.fail(413, "that file is too big")
            return False
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        left = length
        try:
            with open(dest + ".part", "wb") as f:
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        raise ConnectionError("upload cut short")
                    f.write(chunk)
                    left -= len(chunk)
            os.replace(dest + ".part", dest)
        except (OSError, ConnectionError):
            try:
                os.remove(dest + ".part")
            except OSError:
                pass
            self.close_connection = True
            return False
        return True

    def send_file(self, path, ctype, download_name=None):
        try:
            size = os.path.getsize(path)
            f = open(path, "rb")
        except OSError:
            return self.fail(404, "file not found")
        start, end, code = 0, size - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                f.close()
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        with f:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download_name:
                quoted = urllib.parse.quote(download_name)
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quoted}")
            self.end_headers()
            f.seek(start)
            left = end - start + 1
            try:
                while left:
                    chunk = f.read(min(left, 1 << 18))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    def route(self):
        url = urllib.parse.urlsplit(self.path)
        query = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        return [urllib.parse.unquote(p) for p in url.path.split("/") if p], query

    def job_or_404(self, job_id):
        job = jobs.get(job_id)
        if job is None:
            self.fail(404, "no such song")
        return job

    def studio_route(self, method, parts, query):
        if len(parts) < 2 or parts[:2] != ["api", "studio"]:
            return False
        if studio is None:
            self.fail(503, "Song Studio isn't installed (it needs the studio venv: see docs/studio.md)")
            return True
        if studio.handle(self, method, parts[2:], query) is False:
            self.fail(404, "not found")
        return True

    # -- GET
    def do_GET(self):
        parts, query = self.route()
        if self.studio_route("GET", parts, query):
            return
        if not parts:
            return self.send_file(os.path.join(HERE, "index.html"), "text/html; charset=utf-8")
        if parts in (["studio.js"], ["studio.css"]):
            return self.send_file(os.path.join(HERE, parts[0]), "text/javascript; charset=utf-8" if parts[0].endswith(".js")
                                  else "text/css; charset=utf-8")
        if parts == ["api", "state"]:
            with lock:
                state = {
                    "voices": list_voices(),
                    "jobs": [public(j) for j in reversed(list(jobs.values()))],
                    "downloads": [public_download(d) for d in downloads.values()],
                    "takes": [public_take(t) for t in takes.values()],
                    "gpus": [{"name": g["name"], "busy": g["job"] is not None} for g in gpus],
                    "now": time.time(),
                }
            return self.send_json(state)
        if len(parts) == 4 and parts[:2] == ["api", "jobs"]:
            job = self.job_or_404(parts[2])
            if job is None:
                return
            if parts[3] == "log":
                with lock:
                    lines = list(job["log"])
                if not lines:
                    try:
                        with open(log_path(job["id"])) as f:
                            lines = f.read().splitlines()[-400:]
                    except OSError:
                        pass
                return self.send_json({"log": lines, "error": job.get("error")})
            if parts[3] == "audio" and job.get("output"):
                name = os.path.basename(job["output"]) if "download" in query else None
                take = takes.get(job.get("take") or "")
                if name and take and job.get("kind") == "voice":
                    name = f"{take['title']} ({job['voice_name']}).mp3"
                return self.send_file(job["output"], "audio/mpeg", name)
            if parts[3] == "source" and job.get("kind") == "voice":       # the recording as it was made
                if not os.path.isfile(job["src"]):
                    return self.fail(404, "the original recording is gone")
                path = original_mp3(job)
                if path is None:
                    return self.fail(500, "couldn't read the original recording")
                name = f"{job['title']} (original).mp3" if "download" in query else None
                return self.send_file(path, "audio/mpeg", name)
        if len(parts) == 4 and parts[:2] == ["api", "takes"]:
            take = self.take_or_404(parts[2])
            if take is None:
                return
            if parts[3] == "audio":
                which = "edited" if query.get("which") == "edited" else "original"
                path = cached_audio(take, which)
                if path is None:
                    return self.fail(404, f"there is no {which} recording")
                name = f"{take['title']} ({which}).mp3" if "download" in query else None
                return self.send_file(path, "audio/mpeg", name)
            if parts[3] == "wave":
                path = wave_file(take)
                return self.send_file(path, "audio/wav") if path else self.fail(404, "the original recording is gone")
        self.fail(404, "not found")

    # -- POST
    def do_POST(self):
        parts, query = self.route()
        if self.studio_route("POST", parts, query):
            return
        if parts == ["api", "songs"]:
            return self.post_song(query)
        if parts == ["api", "songs", "from-url"]:
            return self.post_song_url(query)
        if parts == ["api", "voices", "upload"]:
            return self.post_voice_file(query)
        if parts == ["api", "voices", "import"]:
            return self.post_voice_import(query)
        if len(parts) == 4 and parts[:2] == ["api", "jobs"]:
            job = self.job_or_404(parts[2])
            if job is None:
                return
            if parts[3] == "cancel":
                cancel(job)
                save_jobs()
                return self.send_json({"ok": True})
            if parts[3] == "rerun":
                return self.post_rerun(job, query)
        if len(parts) in (3, 4) and parts[:2] == ["api", "takes"]:
            take = self.take_or_404(parts[2])
            if take is None:
                return
            what = parts[3] if len(parts) == 4 else ""
            if what == "":
                return self.post_take(take)
            if what == "versions":
                return self.post_version(take, query)
            if what in ("edit", "preview"):
                return self.post_edit(take, preview=what == "preview")
        self.fail(404, "not found")

    def take_or_404(self, take_id):
        take = takes.get(take_id)
        if take is None:
            self.fail(404, "no such recording")
        return take

    def read_json(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 < length <= MAX_JSON:
            self.fail(400, "expected a JSON body")
            return None
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            self.fail(400, "bad JSON")
            return None
        if not isinstance(body, dict):
            self.fail(400, "bad JSON")
            return None
        return body

    def post_take(self, take):
        """Rename a clip or set its tags."""
        body = self.read_json()
        if body is None:
            return
        with lock:
            if "title" in body:
                title = clean_title(body["title"])
                if not title:
                    return self.fail(400, "a recording needs a name")
                take["title"] = title
            if "tags" in body:
                take["tags"] = clean_tags(body["tags"])
        save_takes()
        self.send_json(public_take(take))

    def post_version(self, take, query):
        settings = self.settings(query)
        if settings is None:
            return
        voice, pitch, _, index_rate = settings
        old = jobs.get(query.get("replaces", ""))        # "update": re-make that voice from the current cut
        if old is not None and ((old.get("take") or old["id"]) != take["id"] or old["status"] in ("queued", "running")):
            old = None
        job = make_version(take, voice, pitch, index_rate, replaces=old)
        if job is None:
            return self.fail(410, "the recording is gone")
        if old is not None:
            old["remaking"] = True
            save_jobs()
        self.send_json(public(job))

    def post_edit(self, take, preview=False):
        """Save an edit (render the new cut; remake=true re-makes the voices from it), revert=true to go back
        to the original, or preview: render the edit and send it back without keeping anything."""
        body = self.read_json()
        if body is None:
            return
        if not take.get("original") or not os.path.isfile(take["original"]):
            return self.fail(410, "the original recording is gone")
        if take.get("duration") is None:
            measure(take)
        revert = bool(body.get("revert"))
        if revert and preview:
            return self.fail(400, "nothing to preview")
        if not revert:
            try:
                edit = clean_edit(body, take.get("duration"))
            except (ValueError, TypeError, IndexError) as e:
                return self.fail(400, str(e) if isinstance(e, ValueError) else "bad edit")
            revert = is_noop(edit, take.get("duration")) and not preview
        folder = os.path.join(TAKES_DIR, take["id"])
        if preview:
            out = os.path.join(folder, f".preview-{uuid.uuid4().hex[:8]}.wav")
            error = render_edit(take, edit, out)
            if error:
                return self.fail(500, "couldn't render the edit:\n" + error)
            try:
                return self.send_file(out, "audio/wav")
            finally:
                try:
                    os.remove(out)
                except OSError:
                    pass
        old_cut = take.get("cut")
        if revert:
            with lock:
                take.update(edit=None, cut=None, cut_duration=None, rev=0)
        else:
            rev = take.get("last_rev", 0) + 1
            out = os.path.join(folder, f"cut-{rev}.wav")
            error = render_edit(take, edit, out)
            if error:
                return self.fail(500, "couldn't render the edit:\n" + error)
            with lock:
                take.update(edit=edit, cut=out, cut_duration=probe_duration(out), rev=rev, last_rev=rev)
        if old_cut and old_cut != take.get("cut"):         # voices made from it have their own copy
            for f in (old_cut, os.path.join(folder, ".cut-" + os.path.basename(old_cut)[4:-4] + ".mp3")):
                try:
                    os.remove(f)
                except OSError:
                    pass
        save_takes()
        remade = remake_stale(take) if body.get("remake") else 0
        self.send_json(dict(public_take(take), remade=remade))

    def settings(self, query):
        """(voice, pitch, backing, index_rate) from the query, or None after answering with the problem."""
        voice = query.get("voice", "")
        if voice not in {v["file"] for v in list_voices()}:
            self.fail(400, "pick a voice first")
            return None
        try:
            pitch = max(-24, min(24, int(query.get("pitch", 0))))
            index_rate = max(0.0, min(1.0, float(query.get("index_rate", 0.75))))
        except ValueError:
            self.fail(400, "bad settings")
            return None
        return voice, pitch, query.get("backing") == "1", index_rate

    def post_song(self, query):
        """A song (kind=song, the default) or a bare voice to convert on its own (kind=voice: a recording)."""
        kind = "voice" if query.get("kind") == "voice" else "song"
        name = clean_name(query.get("name", "recording" if kind == "voice" else "song"))
        if os.path.splitext(name)[1].lower() not in AUDIO_EXT | VIDEO_EXT:
            return self.fail(400, f"{name}: not a {'recording' if kind == 'voice' else 'song'} I can read")
        settings = self.settings(query)
        if settings is None:
            return
        job_id = uuid.uuid4().hex[:12]
        dest = os.path.join(UPLOAD_DIR, job_id, name)
        if not self.receive(dest):
            shutil.rmtree(os.path.dirname(dest), ignore_errors=True)
            return
        title = os.path.splitext(name)[0]
        if kind == "voice":
            new_take(dest, title, job_id)
        job = new_job(dest, title, *settings, kind=kind, take=job_id, extra={"rev": 0})
        self.send_json(public(job))

    def post_song_url(self, query):
        """A song (or, kind=voice, a recording) from a YouTube or other link: fetched in the background."""
        kind = "voice" if query.get("kind") == "voice" else "song"
        try:
            url = url_fetch.check_url(query.get("url", ""))
        except url_fetch.FetchError as e:
            return self.fail(400, str(e))
        settings = self.settings(query)
        if settings is None:
            return
        d = {"id": uuid.uuid4().hex[:12], "url": url, "title": None, "kind": kind, "progress": 0.0,
             "message": "looking up the link", "error": None, "started": time.time(), "cancel": threading.Event()}
        with lock:
            downloads[d["id"]] = d
        threading.Thread(target=fetch_song, args=(d, settings), daemon=True).start()
        self.send_json(public_download(d))

    def post_rerun(self, job, query):
        settings = self.settings(query)
        if settings is None:
            return
        take = takes.get(job.get("take") or "") if job.get("kind") == "voice" else None
        if take is not None:
            voice, pitch, _, index_rate = settings
            new = make_version(take, voice, pitch, index_rate)
            return self.send_json(public(new)) if new else self.fail(410, "the recording is gone")
        if not os.path.isfile(job["src"]):
            return self.fail(410, "the original upload is gone")
        job_id = uuid.uuid4().hex[:12]
        dest = os.path.join(UPLOAD_DIR, job_id, os.path.basename(job["src"]))
        os.makedirs(os.path.dirname(dest))
        try:
            os.link(job["src"], dest)
        except OSError:
            shutil.copy2(job["src"], dest)
        self.send_json(public(new_job(dest, job["title"], *settings, kind=job.get("kind", "song"),
                                      take=job.get("take") or job["id"])))

    def post_voice_file(self, query):
        name = clean_name(query.get("name", ""))
        batch = query.get("batch", "")
        if os.path.splitext(name)[1].lower() not in VOICE_EXT or not ID_RE.match(batch):
            return self.fail(400, f"{name}: not a voice file (.zip, .pth, .index)")
        if self.receive(os.path.join(VOICE_DROP_DIR, batch, name)):
            self.send_json({"ok": True})

    def post_voice_import(self, query):
        batch = query.get("batch", "")
        folder = os.path.join(VOICE_DROP_DIR, batch)
        if not ID_RE.match(batch) or not os.path.isdir(folder):
            return self.fail(400, "nothing to import")
        try:
            results, problems = voice_import.import_paths([folder])
        except Exception as e:  # noqa: BLE001 - report a bad zip instead of dying
            results, problems = [], [f"{type(e).__name__}: {e}"]
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        self.send_json({"voices": [os.path.splitext(r["voice"])[0] for r in results],
                        "added": [os.path.splitext(r["voice"])[0] for r in results if r["status"] == "installed"],
                        "problems": problems})

    # -- DELETE
    def do_DELETE(self):
        parts, query = self.route()
        if self.studio_route("DELETE", parts, query):
            return
        if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            job = self.job_or_404(parts[2])
            if job is None:
                return
            with lock:
                running = job["status"] == "running"
                if running:
                    job["delete"] = True      # the worker drops it once the pipeline has stopped
            if running:
                cancel(job)
            else:
                forget(job)
            save_jobs()
            return self.send_json({"ok": True})
        if len(parts) == 3 and parts[:2] == ["api", "takes"]:
            take = self.take_or_404(parts[2])
            if take is None:
                return
            delete_take(take)
            return self.send_json({"ok": True})
        if len(parts) == 3 and parts[:2] == ["api", "downloads"]:
            with lock:
                d = downloads.get(parts[2])
                if d is not None and d.get("error"):
                    downloads.pop(parts[2], None)          # dismiss a failed one
            if d is not None:
                d["cancel"].set()                           # stop one in progress (it removes itself)
            return self.send_json({"ok": True})
        self.fail(404, "not found")


class Server(ThreadingHTTPServer):
    """HTTP and HTTPS on the one port: a connection that opens with a TLS handshake is answered in TLS."""
    daemon_threads = True
    tls = None            # an ssl.SSLContext, or None for plain HTTP only

    def finish_request(self, request, client_address):
        conn = request
        if self.tls is not None:
            try:
                request.settimeout(20)                       # a client that connects and says nothing
                first = request.recv(1, socket.MSG_PEEK)
                if not first:
                    return
                if first == b"\x16":                         # TLS handshake record: ClientHello
                    conn = self.tls.wrap_socket(request, server_side=True)
                conn.settimeout(None)
            except OSError:                                  # timeouts, refused certificates (ssl.SSLError)
                return
        try:
            self.RequestHandlerClass(conn, client_address, self)
        finally:
            if conn is not request:                          # the base class only closes the plain socket
                self.shutdown_request(conn)


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))                     # no packet is sent; it just picks the route
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def tls_context():
    """The certificate for https:// (browsers only give an https page, or localhost, the microphone).
    Self-signed and made on first start, so each browser warns once; kept in <web state>/tls."""
    if str(cfg.get("web_tls", True)).strip().lower() in ("0", "false", "no", "off", ""):
        return None
    cert, key = os.path.join(TLS_DIR, "cert.pem"), os.path.join(TLS_DIR, "key.pem")
    try:
        if not (os.path.isfile(cert) and os.path.isfile(key)):
            os.makedirs(TLS_DIR, mode=0o700, exist_ok=True)
            names = {"DNS:localhost", "IP:127.0.0.1", "DNS:" + socket.gethostname()}
            ip = lan_ip()
            if ip:
                names.add("IP:" + ip)
            r = subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                                "-nodes", "-days", "3650", "-subj", "/CN=Hankify",
                                "-addext", "subjectAltName=" + ",".join(sorted(names)),
                                "-keyout", key, "-out", cert],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip())
            os.chmod(key, 0o600)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        return ctx
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        print(f"https is off (couldn't set up the certificate: {e}); the microphone only works on localhost",
              file=sys.stderr, flush=True)
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=cfg.get("web_host", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(cfg.get("web_port", 7860)))
    args = ap.parse_args()

    for d in (UPLOAD_DIR, VOICE_DROP_DIR, cfg.OUTPUT_DIR):
        os.makedirs(d, exist_ok=True)
    shutil.rmtree(VOICE_DROP_DIR, ignore_errors=True)
    load_jobs()
    load_takes()
    gpus.extend(detect_gpus())
    global studio
    studio_py = os.path.expanduser(cfg.get("studio_python", os.path.join(REPO, ".venv-studio", "bin", "python")))
    if cfg.get("studio", True) is not False and os.path.isfile(studio_py):
        try:
            import studio_api
            ids = cfg.get("studio_gpus")
            ids = [x.strip() for x in str(ids).split(",") if x.strip()] if ids not in (None, "") else \
                [g["index"] for g in gpus if g["index"] is not None]
            studio = studio_api.StudioAPI(STATE_DIR, ids, list_voices,
                                          log=lambda m: print(m, file=sys.stderr, flush=True))
            print(f"Song Studio: GPUs {', '.join(ids) or 'none (CPU)'}; VRAM reserve "
                  + ", ".join(f"GPU {g}: {r} MiB" for g, r in studio.sched.reserve.items()), flush=True)
        except Exception as e:  # noqa: BLE001 - the rest of Hankify works without it
            studio = None
            print(f"Song Studio disabled: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    for gpu in gpus:
        threading.Thread(target=worker, args=(gpu,), daemon=True).start()

    server = Server((args.host, args.port), Handler)
    server.tls = tls_context()
    print(f"Hankify Web on http{'(s)' if server.tls else ''}://{args.host}:{args.port}  ({len(gpus)} worker(s): "
          + ", ".join(g["name"] for g in gpus) + f")  songs -> {cfg.OUTPUT_DIR}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with lock:
            running = list(procs.values())
        for proc in running:                  # don't leave a pipeline holding a GPU
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


if __name__ == "__main__":
    main()
