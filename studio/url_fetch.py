"""Get the audio of a YouTube (or any yt-dlp supported) link. Standard library only; runs yt-dlp as a subprocess.

    path, meta = download(url, folder, progress=fn(fraction, message), cancel=threading.Event())

The highest-quality m4a (AAC) audio-only stream is saved exactly as served: yt-dlp -f "bestaudio[ext=m4a]", no
re-encode. On YouTube that is format 140 (AAC ~128 kbps) or, when a video has one, a higher-bitrate m4a. Only a site
with no AAC stream at all gets its best audio converted to m4a (--audio-format m4a); an m4a download is never touched. Single videos only (no playlists, no live streams), at most an
hour and 1 GB.

yt-dlp comes from the studio venv (pinned in studio/requirements.txt), else the "ytdlp" config key, else PATH.
YouTube changes often; when downloads start failing, update it: .venv-studio/bin/python -m pip install -U yt-dlp
(or uv pip install --python .venv-studio/bin/python -U "yt-dlp[default]").
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MAX_SECONDS = 3600


class FetchError(Exception):
    pass


def ytdlp():
    sys.path.insert(0, os.path.join(REPO, "song-pipeline"))
    import hankify_config as cfg
    for cand in (cfg.get("ytdlp"), os.path.join(REPO, ".venv-studio", "bin", "yt-dlp"), shutil.which("yt-dlp")):
        if cand and os.path.isfile(os.path.expanduser(cand)):
            return os.path.expanduser(cand)
    raise FetchError("yt-dlp isn't installed (run ./studio/install.sh)")


def check_url(url):
    url = (url or "").strip()
    p = urllib.parse.urlsplit(url)
    if p.scheme not in ("http", "https") or not p.netloc or len(url) > 2000 or any(c.isspace() for c in url):
        raise FetchError("that doesn't look like a web link (it must start with http:// or https://)")
    return url


def _clean_error(text):
    lines = [l for l in text.strip().splitlines() if "ERROR" in l or "error" in l.lower()]
    msg = (lines[-1] if lines else text.strip().splitlines()[-1] if text.strip() else "yt-dlp failed")
    msg = re.sub(r"^.*?ERROR:\s*", "", msg)
    return msg[:400]


def probe(url, timeout=90):
    """Title, duration, uploader... without downloading. Raises FetchError with yt-dlp's reason."""
    url = check_url(url)
    r = subprocess.run([ytdlp(), "-J", "--no-playlist", "--no-warnings", "--", url],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    if r.returncode != 0:
        raise FetchError(_clean_error(r.stderr))
    try:
        info = json.loads(r.stdout)
    except ValueError:
        raise FetchError("yt-dlp returned something unexpected")
    if info.get("_type") == "playlist":
        raise FetchError("that's a playlist: paste the link of one video")
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise FetchError("live streams can't be downloaded")
    dur = info.get("duration")
    if dur and dur > MAX_SECONDS:
        raise FetchError(f"that's {int(dur // 60)} minutes long; the limit is {MAX_SECONDS // 60}")
    webpage = info.get("webpage_url")
    try:
        safe_url = check_url(webpage) if webpage else url
    except FetchError:
        safe_url = url
    return {"title": info.get("title") or "Untitled", "duration": dur, "uploader": info.get("uploader") or info.get("channel"),
            "id": info.get("id"), "url": safe_url, "site": info.get("extractor_key")}


def download(url, folder, progress=None, cancel=None, name="source"):
    """Download the best audio of `url` into folder/<name>.<ext>. Returns (path, meta)."""
    meta = probe(url)
    os.makedirs(folder, exist_ok=True)
    for f in os.listdir(folder):                       # leftovers of an interrupted attempt
        if f.startswith(name + "."):
            os.remove(os.path.join(folder, f))
    template = os.path.join(folder, name + ".%(ext)s")
    cmd = [ytdlp(), "--no-playlist", "--no-warnings", "--newline", "--progress", "--no-mtime", "--max-filesize", "1G",
           # the highest-quality m4a (AAC) audio-only stream, saved as served; other sites without one: their best
           # AAC stream, or as a last resort their best audio made into m4a
           "-f", "bestaudio[ext=m4a]/bestaudio[acodec^=mp4a]/bestaudio/best",
           "-x", "--audio-format", "m4a", "--audio-quality", "0",
           "--progress-template", "download:PROGRESS %(progress._percent_str)s|%(progress._speed_str)s|%(progress._eta_str)s",
           "--print", "after_move:FILEPATH %(filepath)s", "-o", template, "--", meta["url"]]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    errors = []
    threading.Thread(target=lambda: errors.extend(proc.stderr.readlines()), daemon=True).start()
    path = None
    stop = threading.Event()

    def watch():                                       # stop yt-dlp and its children promptly when cancelled
        while not stop.wait(0.3):
            if cancel is not None and cancel.is_set() and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
                return
    threading.Thread(target=watch, daemon=True).start()
    try:
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("PROGRESS "):
                pct, speed, eta = (line[9:].split("|") + ["", ""])[:3]
                m = re.search(r"([\d.]+)%", pct)
                if m and progress:
                    progress(float(m.group(1)) / 100, f"downloading {m.group(1)}% · {speed.strip()} · {eta.strip()} left")
            elif line.startswith("FILEPATH "):
                path = line[9:].strip()
        proc.wait()
    finally:
        stop.set()
    if cancel is not None and cancel.is_set():
        for f in os.listdir(folder):
            if f.startswith(name + "."):
                try:
                    os.remove(os.path.join(folder, f))
                except OSError:
                    pass
        raise FetchError("cancelled")
    if proc.returncode != 0 or not path or not os.path.isfile(path):
        raise FetchError(_clean_error("".join(errors)) if errors else "the download failed")
    meta["file"] = os.path.basename(path)
    meta["bytes"] = os.path.getsize(path)
    meta["fetched"] = time.time()
    return path, meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="fetch the audio of a link (test tool)")
    ap.add_argument("url")
    ap.add_argument("--dest", default=".")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    if a.probe:
        print(json.dumps(probe(a.url), indent=1))
    else:
        print(download(a.url, a.dest, progress=lambda f, m: print("\r" + m, end="", flush=True)))
