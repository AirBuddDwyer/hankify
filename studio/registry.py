"""Separation model registry: what models exist, where they come from, whether they're installed.

Standard library only (the web server imports it). The built-in list is studio/models.json; more models can be added
without touching code by dropping JSON files ({"models": [...]}, same fields) into <models dir>/registry.d/. An entry
there with the id of a built-in model replaces it.

Every download is verified: against the SHA-256 in the registry when the source publishes one, otherwise the hash
seen on first download is pinned in <models dir>/installed.json and checked from then on.
"""
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "song-pipeline"))
import hankify_config as cfg  # noqa: E402

MODELS_DIR = os.path.expanduser(cfg.get("studio_models_dir", os.path.join(cfg.REPO_DIR, "models", "studio")))
BUILTIN = os.path.join(HERE, "models.json")
EXTRA_DIR = os.path.join(MODELS_DIR, "registry.d")
INSTALLED = os.path.join(MODELS_DIR, "installed.json")     # pinned hashes, install times
MEASURED = os.path.join(MODELS_DIR, "measured.json")       # our own benchmark numbers (studio/bench.py)

_lock = threading.Lock()
_model_locks = {}


def _model_lock(model_id):
    with _lock:
        lk = _model_locks.get(model_id)
        if lk is None:
            lk = _model_locks[model_id] = threading.Lock()
        return lk


def _safe_name(value, label):
    if not isinstance(value, str) or not value or value in (".", "..") or "/" in value or "\\" in value:
        raise RegistryError(f"invalid {label}: {value!r}")
    return value


class RegistryError(Exception):
    pass


def _read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def load():
    """{id: entry} for every known model (built-in, then registry.d/*.json in name order)."""
    models = {}
    sources = [BUILTIN]
    if os.path.isdir(EXTRA_DIR):
        sources += [os.path.join(EXTRA_DIR, n) for n in sorted(os.listdir(EXTRA_DIR)) if n.endswith(".json")]
    for path in sources:
        doc = _read_json(path, None)
        if not isinstance(doc, dict):
            if path != BUILTIN:
                print(f"registry: skipping unreadable {path}", file=sys.stderr)
            continue
        for m in doc.get("models", []):
            if not isinstance(m, dict) or not m.get("id") or not m.get("files") or not m.get("checkpoint"):
                print(f"registry: skipping an entry without id/files/checkpoint in {path}", file=sys.stderr)
                continue
            m = dict(m)
            m["registry_file"] = os.path.basename(path)
            models[m["id"]] = m
    return models


def get(model_id):
    m = load().get(model_id)
    if m is None:
        raise RegistryError(f"unknown model {model_id!r}")
    return m


def path_of(model, name):
    return os.path.join(MODELS_DIR, _safe_name(model["id"], "model id"), _safe_name(name, "file name"))


def checkpoint_path(model):
    return path_of(model, model["checkpoint"])


def config_path(model):
    return path_of(model, model["config"])


def is_installed(model):
    return all(os.path.isfile(path_of(model, f["name"])) for f in model["files"])


def status(model):
    """The entry plus local state: installed, size on disk, pinned hashes, our measurements."""
    out = dict(model)
    inst = _read_json(INSTALLED, {}).get(model["id"], {})
    out["installed"] = is_installed(model)
    out["installed_at"] = inst.get("installed_at")
    out["disk_bytes"] = sum(os.path.getsize(path_of(model, f["name"])) for f in model["files"]
                            if os.path.isfile(path_of(model, f["name"])))
    out["measured"] = _read_json(MEASURED, {}).get(model["id"])
    return out


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def _download(urls, dest, progress=None, cancel=None):
    last = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "hankify-studio"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest + ".part", "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, t0 = 0, time.time()
                while True:
                    if cancel is not None and cancel():
                        raise RegistryError("cancelled")
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    done += len(b)
                    if progress:
                        progress(done, total, time.time() - t0)
            os.replace(dest + ".part", dest)
            return url
        except RegistryError:
            try:
                os.remove(dest + ".part")
            except OSError:
                pass
            raise
        except Exception as e:  # noqa: BLE001 - try the next mirror
            last = f"{url}: {type(e).__name__}: {e}"
            try:
                os.remove(dest + ".part")
            except OSError:
                pass
    raise RegistryError(f"download failed ({last})")


def install(model_id, progress=None, cancel=None, log=print):
    """Download (if missing) and verify every file of a model. Safe to call again: verified files are kept."""
    model = get(model_id)
    mid = _safe_name(model["id"], "model id")
    with _model_lock(mid):
        folder = os.path.join(MODELS_DIR, mid)
        os.makedirs(folder, exist_ok=True)
        with _lock:
            pinned = _read_json(INSTALLED, {})
        record = pinned.get(mid, {"files": {}})
        total_files = len(model["files"])
        for i, f in enumerate(model["files"]):
            dest = path_of(model, f["name"])
            want = f.get("sha256") or record["files"].get(f["name"])
            if os.path.isfile(dest):
                got = sha256_file(dest)
                if want and got != want:
                    log(f"{f['name']}: checksum mismatch on disk, downloading again")
                    os.remove(dest)
                else:
                    record["files"][f["name"]] = got
                    continue
            log(f"downloading {f['name']}")
            prog = (lambda d, t, s, i=i: progress(i, total_files, d, t, s)) if progress else None
            url = _download(f["urls"], dest, prog, cancel)
            got = sha256_file(dest)
            if want and got != want:
                os.remove(dest)
                raise RegistryError(f"{f['name']} from {url} failed verification (sha256 {got[:16]}…, expected {want[:16]}…)")
            record["files"][f["name"]] = got
            log(f"{f['name']}: verified" + ("" if f.get("sha256") else " (hash pinned on first download)"))
        record["installed_at"] = record.get("installed_at") or time.time()
        with _lock:
            pinned = _read_json(INSTALLED, {})
            pinned[mid] = record
            _write_json(INSTALLED, pinned)
        return status(model)


def verify(model_id):
    """Re-hash an installed model against the registry / pinned hashes. Returns a list of problems (empty = fine)."""
    model = get(model_id)
    pinned = _read_json(INSTALLED, {}).get(model["id"], {}).get("files", {})
    problems = []
    for f in model["files"]:
        dest = path_of(model, f["name"])
        if not os.path.isfile(dest):
            problems.append(f"{f['name']}: missing")
            continue
        want = f.get("sha256") or pinned.get(f["name"])
        if want and sha256_file(dest) != want:
            problems.append(f"{f['name']}: checksum mismatch")
    return problems


def remove(model_id):
    model = get(model_id)
    mid = _safe_name(model["id"], "model id")
    with _model_lock(mid):
        shutil.rmtree(os.path.join(MODELS_DIR, mid), ignore_errors=True)
        with _lock:
            pinned = _read_json(INSTALLED, {})
            pinned.pop(mid, None)
            _write_json(INSTALLED, pinned)


def record_measurement(model_id, key, values):
    """Store our own measured numbers (VRAM, speed, benchmark scores) for a model."""
    with _lock:
        data = _read_json(MEASURED, {})
        data.setdefault(model_id, {})[key] = values
        _write_json(MEASURED, data)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Hankify Studio separation models")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for c in ("install", "verify", "remove"):
        p = sub.add_parser(c)
        p.add_argument("ids", nargs="+")
    a = ap.parse_args()
    if a.cmd == "list":
        for m in load().values():
            s = status(m)
            print(f"{'*' if s['installed'] else ' '} {m['id']:28s} {m['task']:9s} {m['architecture']:18s} {m['name']}")
    for mid in getattr(a, "ids", []):
        if a.cmd == "install":
            def prog(i, n, d, t, s):
                if t:
                    print(f"\r  file {i + 1}/{n}: {d / 1e6:7.1f}/{t / 1e6:.1f} MB  {d / 1e6 / max(s, 1e-3):5.1f} MB/s", end="", flush=True)
            install(mid, progress=prog, log=lambda m: print("\n  " + m))
            print()
        elif a.cmd == "verify":
            print(mid, verify(mid) or "ok")
        elif a.cmd == "remove":
            remove(mid)
            print("removed", mid)
