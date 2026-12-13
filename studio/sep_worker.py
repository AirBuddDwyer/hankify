#!/usr/bin/env python3
"""Persistent separation / DSP worker for Hankify Studio (studio venv). One per GPU, plus one CPU instance for mixing.

Ops (protocol: studio/worker_protocol.py):
  ping, release                      status / give the VRAM back
  install {model}                    download + verify a registry model
  separate {model, input, outputs{target|rest|<stem>: path}, overlap, precision, batch_size}
  ensemble {inputs[], algorithm, weights, mixture, output, rest_output}
  multistem {model, input, outputs{stem: path}, fold_into_other[], residual_to}
  analyze {input, reference?}         loudness, true peak, peaks for the waveform, tempo, pan
  vocal {input, reference, output, wet_output, params, bpm}
  mix {tracks[{path, gain_db}], output}
  master {input, output, params, reference}
  export {input, output, format}      wav16 / wav24 / wav32f / flac16 / flac24

GPU memory: before each GPU op the worker caps its own CUDA allocations so the card keeps `reserve_mib` free for
whatever else runs on it (STUDIO_VRAM_RESERVE_MIB). An out-of-memory error unloads the cached models and retries
once with batch size 1; if it still doesn't fit, the error goes back marked oom so the scheduler can try another GPU.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import worker_protocol as wp  # noqa: E402

import numpy as np  # noqa: E402

ENGINE = None
GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "")
RESERVE_MIB = int(os.environ.get("STUDIO_VRAM_RESERVE_MIB", "2048"))


def engine():
    global ENGINE
    if ENGINE is None:
        import torch
        from separation import Engine
        dev = "cuda" if torch.cuda.is_available() and GPU not in ("", "-1") else "cpu"
        ENGINE = Engine(dev, os.environ.get("STUDIO_PRECISION", "fp16"), resident_gb=float(os.environ.get("STUDIO_RESIDENT_GB", "4")))
    return ENGINE


def cap_memory(reserve_mib):
    """Keep this process's CUDA allocations below (what it holds + what is free - reserve)."""
    import torch
    if not torch.cuda.is_available() or GPU in ("", "-1"):
        return None
    free, total = torch.cuda.mem_get_info()
    held = torch.cuda.memory_reserved()
    allowed = held + free - reserve_mib * 2 ** 20
    if allowed < 768 * 2 ** 20:
        raise MemoryError(f"out of memory: only {free // 2 ** 20} MiB free on this GPU and {reserve_mib} MiB must stay free")
    torch.cuda.set_per_process_memory_fraction(min(1.0, allowed / total))
    return allowed // 2 ** 20


def is_oom(e):
    return "out of memory" in str(e).lower() or type(e).__name__ in ("OutOfMemoryError", "MemoryError")


def load(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(x.T), sr


def save(path, x, sr):
    import mixing
    mixing.save(path, x, sr)


# ---------------------------------------------------------------- ops
def op_ping(req, ctx):
    out = {"gpu": GPU, "pid": os.getpid()}
    if ENGINE is not None:
        out["resident"] = ENGINE.resident()
    try:
        import torch
        if torch.cuda.is_available() and GPU not in ("", "-1"):
            free, total = torch.cuda.mem_get_info()
            out.update(free_mib=free // 2 ** 20, total_mib=total // 2 ** 20,
                       reserved_mib=torch.cuda.memory_reserved() // 2 ** 20)
    except Exception:  # noqa: BLE001
        pass
    return out


def op_release(req, ctx):
    if ENGINE is not None:
        ENGINE.unload()
    return {"released": True}


def op_install(req, ctx):
    import registry
    st = registry.install(req["model"], progress=lambda i, n, d, t, s: ctx.progress((i + (d / t if t else 0)) / n,
                          f"downloading file {i + 1} of {n}: {d / 1e6:.0f} of {t / 1e6:.0f} MB"),
                          cancel=ctx.cancelled, log=ctx.log)
    return {"installed": st["installed"], "disk_bytes": st["disk_bytes"]}


def _separate_with_retry(eng, model, x, sr, req, ctx):
    try:
        cap_memory(req.get("reserve_mib", RESERVE_MIB))
        return eng.separate(model, x, sr, overlap=req.get("overlap"), batch_size=req.get("batch_size"),
                            precision=req.get("precision"), progress=lambda f: ctx.progress(f), cancel=ctx.cancelled)
    except Exception as e:  # noqa: BLE001
        if isinstance(e, wp.Cancelled) or type(e).__name__ == "Cancelled":
            raise wp.Cancelled()
        if not is_oom(e):
            raise
        ctx.log(f"out of memory separating with {model}; unloading cached models and retrying at batch size 1")
        eng.unload()
        cap_memory(req.get("reserve_mib", RESERVE_MIB))
        return eng.separate(model, x, sr, overlap=req.get("overlap"), batch_size=1,
                            precision=req.get("precision"), progress=lambda f: ctx.progress(f), cancel=ctx.cancelled)


def op_separate(req, ctx):
    import separation
    x, sr = load(req["input"])
    try:
        stems, info = _separate_with_retry(engine(), req["model"], x, sr, req, ctx)
    except separation.Cancelled:
        raise wp.Cancelled()
    written = {}
    for name, path in req["outputs"].items():
        if name not in stems:
            raise RuntimeError(f"{req['model']} has no output {name!r} (it has {sorted(stems)})")
        save(path, stems[name], sr)
        written[name] = path
    info["written"] = written
    return info


def op_ensemble(req, ctx):
    import ensemble
    import torch
    ests = [load(p)[0] for p in req["inputs"]]
    mix, sr = load(req["mixture"])
    dev = "cuda" if torch.cuda.is_available() and GPU not in ("", "-1") else "cpu"
    t0 = time.time()
    out = ensemble.combine(ests, req.get("algorithm", "avg_wave"), weights=req.get("weights"), mixture=mix, device=dev)
    save(req["output"], out, sr)
    rms = lambda x: round(20 * float(np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)), 2)
    res = {"seconds": round(time.time() - t0, 2), "output_db": rms(out), "mixture_db": rms(mix)}
    if req.get("rest_output"):
        rest = (mix - out).astype(np.float32)
        save(req["rest_output"], rest, sr)
        res["rest_db"] = rms(rest)
    return res


def op_multistem(req, ctx):
    import separation
    x, sr = load(req["input"])
    try:
        stems, info = _separate_with_retry(engine(), req["model"], x, sr, req, ctx)
    except separation.Cancelled:
        raise wp.Cancelled()
    stems = {k: v for k, v in stems.items() if k not in ("target", "rest")}
    for src in req.get("fold_into_other", []):           # 4-stem mode: guitar and piano are part of "other"
        if src in stems:
            stems["other"] = stems.get("other", 0) + stems.pop(src)
    if req.get("drop_vocals", True) and "vocals" in stems:  # run on an instrumental: anything it calls vocals is residue
        stems["other"] = stems.get("other", 0) + stems.pop("vocals")
    to = req.get("residual_to", "other")
    if to:
        resid = x - sum(stems.values())
        stems[to] = stems.get(to, 0) + resid
        info["residual_db"] = round(20 * np.log10(np.sqrt(np.mean(resid.astype(np.float64) ** 2)) + 1e-12), 1)
    for name, path in req["outputs"].items():
        if name in stems:
            save(path, stems[name].astype(np.float32), sr)
    info["stems"] = sorted(stems)
    return info


def op_analyze(req, ctx):
    import mixing
    x, sr = load(req["input"])
    out = {"sr": sr, "channels": int(x.shape[0]), "samples": int(x.shape[1]), "seconds": round(x.shape[1] / sr, 3),
           "lufs": round(mixing.lufs(x, sr), 2), "true_peak_db": round(mixing.true_peak_db(x, sr), 2),
           "peaks": mixing.peaks(x, int(req.get("buckets", 1600))), "pan": round(mixing.pan_of(x), 3)}
    if req.get("tempo"):
        out["bpm"] = mixing.tempo(x, sr)
    return out


def op_vocal(req, ctx):
    import mixing
    x, sr = load(req["input"])
    ref = load(req["reference"])[0] if req.get("reference") else None
    dry, wet, rep = mixing.vocal_chain(x, sr, req.get("params"), reference=ref, bpm=req.get("bpm"))
    save(req["output"], dry, sr)
    if req.get("wet_output"):
        save(req["wet_output"], wet, sr)
    return rep


def op_mix(req, ctx):
    import mixing
    total, sr = None, None
    for t in req["tracks"]:
        x, tsr = load(t["path"])
        x = mixing.to_stereo(x).astype(np.float64) * mixing.undb(float(t.get("gain_db", 0))) * (-1 if t.get("invert") else 1)
        if total is None:
            total, sr = x, tsr
        else:
            if tsr != sr:
                raise RuntimeError(f"{t['path']} is at {tsr} Hz, the mix at {sr} Hz")
            n = min(total.shape[1], x.shape[1])
            total = total[:, :n] + x[:, :n]
    save(req["output"], total.astype(np.float32), sr)
    peak = float(np.abs(total).max())
    return {"peak_db": round(mixing.db(peak), 2), "seconds": round(total.shape[1] / sr, 3)}


def op_master(req, ctx):
    import mixing
    x, sr = load(req["input"])
    ref = load(req["reference"])[0] if req.get("reference") else None
    y, rep = mixing.master(x, sr, req.get("params"), reference=ref)
    save(req["output"], y, sr)
    return rep


def op_align(req, ctx):
    """Measure how far `input` (a converted vocal) is from `reference` (what it was made from) and write it shifted
    into place. Only a global offset is corrected: RVC keeps timing within a chunk, so there is no drift to follow."""
    import align
    ref, sr = load(req["reference"])
    x, xsr = load(req["input"])
    if xsr != sr:
        raise RuntimeError(f"alignment needs both at one rate ({xsr} vs {sr})")
    if req.get("length_of"):                 # make it exactly as long as the song
        n = load(req["length_of"])[0].shape[1]
        x = x[:, :n] if x.shape[1] >= n else np.concatenate([x, np.zeros((x.shape[0], n - x.shape[1]), np.float32)], axis=1)
    off, conf = align.measure(ref, x, sr, max_ms=req.get("max_ms", 150))
    applied = 0
    if conf >= req.get("min_confidence", 0.5) and abs(off) >= 1:
        applied = int(round(off))
        x = align.shift(x, applied)
    save(req["output"], x, sr)
    return {"offset_samples": round(off, 1), "offset_ms": round(off / sr * 1000, 3), "confidence": round(conf, 3),
            "applied_samples": applied}


def export_mp3(req):
    """320 kbps CBR MP3 for sharing (LAME via ffmpeg, which also writes the encoder-delay tag that keeps it in time).
    MP3 stops at 48 kHz, so a higher-rate song is resampled for it (soxr); the master's -1 dBTP ceiling leaves room for
    the small overshoots lossy encoding adds."""
    import soundfile as sf
    sr = sf.info(req["input"]).samplerate
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", req["input"], "-map_metadata", "-1"]
    if sr > 48000:
        cmd += ["-af", "aresample=48000:resampler=soxr:precision=28"]
    cmd += ["-c:a", "libmp3lame", "-b:a", "320k", "-id3v2_version", "3"]
    for k, v in (req.get("metadata") or {}).items():
        if v:
            cmd += ["-metadata", f"{k}={v}"]
    tmp = req["output"] + ".part"
    import subprocess
    r = subprocess.run(cmd + ["-f", "mp3", tmp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError("MP3 encoding failed: " + r.stderr[-500:])
    os.replace(tmp, req["output"])
    return {"output": req["output"], "bytes": os.path.getsize(req["output"])}


FORMATS = {"wav16": ("WAV", "PCM_16"), "wav24": ("WAV", "PCM_24"), "wav32f": ("WAV", "FLOAT"),
           "flac16": ("FLAC", "PCM_16"), "flac24": ("FLAC", "PCM_24")}


def op_export(req, ctx):
    if req.get("format") == "mp3":
        return export_mp3(req)
    import soundfile as sf
    x, sr = load(req["input"])
    fmt, sub = FORMATS[req.get("format", "wav24")]
    if sub != "FLOAT":                       # integer formats: never wrap around; the master already limits to -1 dBTP
        x = np.clip(x, -1.0, 1.0 - 2 ** -23)
    tmp = req["output"] + ".part"
    sf.write(tmp, x.T, sr, format=fmt, subtype=sub)
    os.replace(tmp, req["output"])
    return {"output": req["output"], "bytes": os.path.getsize(req["output"])}


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import warnings
    warnings.filterwarnings("ignore")
    wp.WorkerLoop("separation", {
        "ping": op_ping, "release": op_release, "install": op_install, "separate": op_separate,
        "ensemble": op_ensemble, "multistem": op_multistem, "analyze": op_analyze, "vocal": op_vocal,
        "mix": op_mix, "master": op_master, "export": op_export, "align": op_align,
    }, {"pid": os.getpid(), "gpu": GPU}).run()
