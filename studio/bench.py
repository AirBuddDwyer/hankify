"""Reproducible separation benchmark for Hankify Studio (studio venv).

    bench.py separate   --models bs_leap_xe_vocals,mbr_deux_becruily [--overlap 2] [--precision fp16] [--tracks N]
    bench.py ensemble   --sets "bs_leap_xe_vocals+mbr_deux_becruily" [--algorithms avg_wave,min_fft,...]
    bench.py multistem  --model bs_roformer_sw [--vocals bs_leap_xe_vocals]
    bench.py throughput --models a,b [--gpus 0,1]
    bench.py compare    --dir FOLDER --name "Logic Pro"   (score someone else's stems, e.g. Logic's Stem Splitter)
    bench.py report     (writes docs/studio-benchmarks.md from every result so far)

Data: MUSDB18-HQ test tracks fetched by musdb_fetch.py (work/bench/musdb18hq/test/<track>/{mixture,vocals,drums,
bass,other}.wav). The reference instrumental is drums + bass + other. Each estimate is cached (float16 .npy) under
work/bench/cache/<run>/ so ensembles are scored on exactly the estimates the single models were scored on. Results
go to work/bench/results/*.json; nothing is ever written into the dataset folder.

Caveat that belongs next to every number: community checkpoints may have been trained on MUSDB18 (even its test
set), so absolute scores here can be optimistic; compare models against each other on the same tracks, and use
MVSep's held-out Multisong numbers (in the registry) for absolute claims.
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import metrics  # noqa: E402

DATA = os.path.join(REPO, "work", "bench", "musdb18hq", "test")
CACHE = os.path.join(REPO, "work", "bench", "cache")
RESULTS = os.path.join(REPO, "work", "bench", "results")
REPORT = os.path.join(REPO, "docs", "studio-benchmarks.md")


def tracks(limit=None):
    names = sorted(n for n in os.listdir(DATA) if all(os.path.isfile(os.path.join(DATA, n, s + ".wav"))
                                                      for s in ("mixture", "vocals", "drums", "bass", "other")))
    return names[:limit] if limit else names


def load(track, stem):
    x, sr = sf.read(os.path.join(DATA, track, stem + ".wav"), dtype="float32", always_2d=True)
    return x.T, sr


def refs(track):
    mix, sr = load(track, "mixture")
    voc, _ = load(track, "vocals")
    inst = sum(load(track, s)[0] for s in ("drums", "bass", "other"))
    return mix, voc, inst, sr


def cache_path(run, track):
    return os.path.join(CACHE, run, track + ".npz")


def save_result(kind, name, rows, extra=None):
    os.makedirs(RESULTS, exist_ok=True)
    doc = {"kind": kind, "name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tracks": rows}
    doc.update(extra or {})
    doc["summary"] = summarize(rows)
    path = os.path.join(RESULTS, f"{kind}__{name}.json".replace("/", "_"))
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    return doc


def summarize(rows):
    out = {}
    keys = {(stem, m) for r in rows for stem, v in r.items() if isinstance(v, dict) for m in v}
    for stem, m in sorted(keys):
        vals = [r[stem][m] for r in rows if isinstance(r.get(stem), dict) and isinstance(r[stem].get(m), (int, float))]
        if vals:
            out.setdefault(stem, {})[m] = {"mean": round(statistics.fmean(vals), 3), "median": round(statistics.median(vals), 3)}
    for k in ("seconds", "audio_seconds", "peak_vram_mib"):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if vals:
            out[k] = round(sum(vals), 1) if k != "peak_vram_mib" else max(vals)
    if "seconds" in out and "audio_seconds" in out:
        out["realtime_x"] = round(out["audio_seconds"] / max(out["seconds"], 1e-6), 1)
    return out


def engine(gpu, precision):
    import torch
    from separation import Engine
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return Engine(dev, precision, resident_gb=8)


# ---------------------------------------------------------------- commands
def cmd_separate(a):
    eng = engine(a.gpu, a.precision)
    for model in a.models.split(","):
        run = f"{model}__ov{a.overlap or 'd'}__{a.precision}" + (f"__{a.tag}" if a.tag else "")
        rows = []
        for t in tracks(a.tracks):
            mix, voc, inst, sr = refs(t)
            cp = cache_path(run, t)
            if os.path.isfile(cp) and not a.force:
                z = np.load(cp)
                est_v, est_i_model, info = z["vocals"].astype(np.float32), (z["inst"].astype(np.float32) if "inst" in z else None), json.loads(str(z["info"]))
            else:
                stems, info = eng.separate(model, mix, sr, overlap=a.overlap, precision=a.precision)
                est_v = stems["target"]
                others = [k for k in stems if k not in ("target", "rest", info["target_stem"])]
                est_i_model = stems[others[0]] if len(others) == 1 else None      # a dual model's own instrumental
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                save = {"vocals": est_v.astype(np.float16), "info": json.dumps(info)}
                if est_i_model is not None:
                    save["inst"] = est_i_model.astype(np.float16)
                np.savez(cp, **save)
            row = {"track": t, "seconds": info["seconds"], "audio_seconds": info["audio_seconds"],
                   "peak_vram_mib": info.get("peak_vram_mib"),
                   "vocals": metrics.stem_report(voc, est_v, sr),
                   "instrumental": metrics.stem_report(inst, mix - est_v, sr)}
            if est_i_model is not None:
                row["instrumental_model_output"] = metrics.stem_report(inst, est_i_model, sr)
                row["recon_model_outputs_db"] = round(metrics.recon_db(mix, [est_v, est_i_model]), 2)
            rows.append(row)
            print(f"{model} | {t}: vocals SDR {row['vocals']['sdr']:.2f}  inst SDR {row['instrumental']['sdr']:.2f}  "
                  f"({info['seconds']:.1f}s, {info.get('peak_vram_mib')} MiB)", flush=True)
        doc = save_result("separate", run, rows, {"model": model, "overlap": a.overlap, "precision": a.precision})
        s = doc["summary"]
        print(f"== {run}: vocals SDR mean {s['vocals']['sdr']['mean']} median {s['vocals']['sdr']['median']} | "
              f"inst SDR mean {s['instrumental']['sdr']['mean']} | {s.get('realtime_x')}x realtime, peak {s.get('peak_vram_mib')} MiB", flush=True)
        if a.record and not a.tag:
            import registry
            registry.record_measurement(model, f"musdb18hq_test{len(rows)}_{a.precision}_ov{a.overlap or 'd'}", {
                "vocals_sdr_mean": s["vocals"]["sdr"]["mean"], "vocals_sdr_median": s["vocals"]["sdr"]["median"],
                "instrumental_sdr_mean": s["instrumental"]["sdr"]["mean"], "realtime_x": s.get("realtime_x"),
                "peak_vram_mib": s.get("peak_vram_mib"), "tracks": len(rows), "date": time.strftime("%Y-%m-%d")})
        eng.unload()


def cmd_ensemble(a):
    import ensemble
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for spec in a.sets.split(";"):
        runs = [f"{m}__ov{a.overlap or 'd'}__{a.precision}" for m in spec.split("+")]
        weights = [float(w) for w in a.weights.split(",")] if a.weights else None
        for alg in a.algorithms.split(","):
            rows = []
            for t in tracks(a.tracks):
                paths = [cache_path(r, t) for r in runs]
                if not all(os.path.isfile(p) for p in paths):
                    print(f"skip {t}: run `separate` for {spec} first", flush=True)
                    continue
                mix, voc, inst, sr = refs(t)
                ests = [np.load(p)["vocals"].astype(np.float32) for p in paths]
                t0 = time.time()
                v = ensemble.combine(ests, alg, weights=weights, mixture=mix, device=dev)
                rows.append({"track": t, "ensemble_seconds": round(time.time() - t0, 2),
                             "vocals": metrics.stem_report(voc, v, sr), "instrumental": metrics.stem_report(inst, mix - v, sr)})
            if not rows:
                continue
            name = f"{spec}__{alg}" + (f"__ov{a.overlap}" if a.overlap else "") + (f"__w{a.weights}" if a.weights else "")
            doc = save_result("ensemble", name, rows, {"members": spec.split("+"), "algorithm": alg, "weights": weights})
            s = doc["summary"]
            print(f"== {name}: vocals SDR mean {s['vocals']['sdr']['mean']} median {s['vocals']['sdr']['median']} | "
                  f"inst SDR mean {s['instrumental']['sdr']['mean']} | excess {s['vocals']['excess_db']['mean']} dB, "
                  f"missing {s['vocals']['missing_db']['mean']} dB", flush=True)


def cmd_multistem(a):
    eng = engine(a.gpu, a.precision)
    rows = []
    for t in tracks(a.tracks):
        mix, sr = load(t, "mixture")
        ref = {s: load(t, s)[0] for s in ("vocals", "drums", "bass", "other")}
        t0 = time.time()
        if a.vocals:
            vstems, _ = eng.separate(a.vocals, mix, sr)
            voc = vstems["target"]
            source = mix - voc                      # split the instruments from the instrumental, not the mix
        else:
            voc, source = None, mix
        stems, info = eng.separate(a.model, source, sr)
        if voc is None:
            voc = stems["vocals"]
        other = stems["other"] + stems.get("guitar", 0) + stems.get("piano", 0)
        parts = {"vocals": voc, "drums": stems["drums"], "bass": stems["bass"], "other": other}
        resid = mix - sum(parts.values())
        row = {"track": t, "seconds": round(time.time() - t0, 2), "audio_seconds": round(mix.shape[1] / sr, 2),
               "recon_db": round(metrics.recon_db(mix, list(parts.values())), 2)}
        for s in parts:
            row[s] = metrics.stem_report(ref[s], parts[s], sr, full=(s == "vocals"))
        row["other_plus_residual"] = metrics.stem_report(ref["other"], other + resid, sr, full=False)
        rows.append(row)
        print(f"{t}: " + "  ".join(f"{s} {row[s]['sdr']:.2f}" for s in parts) + f"  other+resid {row['other_plus_residual']['sdr']:.2f}  recon {row['recon_db']} dB", flush=True)
    name = f"{a.model}" + (f"__after__{a.vocals}" if a.vocals else "")
    doc = save_result("multistem", name, rows, {"model": a.model, "vocals_model": a.vocals})
    print("== " + name + ": " + json.dumps({k: v["sdr"]["mean"] for k, v in doc["summary"].items() if isinstance(v, dict) and "sdr" in v}))


def cmd_throughput(a):
    """Separate the same tracks with one model per GPU at the same time vs one after another on one GPU."""
    import subprocess
    models = a.models.split(",")
    gpus = a.gpus.split(",")
    script = os.path.abspath(__file__)

    def launch(model, gpu, tag):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        return subprocess.Popen([sys.executable, script, "separate", "--models", model, "--tracks", str(a.tracks),
                                 "--precision", a.precision, "--force", "--tag", tag], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    for m in models:
        p = launch(m, gpus[-1], "seq")
        p.communicate()
    seq = time.time() - t0
    t0 = time.time()
    procs = [launch(m, gpus[i % len(gpus)], "par") for i, m in enumerate(models)]
    for p in procs:
        p.communicate()
    par = time.time() - t0
    doc = {"kind": "throughput", "models": models, "gpus": gpus, "tracks": a.tracks, "sequential_one_gpu_s": round(seq, 1),
           "parallel_s": round(par, 1), "speedup": round(seq / par, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"throughput__{'+'.join(models)}__{'-'.join(gpus)}.json"), "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc))


def cmd_compare(a):
    """Score stems made elsewhere. --dir holds one folder per MUSDB test track with vocals.wav (and optionally
    instrumental.wav / drums.wav / bass.wav / other.wav), e.g. exported from Logic Pro's Stem Splitter."""
    rows = []
    for t in tracks():
        folder = os.path.join(a.dir, t)
        if not os.path.isdir(folder):
            continue
        mix, voc, inst, sr = refs(t)
        row = {"track": t}
        for stem, ref in (("vocals", voc), ("instrumental", inst)):
            p = os.path.join(folder, stem + ".wav")
            if stem == "instrumental" and not os.path.isfile(p) and os.path.isfile(os.path.join(folder, "vocals.wav")):
                est = mix - sf.read(os.path.join(folder, "vocals.wav"), dtype="float32", always_2d=True)[0].T
            elif os.path.isfile(p):
                est, esr = sf.read(p, dtype="float32", always_2d=True)
                est = est.T
                if esr != sr:
                    from separation import resample
                    est = resample(est, esr, sr)
            else:
                continue
            n = min(est.shape[1], ref.shape[1])
            row[stem] = metrics.stem_report(ref[:, :n], est[:, :n], sr)
        rows.append(row)
    doc = save_result("compare", a.name, rows, {"dir": a.dir})
    print(json.dumps(doc["summary"], indent=1))


def cmd_report(a):
    docs = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
        with open(p) as f:
            docs.append(json.load(f))
    lines = ["# Hankify Studio separation benchmarks", "",
             "Generated by `studio/bench.py report`. Data: MUSDB18-HQ test tracks (every 5th of the 50, fetched by",
             "`studio/musdb_fetch.py`); reference instrumental = drums + bass + other. SDR = 10·log10(Σs²/Σ(s−ŝ)²) over",
             "the whole track (the MDX/MVSep definition); excess/missing = our bleed/loss measures (see studio/metrics.py).",
             "Community checkpoints may have seen MUSDB18 in training, so compare rows with each other; MVSep's held-out",
             "Multisong scores are in studio/models.json.", ""]
    sep = [d for d in docs if d["kind"] in ("separate", "ensemble", "compare") and "__seq" not in d["name"] and "__par" not in d["name"]]
    if sep:
        lines += ["## Vocals / instrumental", "",
                  "| run | tracks | vocals SDR mean | median | SI-SDR | excess dB | missing dB | inst SDR mean | x realtime | peak VRAM MiB |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for d in sorted(sep, key=lambda d: -d["summary"].get("vocals", {}).get("sdr", {}).get("mean", -99)):
            s = d["summary"]
            v = s.get("vocals", {})
            g = lambda k, st="mean": v.get(k, {}).get(st, "")
            lines.append(f"| {d['kind']}: {d['name']} | {len(d['tracks'])} | {g('sdr')} | {g('sdr', 'median')} | {g('si_sdr')} | "
                         f"{g('excess_db')} | {g('missing_db')} | {s.get('instrumental', {}).get('sdr', {}).get('mean', '')} | "
                         f"{s.get('realtime_x', '')} | {s.get('peak_vram_mib', '')} |")
        lines.append("")
    ms = [d for d in docs if d["kind"] == "multistem"]
    if ms:
        lines += ["## Multi-stem", "", "| run | tracks | vocals | drums | bass | other | other + residual | recon dB |", "|---|---|---|---|---|---|---|---|"]
        for d in ms:
            s = d["summary"]
            f = lambda k: s.get(k, {}).get("sdr", {}).get("mean", "")
            recon = statistics.fmean([r["recon_db"] for r in d["tracks"]])
            lines.append(f"| {d['name']} | {len(d['tracks'])} | {f('vocals')} | {f('drums')} | {f('bass')} | {f('other')} | "
                         f"{f('other_plus_residual')} | {recon:.1f} |")
        lines.append("")
    tp = [d for d in docs if d["kind"] == "throughput"]
    if tp:
        lines += ["## Throughput", "", "| models | GPUs | sequential on one GPU (s) | in parallel (s) | speed-up |", "|---|---|---|---|---|"]
        for d in tp:
            lines.append(f"| {' + '.join(d['models'])} | {','.join(d['gpus'])} | {d['sequential_one_gpu_s']} | {d['parallel_s']} | {d['speedup']} |")
        lines.append("")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(REPORT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("separate", "ensemble", "multistem", "throughput", "compare", "report"):
        p = sub.add_parser(name)
        p.add_argument("--tracks", type=int, default=None)
        p.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "fp32"])
        p.add_argument("--overlap", type=int, default=None)
        p.add_argument("--gpu", default=None)
    sp = sub.choices
    sp["separate"].add_argument("--models", required=True)
    sp["separate"].add_argument("--force", action="store_true")
    sp["separate"].add_argument("--record", action="store_true", help="store the summary in the model registry")
    sp["separate"].add_argument("--tag", default="")
    sp["ensemble"].add_argument("--sets", required=True, help="'a+b;a+b+c'")
    sp["ensemble"].add_argument("--algorithms", default="avg_wave,avg_fft,min_fft,max_fft,median_fft,confidence_fft")
    sp["ensemble"].add_argument("--weights", default=None)
    sp["multistem"].add_argument("--model", default="bs_roformer_sw")
    sp["multistem"].add_argument("--vocals", default=None)
    sp["throughput"].add_argument("--models", required=True)
    sp["throughput"].add_argument("--gpus", default="0,1")
    sp["compare"].add_argument("--dir", required=True)
    sp["compare"].add_argument("--name", required=True)
    a = ap.parse_args()
    {"separate": cmd_separate, "ensemble": cmd_ensemble, "multistem": cmd_multistem, "throughput": cmd_throughput,
     "compare": cmd_compare, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
