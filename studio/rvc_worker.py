#!/usr/bin/env python3
"""Persistent RVC conversion worker for Hankify Studio. Runs with the RVC venv's python, one per GPU.

It reuses the song pipeline's RVC stage (song-pipeline/rvc_stage.py): the same RVC config overrides from the
Hankify config, the same voice/index resolution, the same chunking at quiet points with padding and a short
crossfade, and the same out-of-VRAM back-off. What it adds for the studio:

  * the RVC model stays loaded between requests (switching voices reloads it);
  * input and output are float32 WAV at the project's sample rate, so nothing outside RVC is quantized;
  * one constant gain for the whole vocal: RVC rescales any input whose peak is over 0.95 and any output over 0.99,
    chunk by chunk, which would put level steps at the chunk joins; the vocal is brought to a 0.5 peak first and the
    exact inverse gain is applied to the result;
  * stereo sources (backing vocals) can be converted channel by channel, keeping their stereo image;
  * the converted vocal is resampled back to the project rate (soxr VHQ) and trimmed/padded to the exact input length.

Protocol: studio/worker_protocol.py. Ops: convert, release, ping.
"""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "song-pipeline"))
import worker_protocol as wp  # noqa: E402
import hankify_config as cfg  # noqa: E402
import rvc_stage  # noqa: E402  (also sets RVC's env defaults: weight_root, index_root, ...)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

PEAK = 0.5


class RVC:
    def __init__(self):
        self.vc = None
        self.voice = None
        self.index = None
        self.config = None

    def setup(self, fp32=None):
        want32 = bool(cfg.RVC_FP32 if fp32 is None else fp32)
        if self.vc is not None and self.fp32 == want32:
            return
        if self.vc is not None:            # precision changed: start over
            self.release()
        os.chdir(cfg.RVC_DIR)
        sys.path.insert(0, cfg.RVC_DIR)
        argv = sys.argv
        sys.argv = [argv[0]]
        from configs.config import Config
        config = Config()
        sys.argv = argv
        import torch
        if want32 and config.is_half:
            config.is_half = False
            config.dtype = torch.float32
        self.fp32 = not config.is_half
        for name in ("x_pad", "x_query", "x_center", "x_max"):
            value = getattr(cfg, "RVC_" + name.upper())
            if value is not None:
                setattr(config, name, int(value))
        config.x_center = min(config.x_center, config.x_max)
        config.x_query = min(config.x_query, config.x_center)
        if cfg.RVC_LEAN_ATTENTION:
            import rvc_lean_attention
            rvc_lean_attention.install()
        from infer.vc.modules import VC
        self.config = config
        self.vc = VC(config)

    def load_voice(self, voice, index=None, fp32=None):
        self.setup(fp32)
        if self.voice == voice and self.index_override == index and self.vc is not None and getattr(self.vc, "net_g", None) is not None:
            return
        self.vc.get_vc(voice)
        if self.vc.net_g is None:
            raise RuntimeError(f"couldn't load the voice {voice}")
        from infer.vc.utils import get_index_path_from_model
        exact = os.path.join(os.environ["outside_index_root"], os.path.splitext(voice)[0] + ".index")
        if index:
            path = os.path.abspath(index)
        else:
            path = exact if rvc_stage._nonempty_index(exact) else get_index_path_from_model(voice, 0)
        if path and not rvc_stage._nonempty_index(path):
            path = ""
        self.voice, self.index_override, self.index = voice, index, path

    index_override = None
    fp32 = None

    def release(self):
        import gc
        import torch
        self.vc = None
        self.voice = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


rvc = RVC()


class Args:
    def __init__(self, req):
        self.f0_up_key = int(req.get("pitch", 0))
        self.f0_method = req.get("f0_method", "rmvpe")
        self.index_rate = float(req.get("index_rate", 0.75))
        self.rms_mix_rate = float(req.get("rms_mix_rate", 0.25))
        self.protect = float(req.get("protect", 0.33))


def convert_mono(data, sr, args, ctx, label, frac0, frac1):
    """One channel (float32 at sr) -> (float32 at RVC's rate, rate). Chunked exactly like rvc_stage.main."""
    total = len(data)
    bounds = [0] + rvc_stage.find_cuts(data, sr) + [total]
    parts = len(bounds) - 1
    pad = int(rvc_stage.SPLIT_PAD_SEC * sr)
    audios, pads, tgt_sr = [], [], None
    for i in range(parts):
        ctx.check()
        start = max(0, bounds[i] - (pad if i > 0 else 0))
        end = min(total, bounds[i + 1] + (pad if i < parts - 1 else 0))
        pads.append((bounds[i] - start, end - bounds[i + 1]))
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            sf.write(tmp, data[start:end], sr, subtype="FLOAT")
            try:
                this_sr, audio = rvc_stage.convert_one(rvc.vc, tmp, rvc.index, args, f"{label} part {i + 1}/{parts}")
            except SystemExit:
                raise RuntimeError(f"RVC conversion failed on {label} part {i + 1}/{parts} (see the worker log)")
        finally:
            os.unlink(tmp)
        tgt_sr = tgt_sr or this_sr
        audios.append(audio)
        ctx.progress(frac0 + (frac1 - frac0) * (i + 1) / parts, f"{label}: part {i + 1} of {parts}")
    half = round(rvc_stage.JOIN_XFADE_SEC / 2 * tgt_sr)
    trimmed = []
    for i, (audio, (pl, pr)) in enumerate(zip(audios, pads)):
        lo = round(pl / sr * tgt_sr) - (half if i > 0 else 0)
        hi = len(audio) - round(pr / sr * tgt_sr) + (half if i < parts - 1 else 0)
        trimmed.append(audio[max(0, lo):min(len(audio), hi)])
    out = trimmed[0]
    for audio in trimmed[1:]:
        out = rvc_stage.crossfade_concat(out, audio, 2 * half)
    if np.issubdtype(out.dtype, np.integer):
        out = out.astype(np.float32) / 32768.0
    return out.astype(np.float32), tgt_sr


def op_convert(req, ctx):
    import soxr
    t0 = time.time()
    for k in ("input", "output"):                      # RVC's setup changes directory: anchor relative paths
        req[k] = req[k] if os.path.isabs(req[k]) else os.path.join(REPO, req[k])
    rvc.load_voice(req["voice"], req.get("index"), req.get("fp32"))
    x, sr = sf.read(req["input"], dtype="float32", always_2d=True)       # (samples, channels)
    n = x.shape[0]
    stereo = req.get("stereo", False) and x.shape[1] > 1
    chans = [x[:, c] for c in range(x.shape[1])] if stereo else [x.mean(axis=1)]
    peak = max(float(np.abs(c).max()) for c in chans)
    gain = PEAK / peak if peak > 1e-6 else 1.0
    args = Args(req)
    outs = []
    for i, ch in enumerate(chans):
        label = f"channel {i + 1}" if stereo else "vocal"
        y, tsr = convert_mono(ch * gain, sr, args, ctx, label, i / len(chans), (i + 1) / len(chans))
        y = y / gain
        y = soxr.resample(y, tsr, sr, quality="VHQ") if tsr != sr else y
        y = y[:n] if len(y) >= n else np.concatenate([y, np.zeros(n - len(y), np.float32)])
        outs.append(y.astype(np.float32))
    out = np.stack(outs, axis=1)
    os.makedirs(os.path.dirname(req["output"]), exist_ok=True)
    sf.write(req["output"] + ".part.wav", out, sr, subtype="FLOAT")
    os.replace(req["output"] + ".part.wav", req["output"])
    import torch
    vram = round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None
    return {"output": req["output"], "seconds": round(time.time() - t0, 2), "audio_seconds": round(n / sr, 2),
            "rvc_sr": tsr, "channels": len(chans), "index": os.path.basename(rvc.index) if rvc.index else None,
            "precision": "fp16" if rvc.config.is_half else "fp32", "peak_vram_mib": vram}


def op_release(req, ctx):
    rvc.release()
    return {"released": True}


def op_ping(req, ctx):
    import torch
    info = {"voice": rvc.voice}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info.update(free_mib=free // 2 ** 20, total_mib=total // 2 ** 20, allocated_mib=torch.cuda.memory_allocated() // 2 ** 20)
    return info


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    wp.WorkerLoop("rvc", {"convert": op_convert, "release": op_release, "ping": op_ping},
                  {"pid": os.getpid(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}).run()
