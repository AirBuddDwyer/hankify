"""Stem separation engine for Hankify Studio (runs in the studio venv: torch + audio-separator).

The model architectures (BS-RoFormer, Mel-Band RoFormer) and their config handling come from audio-separator's
RoformerLoader; the inference loop is our own, the overlap-add scheme of ZFTurbo's Music-Source-Separation-Training
(MSST), which the community checkpoints are trained and scored with:

  * windows of the model's trained length (config audio.chunk_size, 8-20 s), not audio-separator's fixed
    ~3 s MDXC segments: RoFormers lose quality on short contexts;
  * `overlap` windows per position (step = chunk / overlap), each cross-faded with a linear ramp of chunk/10;
    the very first and last windows keep full weight at the song's edges;
  * the song is reflect-padded by (chunk - step) so its first and last seconds get as much context as the middle.

Everything stays float32 in memory. Models run at their own sample rate (44.1 kHz for every model in the registry);
a song at another rate is resampled for the model with soxr (VHQ), and the model's target stem is resampled back.
Complementary stems are then made by subtraction at the song's own rate, so the stems of a separation always add up
to the input exactly and the input is never resampled into the output.
"""
import gc
import os
import sys
import threading
import time
from collections import OrderedDict

import numpy as np
import soxr
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import registry  # noqa: E402

PRECISIONS = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


class _MSSTLoader(yaml.SafeLoader):
    """SafeLoader plus !!python/tuple used by MSST model configs."""


_MSSTLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))


class Cancelled(Exception):
    pass


def resample(x, sr_from, sr_to):
    """(channels, samples) float32, soxr very-high-quality. No-op when the rates match."""
    if sr_from == sr_to:
        return x
    return np.ascontiguousarray(soxr.resample(np.ascontiguousarray(x.T), sr_from, sr_to, quality="VHQ").T, dtype=np.float32)


def fit_length(x, n):
    """Trim or zero-pad the last axis to exactly n samples (resampling can be off by one)."""
    if x.shape[-1] == n:
        return x
    if x.shape[-1] > n:
        return x[..., :n]
    pad = np.zeros(x.shape[:-1] + (n - x.shape[-1],), dtype=x.dtype)
    return np.concatenate([x, pad], axis=-1)


def _window(chunk, fade):
    w = torch.ones(chunk)
    w[:fade] = torch.linspace(0, 1, fade)
    w[-fade:] = torch.linspace(1, 0, fade)
    return w


class LoadedModel:
    def __init__(self, entry, model, config, device, load_seconds):
        self.entry = entry
        self.model = model
        self.config = config
        self.device = device
        self.load_seconds = load_seconds
        training = config.get("training", {})
        self.instruments = [str(s) for s in training.get("instruments", [])]
        self.target = training.get("target_instrument")
        self.outputs = [self.target] if self.target else list(self.instruments)
        self.sample_rate = int(config.get("audio", {}).get("sample_rate", 44100))
        # The models' STFT (center=True, no explicit length) returns floor(len / hop) * hop samples, so windows are
        # made a whole number of hops long; otherwise each window's last few hundred samples come back missing.
        hop = int(config.get("model", {}).get("stft_hop_length") or config.get("audio", {}).get("hop_length") or 512)
        self.chunk = int(config["audio"]["chunk_size"]) // hop * hop
        self.bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        self.last_used = time.time()


class Engine:
    """Keeps separation models resident on one GPU (least recently used one evicted when the budget is exceeded)."""

    def __init__(self, device="cuda", precision="fp16", resident_gb=6.0, log=None):
        self.device = torch.device(device)
        self.precision = precision
        self.resident_bytes = resident_gb * 2 ** 30
        self.models = OrderedDict()
        self.lock = threading.RLock()
        self.log = log or (lambda m: print(m, file=sys.stderr, flush=True))

    # -- models
    def load(self, model_id):
        with self.lock:
            if model_id in self.models:
                self.models.move_to_end(model_id)
                lm = self.models[model_id]
                lm.last_used = time.time()
                return lm
            entry = registry.get(model_id)
            if not registry.is_installed(entry):
                raise RuntimeError(f"model {model_id} is not installed")
            with open(registry.config_path(entry)) as f:
                config = yaml.load(f, Loader=_MSSTLoader)        # MSST configs use !!python/tuple
            arch = entry["architecture"]
            if arch not in ("bs_roformer", "mel_band_roformer"):
                raise RuntimeError(f"{model_id}: architecture {arch!r} is not supported by this engine")
            config.setdefault("model", {})
            # audio-separator's loader detects the family from the config or file name; say it outright
            from audio_separator.separator.roformer.roformer_loader import RoformerLoader
            t0 = time.time()
            res = RoformerLoader().load_model(registry.checkpoint_path(entry), config, device="cpu")
            if not getattr(res, "success", False) or res.model is None:
                raise RuntimeError(f"{model_id}: {getattr(res, 'error_message', 'load failed')}")
            model = res.model.to(self.device).eval()
            lm = LoadedModel(entry, model, config, self.device, time.time() - t0)
            self.models[model_id] = lm
            self._evict(keep=model_id)
            self.log(f"loaded {model_id} ({lm.bytes / 2 ** 20:.0f} MiB weights, outputs {lm.outputs}, "
                     f"chunk {lm.chunk / lm.sample_rate:.1f}s) in {lm.load_seconds:.1f}s")
            return lm

    def _evict(self, keep=None):
        while sum(m.bytes for m in self.models.values()) > self.resident_bytes and len(self.models) > 1:
            victim = next(k for k in self.models if k != keep)
            self.unload(victim)

    def unload(self, model_id=None):
        with self.lock:
            for k in ([model_id] if model_id else list(self.models)):
                lm = self.models.pop(k, None)
                if lm is not None:
                    del lm.model
                    self.log(f"unloaded {k}")
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def resident(self):
        return [{"id": k, "mib": round(m.bytes / 2 ** 20), "idle_s": round(time.time() - m.last_used)} for k, m in self.models.items()]

    # -- inference
    @torch.inference_mode()
    def demix(self, lm, mix, overlap=2, batch_size=1, precision=None, progress=None, cancel=None):
        """Run a loaded model over mix (channels, samples) at the model's sample rate.
        Returns {stem: (channels, samples) float32} for the model's own outputs."""
        precision = precision or self.precision
        dtype = PRECISIONS[precision]
        chunk = lm.chunk
        overlap = max(1, int(overlap))
        step = max(1, chunk // overlap)
        fade = chunk // 10
        border = chunk - step
        x = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))
        channels, length = x.shape
        if channels == 1 and lm.config.get("model", {}).get("stereo", True):
            x = x.repeat(2, 1)
        padded = length > 2 * border and border > 0
        if padded:
            x = torch.nn.functional.pad(x[None], (border, border), mode="reflect")[0]
        total = x.shape[1]
        n_out = len(lm.outputs)
        result = torch.zeros((n_out, x.shape[0], total), dtype=torch.float32)
        counter = torch.zeros((1, 1, total), dtype=torch.float32)
        window = _window(chunk, fade)
        starts = list(range(0, total, step))         # as MSST: every window start inside the (padded) song
        done = 0
        for b in range(0, len(starts), batch_size):
            if cancel is not None and cancel():
                raise Cancelled()
            batch, spans = [], []
            for s in starts[b:b + batch_size]:
                part = x[:, s:s + chunk]
                n = part.shape[1]
                if n < chunk:
                    mode = "reflect" if n > chunk // 2 else "constant"
                    part = torch.nn.functional.pad(part[None], (0, chunk - n), mode=mode)[0]
                batch.append(part)
                spans.append((s, n))
            arr = torch.stack(batch).to(self.device, non_blocking=True)
            if dtype is not None and self.device.type == "cuda":
                with torch.autocast("cuda", dtype=dtype):
                    out = lm.model(arr)
            else:
                out = lm.model(arr)
            out = out.float()
            if out.dim() == 3:                 # (batch, channels, time) for single-stem models
                out = out[:, None]
            out = out.cpu()
            if out.shape[-1] < chunk:          # guard: a model returning a shorter window than it was given
                out = torch.nn.functional.pad(out, (0, chunk - out.shape[-1]))
            for j, (s, n) in enumerate(spans):
                w = window[:n].clone()
                if s == 0:
                    w[:fade] = 1.0
                if s + n >= total:
                    w[-min(fade, n):] = 1.0
                result[..., s:s + n] += out[j, ..., :n] * w
                counter[..., s:s + n] += w
            done += len(spans)
            if progress:
                progress(done / len(starts))
        est = (result / counter.clamp_min(1e-8)).numpy()
        np.nan_to_num(est, copy=False)
        if padded:
            est = est[..., border:border + length]
        est = est[..., :length]
        if mix.shape[0] == 1:
            est = est.mean(axis=1, keepdims=True)
        return {name: est[i] for i, name in enumerate(lm.outputs)}

    def separate(self, model_id, mix, sr, overlap=None, batch_size=None, precision=None, progress=None, cancel=None):
        """Separate mix (channels, samples) at sr. Returns (stems, info).

        stems: {"target": the model's target stem, "rest": mix - target, plus every output the model produces under
        its own name}, all at sr and exactly as long as mix. For a model without one target (multi-stem, or dual
        vocals+instrumental models) "target" is the model's first output and "rest" is still mix - target.
        """
        lm = self.load(model_id)
        params = lm.entry.get("params", {})
        overlap = overlap or params.get("overlap", 2)
        batch_size = batch_size or params.get("batch_size", 1)
        t0 = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        x = resample(mix, sr, lm.sample_rate)
        outs = self.demix(lm, x, overlap=overlap, batch_size=batch_size, precision=precision, progress=progress, cancel=cancel)
        n = mix.shape[-1]
        outs = {k: fit_length(resample(v, lm.sample_rate, sr), n) for k, v in outs.items()}
        target_name = lm.target or (lm.entry.get("target") if lm.entry.get("target") in outs else lm.outputs[0])
        stems = dict(outs)
        stems["target"] = outs[target_name]
        stems["rest"] = (mix - outs[target_name]).astype(np.float32)
        info = {"model": model_id, "outputs": lm.outputs, "target_stem": target_name, "overlap": overlap,
                "batch_size": batch_size, "precision": precision or self.precision, "model_sr": lm.sample_rate,
                "seconds": round(time.time() - t0, 3), "audio_seconds": round(n / sr, 3),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated(self.device) / 2 ** 20) if self.device.type == "cuda" else None}
        info["realtime_x"] = round(info["audio_seconds"] / max(info["seconds"], 1e-6), 1)
        return stems, info
