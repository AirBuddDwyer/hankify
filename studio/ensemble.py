"""Combining several models' estimates of the same stem (studio venv; torch for the STFTs).

Every estimate must be sample-aligned and the same length (the separation engine guarantees both, and the benchmark
checks it with metrics.lag). Each channel is combined on its own, so stereo is kept. Spectral methods use a 2048-point
Hann STFT with hop 512 (75 % overlap, which reconstructs exactly) and work on the complex values, so phase stays with
the magnitude it came with: averaging complex bins of two aligned, highly correlated estimates does not cancel, and the
selection methods never mix the magnitude of one estimate with the phase of another.

    avg_wave        weighted mean of the waveforms
    median_wave     per-sample median (needs 3+ estimates to differ from avg_wave)
    avg_fft         weighted mean of the complex spectra (same as avg_wave up to rounding: the STFT is linear)
    min_fft         per bin, the estimate with the smallest magnitude (UVR "min spec": least bleed, can sound thin)
    max_fft         per bin, the estimate with the largest magnitude (UVR "max spec": fullest, most bleed)
    median_fft      per bin, the estimate with the median magnitude
    confidence_fft  per bin, estimates weighted by how decisive their implied mask is: |2 m - 1| with
                    m = |estimate| / |mixture| clipped to [0, 1], so a model that is sure a bin is (or isn't) the
                    stem outweighs one that splits it. Needs the mixture.
"""
import numpy as np
import torch

N_FFT, HOP = 2048, 512
ALGORITHMS = ("avg_wave", "median_wave", "avg_fft", "min_fft", "max_fft", "median_fft", "confidence_fft")


def _stft(x, device):
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    return torch.stft(t, N_FFT, HOP, window=torch.hann_window(N_FFT, device=device), return_complex=True)


def _istft(spec, length, device):
    return torch.istft(spec, N_FFT, HOP, window=torch.hann_window(N_FFT, device=device), length=length).cpu().numpy()


def combine(estimates, algorithm="avg_wave", weights=None, mixture=None, device="cpu", power=1.0):
    """estimates: list of (channels, samples) arrays. Returns one (channels, samples) float32 array."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown ensemble algorithm {algorithm!r}; one of {', '.join(ALGORITHMS)}")
    if len(estimates) == 1:
        return np.asarray(estimates[0], dtype=np.float32)
    shapes = {e.shape for e in estimates}
    if len(shapes) != 1:
        raise ValueError(f"estimates differ in shape: {shapes}")
    k = len(estimates)
    w = np.ones(k) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (k,) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be one non-negative number per estimate")
    w = w / w.sum()
    x = np.stack([np.asarray(e, dtype=np.float32) for e in estimates])       # (k, channels, samples)
    if algorithm == "avg_wave":
        return np.tensordot(w, x, axes=1).astype(np.float32)
    if algorithm == "median_wave":
        return np.median(x, axis=0).astype(np.float32)
    channels, length = x.shape[1], x.shape[2]
    out = np.empty((channels, length), dtype=np.float32)
    dev = torch.device(device)
    for c in range(channels):
        specs = torch.stack([_stft(x[i, c], dev) for i in range(k)])          # (k, freq, frames) complex
        if algorithm == "avg_fft":
            wt = torch.tensor(w, dtype=torch.float32, device=dev)[:, None, None]
            spec = (specs * wt).sum(0)
        elif algorithm in ("min_fft", "max_fft", "median_fft"):
            mag = specs.abs()
            if algorithm == "min_fft":
                idx = mag.argmin(0)
            elif algorithm == "max_fft":
                idx = mag.argmax(0)
            else:
                idx = mag.argsort(0)[(k - 1) // 2]
            spec = torch.gather(specs, 0, idx[None]).squeeze(0)
        else:  # confidence_fft
            if mixture is None:
                raise ValueError("confidence_fft needs the mixture")
            mix = _stft(np.asarray(mixture[c], dtype=np.float32), dev).abs()
            m = (specs.abs() / (mix[None] + 1e-8)).clamp(0, 1)
            conf = (2 * m - 1).abs() ** power + 1e-3
            conf = conf * torch.tensor(w, dtype=torch.float32, device=dev)[:, None, None]
            spec = (specs * conf).sum(0) / conf.sum(0)
        out[c] = _istft(spec, length, dev)
    return out
