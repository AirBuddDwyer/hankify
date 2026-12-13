"""Timing alignment between an original vocal and its converted version (numpy only).

A converted vocal has the same words at the same times but a different timbre, so waveform cross-correlation is
unreliable. Their loudness envelopes still line up syllable by syllable: both are reduced to a 1 ms RMS envelope
(log-compressed so quiet phrases count too), the normalized cross-correlation is searched within +-max_ms, and the
peak is refined to a fraction of a millisecond with a parabola through its neighbours. The result is a sample offset
at the audio's own rate plus a confidence (the peak correlation, 0-1).
"""
import numpy as np


def envelope(x, sr, hop_s=0.001):
    x = np.atleast_2d(x).astype(np.float64).mean(axis=0)
    hop = max(1, int(round(sr * hop_s)))
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float64), hop
    e = np.sqrt((x[:n * hop] ** 2).reshape(n, hop).mean(axis=1) + 1e-12)
    e = np.log10(e + 1e-4)
    return e - e.mean(), hop


def measure(ref, est, sr, max_ms=150):
    """Offset (samples, float) to *delay* est by so it lines up with ref (negative = est is late), and confidence."""
    a, hop = envelope(ref, sr)
    b, _ = envelope(est, sr)
    n = min(len(a), len(b))
    if n < 2:
        return 0.0, 0.0
    a, b = a[:n], b[:n]
    m = min(int(max_ms / 1000 / (hop / sr)), n - 1)
    if m < 1:
        return 0.0, 0.0
    size = 1 << int(np.ceil(np.log2(2 * n)))
    xc = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    xc /= (np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)) + 1e-12)
    lags = np.concatenate([np.arange(0, m + 1), np.arange(-m, 0)])
    vals = np.concatenate([xc[:m + 1], xc[-m:]])
    i = int(np.argmax(vals))
    lag, peak = float(lags[i]), float(vals[i])
    # parabolic refinement between neighbouring lags (only at a concave maximum)
    li = lags[i]
    left = xc[(li - 1) % size]
    right = xc[(li + 1) % size]
    denom = left - 2 * xc[li % size] + right
    if denom < -1e-12:
        lag += max(-0.5, min(0.5, 0.5 * (left - right) / denom))
    return lag * hop, max(0.0, min(1.0, peak))


def shift(x, samples):
    """Delay (positive) or advance (negative) x by an integer number of samples, keeping its length."""
    s = int(round(samples))
    if s == 0:
        return x
    out = np.zeros_like(x)
    if s > 0:
        out[..., s:] = x[..., :-s]
    else:
        out[..., :s] = x[..., -s:]
    return out
