"""Objective measures for separations (numpy only). All take (channels, samples) float arrays at the same rate.

sdr        The "new" SDR of the Music Demixing Challenge / MVSep:  10 log10( sum s^2 / sum (s - est)^2 ), over the
           whole track and both channels. No allowed distortion filter (unlike BSSEval v4's SDR).
si_sdr     Scale-invariant SDR (Le Roux et al., 2019), per channel then averaged: the estimate is optimally scaled
           onto the reference first, so a pure gain error doesn't count.
excess_db  "Bleed": energy the estimate has *above* the reference, per time-frequency bin, relative to the reference
           energy (STFT 2048/512, both channels):  10 log10( sum max(|E|-|S|, 0)^2 / sum |S|^2 ).  Lower is better.
           Something present in the estimate that isn't in the true stem (another instrument leaking in, noise).
missing_db "Loss": the same for energy *missing* from the estimate:  10 log10( sum max(|S|-|E|, 0)^2 / sum |S|^2 ).
           Lower is better (thin, over-cleaned stems score high).
           These two are our own definitions in the spirit of MVSep's bleedless/fullness, not the same numbers.
stereo     Side/mid energy ratio (dB) of reference and estimate; their difference shows lost or added width.
recon_db   How well a set of stems adds back up to the mixture: 10 log10( sum (mix - sum stems)^2 / sum mix^2 ).
lag        Integer sample offset that best aligns estimate to reference (cross-correlation over the loudest part);
           0 means sample-aligned.
"""
import numpy as np

EPS = 1e-10


def sdr(ref, est):
    num = np.sum(ref.astype(np.float64) ** 2)
    den = np.sum((ref.astype(np.float64) - est) ** 2)
    return float(10 * np.log10((num + EPS) / (den + EPS)))


def si_sdr(ref, est):
    out = []
    for r, e in zip(np.atleast_2d(ref).astype(np.float64), np.atleast_2d(est).astype(np.float64)):
        r = r - r.mean()
        e = e - e.mean()
        a = np.dot(e, r) / (np.dot(r, r) + EPS)
        t = a * r
        out.append(10 * np.log10((np.sum(t ** 2) + EPS) / (np.sum((e - t) ** 2) + EPS)))
    return float(np.mean(out))


def _mag(x, n_fft=2048, hop=512):
    x = np.atleast_2d(x).astype(np.float32)
    win = np.hanning(n_fft).astype(np.float32)
    frames = 1 + max(0, (x.shape[-1] - n_fft) // hop)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    out = []
    for ch in x:
        seg = ch[idx] * win
        out.append(np.abs(np.fft.rfft(seg, axis=-1)))
    return np.stack(out)


def excess_missing(ref, est, n_fft=2048, hop=512):
    """(excess_db, missing_db) as defined above. Computed in blocks to bound memory on full songs."""
    block = hop * 2000
    ex = miss = tot = 0.0
    n = ref.shape[-1]
    for a in range(0, n, block):
        b = min(n, a + block + n_fft)
        S = _mag(ref[..., a:b], n_fft, hop)
        E = _mag(est[..., a:b], n_fft, hop)
        d = E - S
        ex += float(np.sum(np.maximum(d, 0) ** 2))
        miss += float(np.sum(np.maximum(-d, 0) ** 2))
        tot += float(np.sum(S ** 2))
    return float(10 * np.log10((ex + EPS) / (tot + EPS))), float(10 * np.log10((miss + EPS) / (tot + EPS)))


def side_mid_db(x):
    x = np.atleast_2d(x).astype(np.float64)
    if x.shape[0] < 2:
        return None
    mid = (x[0] + x[1]) / 2
    side = (x[0] - x[1]) / 2
    return float(10 * np.log10((np.sum(side ** 2) + EPS) / (np.sum(mid ** 2) + EPS)))


def recon_db(mix, stems):
    total = np.zeros_like(mix, dtype=np.float64)
    for s in stems:
        total += s
    return float(10 * np.log10((np.sum((mix - total) ** 2) + EPS) / (np.sum(mix.astype(np.float64) ** 2) + EPS)))


def lag(ref, est, sr, max_ms=200, window_s=20):
    """Best integer offset (samples) of est relative to ref, searched within +-max_ms, on the loudest window_s."""
    r = np.atleast_2d(ref).mean(axis=0).astype(np.float64)
    e = np.atleast_2d(est).mean(axis=0).astype(np.float64)
    n = min(len(r), len(e))
    w = min(n, int(window_s * sr))
    hop = max(1, w // 4)
    starts = range(0, max(1, n - w + 1), hop)
    s0 = max(starts, key=lambda s: np.sum(r[s:s + w] ** 2))
    a, b = r[s0:s0 + w], e[s0:s0 + w]
    m = int(max_ms * sr / 1000)
    size = 1 << int(np.ceil(np.log2(2 * w)))
    xc = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    cand = np.concatenate([xc[:m + 1], xc[-m:]])
    lags = np.concatenate([np.arange(0, m + 1), np.arange(-m, 0)])
    return int(lags[int(np.argmax(cand))])


def stem_report(ref, est, sr=44100, full=True):
    out = {"sdr": round(sdr(ref, est), 3), "si_sdr": round(si_sdr(ref, est), 3)}
    if full:
        ex, miss = excess_missing(ref, est)
        out.update(excess_db=round(ex, 2), missing_db=round(miss, 2))
        sr_ref, sr_est = side_mid_db(ref), side_mid_db(est)
        if sr_ref is not None:
            out.update(stereo_ref_db=round(sr_ref, 2), stereo_est_db=round(sr_est, 2))
        out["lag"] = lag(ref, est, sr)
    return out
