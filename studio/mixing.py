"""Vocal processing, mixing and mastering for Hankify Studio (studio venv: numpy, scipy, pedalboard, pyloudnorm, soxr).

Everything runs in float32/float64 at the project's own sample rate; nothing is resampled or quantized until export.
Filters that must not move audio in time (high-pass, the de-esser's band split) are zero-phase; pedalboard's
lookahead limiter delay is measured and removed, so every track stays sample-aligned with the instrumental.

Vocal chain (each stage optional; all neutral at 0):
  high-pass 80 Hz (4th-order, zero-phase) -> EQ (mud cut around 300 Hz, presence around 3 kHz, air shelf at 10 kHz)
  -> de-esser (5-10 kHz band ducked only where it jumps above the rest of the voice) -> compressor
  -> level match to the original lead (RMS over the frames where the original sings, 200 Hz-4 kHz band, because RVC's
     missing top end fools full-band loudness) -> user gain -> pan (constant power) -> reverb and delay sends.
Master: optional loudness normalization (integrated LUFS, ITU-R BS.1770 via pyloudnorm; default = the original
song's own loudness so A/B comparisons are level-matched) -> true-peak brick-wall limiter at the ceiling.
"""
import numpy as np
import pyloudnorm
import scipy.signal as ss
import soundfile as sf
import soxr
from pedalboard import BrickwallLimiter, Compressor, Delay, HighShelfFilter, PeakFilter, Pedalboard, Reverb

VOCAL_DEFAULTS = {"highpass_hz": 80, "mud_db": 0.0, "presence_db": 0.0, "air_db": 0.0, "deess_db": 0.0,
                  "compress": 0.0, "match_level": True, "gain_db": 0.0, "pan": None,
                  "reverb": 0.0, "reverb_size": 0.35, "delay": 0.0, "delay_beats": 0.5}
MASTER_DEFAULTS = {"loudness": "match", "target_lufs": -14.0, "ceiling_db": -1.0}


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(x.T), sr


def save(path, x, sr, subtype="FLOAT"):
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part.wav"
    sf.write(tmp, np.ascontiguousarray(np.atleast_2d(x).T), sr, subtype=subtype)
    os.replace(tmp, path)


def to_stereo(x):
    x = np.atleast_2d(x)
    return np.repeat(x, 2, axis=0) if x.shape[0] == 1 else x[:2]


def db(v):
    return 20 * np.log10(max(float(v), 1e-12))


def undb(d):
    return 10 ** (d / 20)


# ---------------------------------------------------------------- analysis
def active_mask(x, sr, floor_db=35.0, hop_s=0.02):
    """Frames (hop_s) where a vocal is actually singing: within floor_db of its loud frames."""
    m = np.atleast_2d(x).mean(axis=0)
    hop = int(sr * hop_s)
    n = len(m) // hop
    rms = np.sqrt((m[:n * hop].astype(np.float64) ** 2).reshape(n, hop).mean(axis=1) + 1e-12)
    d = 20 * np.log10(rms)
    return d > np.percentile(d, 95) - floor_db, hop


def band(x, sr, lo, hi):
    sos = ss.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return ss.sosfiltfilt(sos, x, axis=-1)


def match_gain_db(est, ref, sr):
    """Gain for est so its 200 Hz-4 kHz RMS over ref's singing frames equals ref's."""
    mask, hop = active_mask(ref, sr)
    if not mask.any():
        return 0.0
    def lvl(x):
        b = band(np.atleast_2d(x).mean(axis=0).astype(np.float64), sr, 200, 4000)
        n = len(mask) * hop
        fr = (b[:n] ** 2).reshape(len(mask), hop).mean(axis=1)
        return 10 * np.log10(fr[mask].mean() + 1e-20)
    return float(lvl(ref) - lvl(est))


def pan_of(x):
    """Constant-power pan position (-1 left .. +1 right) implied by a stereo track's channel energies."""
    x = np.atleast_2d(x)
    if x.shape[0] < 2:
        return 0.0
    l, r = np.sqrt(np.mean(x[0].astype(np.float64) ** 2)), np.sqrt(np.mean(x[1].astype(np.float64) ** 2))
    if l + r < 1e-9:
        return 0.0
    return float(np.clip(4 / np.pi * np.arctan2(r, l) - 1, -1, 1))


def tempo(x, sr):
    try:
        import librosa
        y = soxr.resample(np.atleast_2d(x).mean(axis=0), sr, 22050)
        bpm, _ = librosa.beat.beat_track(y=y, sr=22050)
        bpm = float(np.atleast_1d(bpm)[0])
        return bpm if 50 <= bpm <= 220 else None
    except Exception:  # noqa: BLE001
        return None


def true_peak_db(x, sr):
    up = soxr.resample(np.ascontiguousarray(np.atleast_2d(x).T), sr, sr * 4, quality="HQ")
    return db(np.abs(up).max())


def lufs(x, sr):
    meter = pyloudnorm.Meter(sr)
    x = np.atleast_2d(x).T.astype(np.float64)
    try:
        return float(meter.integrated_loudness(x))
    except ValueError:
        return float("-inf")


def peaks(x, buckets=1600):
    """[[min, max], ...] of the mono sum in `buckets` equal slices, for drawing a waveform."""
    m = np.atleast_2d(x).mean(axis=0)
    n = len(m)
    if n == 0:
        return []
    edges = np.linspace(0, n, buckets + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = m[a:max(b, a + 1)]
        out.append([round(float(seg.min()), 4), round(float(seg.max()), 4)])
    return out


# ---------------------------------------------------------------- processing
def deess(x, sr, max_db):
    """Duck the 5-10 kHz band where it rises above the rest of the voice; zero-phase, so nothing moves in time."""
    if max_db <= 0:
        return x
    x = np.atleast_2d(x).astype(np.float64)
    hi = band(x, sr, 5000, min(10000, sr / 2 * 0.95))
    rest = x - hi
    def env(v):
        e = np.abs(v).mean(axis=0)
        k = max(1, int(sr * 0.005))
        return np.convolve(e, np.ones(k) / k, mode="same") + 1e-9
    ratio_db = 20 * np.log10(env(hi) / env(rest))
    over = np.clip(ratio_db + 6.0, 0, None)           # only where sibilance is within 6 dB of the body or louder
    red = np.minimum(over, max_db)
    k = max(1, int(sr * 0.01))
    red = np.convolve(red, np.ones(k) / k, mode="same")
    return (rest + hi * undb(-red)[None]).astype(np.float32)


def highpass(x, sr, hz):
    if not hz:
        return x
    sos = ss.butter(4, hz, btype="highpass", fs=sr, output="sos")
    return ss.sosfiltfilt(sos, np.atleast_2d(x).astype(np.float64), axis=-1).astype(np.float32)


def pan_mono(x, pos):
    m = np.atleast_2d(x).mean(axis=0)
    th = (float(np.clip(pos, -1, 1)) + 1) * np.pi / 4
    return np.stack([m * np.cos(th) * np.sqrt(2), m * np.sin(th) * np.sqrt(2)]).astype(np.float32)


def vocal_chain(x, sr, p, reference=None, bpm=None):
    """Process a (converted) lead vocal. Returns (dry stereo, wet stereo sends, report)."""
    p = dict(VOCAL_DEFAULTS, **(p or {}))
    rep = {}
    y = highpass(x, sr, p["highpass_hz"])
    eq = []
    if p["mud_db"]:
        eq.append(PeakFilter(300, -abs(p["mud_db"]), 1.0))
    if p["presence_db"]:
        eq.append(PeakFilter(3000, p["presence_db"], 0.9))
    if p["air_db"]:
        eq.append(HighShelfFilter(10000, p["air_db"], 0.7))
    if eq:
        y = Pedalboard(eq)(np.ascontiguousarray(y, dtype=np.float32), sr)
    y = deess(y, sr, p["deess_db"])
    if p["compress"] > 0:
        a = float(p["compress"])
        mask, hop = active_mask(y, sr)
        m = np.atleast_2d(y).mean(axis=0)
        n = len(mask) * hop
        level = db(np.sqrt(np.mean((m[:n].reshape(len(mask), hop)[mask] ** 2)) + 1e-12)) if mask.any() else -20
        comp = Compressor(threshold_db=level + 3 - 9 * a, ratio=1.5 + 3 * a, attack_ms=8, release_ms=90)
        before = db(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)
        y = comp(np.ascontiguousarray(y, dtype=np.float32), sr)
        y = y * undb(before - db(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12))   # makeup to the same RMS
        rep["compressor_threshold_db"] = round(level + 3 - 9 * a, 1)
    g = 0.0
    if p["match_level"] and reference is not None:
        g = match_gain_db(y, reference, sr)
        rep["match_gain_db"] = round(g, 2)
    g += p["gain_db"]
    y = y * undb(g)
    pos = p["pan"] if p["pan"] is not None else (pan_of(reference) if reference is not None else 0.0)
    rep["pan"] = round(pos, 3)
    dry = pan_mono(y, pos)
    wet = np.zeros_like(dry)
    if p["reverb"] > 0:
        rv = Reverb(room_size=p["reverb_size"], damping=0.45, wet_level=1.0, dry_level=0.0, width=1.0)
        wet += rv(np.ascontiguousarray(dry), sr) * undb(-24 + 18 * p["reverb"])
    if p["delay"] > 0:
        beat = 60.0 / bpm if bpm else 0.5
        dl = Delay(delay_seconds=min(2.0, beat * p["delay_beats"]), feedback=0.25, mix=1.0)
        wet += dl(np.ascontiguousarray(dry), sr) * undb(-26 + 18 * p["delay"])
        rep["delay_seconds"] = round(beat * p["delay_beats"], 3)
    return dry.astype(np.float32), wet.astype(np.float32), rep


def limiter_latency(sr, ceiling_db, lookahead_ms=5.0):
    """Samples of delay pedalboard's brick-wall limiter adds (measured with an impulse; removed after limiting)."""
    imp = np.zeros((2, sr), dtype=np.float32)
    imp[:, 1000] = 0.01
    out = BrickwallLimiter(ceiling_db=ceiling_db, lookahead_ms=lookahead_ms, true_peak=True)(imp, sr)
    return int(np.argmax(np.abs(out[0]))) - 1000


def master(x, sr, p, reference=None):
    """Loudness normalize (optional) then true-peak limit. Returns (audio, report)."""
    p = dict(MASTER_DEFAULTS, **(p or {}))
    x = np.atleast_2d(x).astype(np.float32)
    rep = {"input_lufs": round(lufs(x, sr), 2), "input_true_peak_db": round(true_peak_db(x, sr), 2)}
    target = None
    if p["loudness"] == "match" and reference is not None:
        target = lufs(reference, sr)
    elif p["loudness"] == "target":
        target = float(p["target_lufs"])
    if target is not None and np.isfinite(target) and np.isfinite(rep["input_lufs"]):
        x = x * undb(target - rep["input_lufs"])
        rep["target_lufs"] = round(target, 2)
    lat = limiter_latency(sr, p["ceiling_db"])
    padded = np.concatenate([x, np.zeros((x.shape[0], max(lat, 0)), np.float32)], axis=1)
    y = BrickwallLimiter(ceiling_db=p["ceiling_db"], lookahead_ms=5.0, true_peak=True)(np.ascontiguousarray(padded), sr)
    y = y[:, lat:lat + x.shape[1]] if lat > 0 else y[:, :x.shape[1]]
    rep.update(limiter_latency_samples=lat, output_lufs=round(lufs(y, sr), 2), output_true_peak_db=round(true_peak_db(y, sr), 2))
    return y.astype(np.float32), rep
