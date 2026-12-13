# Song Studio

Song Studio replaces the lead vocal of a finished song with your RVC voice and rebuilds the song around it. It is the
third tab of Hankify Web (`/#studio`), next to Songs and Microphone, and shares their voices, RVC engine and GPUs.

1. Import: the upload is decoded once to 32-bit float PCM at its own sample rate (stereo).
2. Separate: vocals and instrumental, with one RoFormer model or an ensemble of several. Optionally the instrumental
   is split further into 4 stems (drums, bass, other) or 6 stems (drums, bass, guitar, piano, other).
3. Lead and backing: a karaoke model takes the lead vocal out of the song; backing = all vocals − lead.
4. Clean up (optional): instrument bleed, reverb/echo and noise removal on the lead before conversion. What is
   removed is kept as a stem ("Removed ambience") so you can bring some of it back.
5. Convert: Hankify's RVC engine with your voice (pitch, index strength, protect, dynamics, RMVPE), then the
   converted vocal is measured against the original lead and shifted onto it to the sample.
6. Mix: vocal chain (level matched to the original singer, EQ, de-esser, compressor, pan matched to the original,
   reverb and tempo-synced delay sends), backing vocals kept / converted / left out, every stem on a fader.
7. Master: loudness matched to the original song (or −14 LUFS, or untouched) and a true-peak brick-wall limiter.
8. Export: WAV or FLAC (16/24-bit, or 32-bit float WAV) of the song and a zip of every stem plus a `project.json`
   with every setting and model used, for Logic Pro or any DAW.

**Replace Vocals** runs every step. Each step also has its own Run/Redo button. Everything is cached by content (the
song's SHA-256, the keys of a step's inputs, its settings and model versions), so repeating a step with nothing changed
is instant, changing the voice redoes only conversion → mix → master, and changing the effects or the mixer redoes only
mix → master (a few seconds). Several projects can share the same cached separation.

## Using it

- **Listen** keeps three views in sample-exact sync: *Original* (the song), *Mix* (every stem live in the browser,
  with mute/solo/faders), *Final* (the rendered master). Switch while it plays to A/B. "Hear the original vocal" /
  "Hear the new vocal" solo one against the other. Fader moves are heard immediately; the "Update" bar renders them
  into the final song.
- **Settings**: voice, pitch, quality preset, 2/4/6 stems, lead/backing split, backing vocals (keep the original,
  convert them too, leave them out), reverb/bleed/noise cleanup. *Advanced* overrides any preset choice: which vocal
  models (2+ are ensembled), the ensemble method, window overlap, precision, karaoke models, the reverb model, RVC's
  index strength / protect / dynamics, pitch tracker, full-precision RVC.
- **Compare with stems from elsewhere**: import vocals/instrumental made by another tool (e.g. Logic Pro's Stem
  Splitter: export the stems from the song's start). They are decoded at the song's rate, lined up with our stems
  (cross-correlation, reported in ms) and added to the mixer muted, ready to solo against ours.
- **From a link**: paste a YouTube (or any site yt-dlp supports) link instead of dropping a file, on the Studio list
  and in the Songs and Microphone tabs too. The highest-quality m4a (AAC) audio stream is downloaded as served, never
  re-encoded: `yt-dlp -f "bestaudio[ext=m4a]"` (format 140, ~128 kbps, on most YouTube videos; a higher-bitrate m4a
  when a video has one). It is lossy at the source, so it can't sound better than that. Single videos only, up to an
  hour. In the Studio the download is part of the Import step (progress, cancel); the project keeps the link.
  yt-dlp is pinned in the studio venv; when YouTube changes and links start failing, update it with
  `uv pip install --python .venv-studio/bin/python -U "yt-dlp[default]"`.
- **Batch**: drop several songs on the Studio list. With "Replace vocals right away" ticked, each one
  becomes a project and runs completely with the settings of the project you last worked on (minus its mixer moves).
  With two GPUs, two songs are processed at once.
- **Separation models** (bottom of the project list): every registered model with its source, license, MVSep score,
  our measurements, and Install/Remove. Models also download on first use, never before.

## Architecture

### What was already here

Hankify was a pipeline of separate stage scripts (`song-pipeline/`): `uvr_stage.py` (UVR5 or audio-separator 0.30
with MDX23C-InstVoc HQ and the MDX-Net Karaoke 2 split), `rvc_stage.py` (RVC-WebUI's `VC` with chunking at quiet points,
OOM back-off and Hankify's VRAM/precision config), and `combine_*.py` mixers, each run as a subprocess per song and
exiting afterwards. The web UI (`webui/server.py`, standard library only) queues jobs with one worker thread per
configured GPU, runs `pipeline.py` per job and manages voices (`voice_import.py`, RVC's weights/indices folders).

What the studio reuses: the voices and their resolution rules, `rvc_stage.py` itself (chunking, padding, crossfades,
OOM back-off, Config overrides: imported, not copied), `hankify_config` (paths, RVC precision/attention/chunk keys,
the per-machine config), the web server (HTTP, TLS, uploads, range-served audio), the page's design system, and its
GPU job workers (the studio shares their GPU slots instead of running a second, competing queue).

What is new (`studio/` and `webui/studio_*`):

| file | runs in | what |
|---|---|---|
| `studio/models.json`, `registry.py` | server | separation model registry, download/verify/remove |
| `studio/separation.py` | studio venv | inference engine: RoFormer models resident on a GPU, MSST-style overlap-add |
| `studio/ensemble.py` | studio venv | combining estimates (7 methods) |
| `studio/mixing.py` | studio venv | vocal chain, mix, loudness, true-peak limiting, waveform peaks |
| `studio/align.py` | both | timing offset measurement and correction |
| `studio/sep_worker.py` | studio venv | persistent separation/DSP worker (one per GPU + one CPU) |
| `studio/rvc_worker.py` | RVC venv | persistent RVC worker (one per GPU), reusing `rvc_stage.py` |
| `studio/worker_protocol.py`, `workers.py` | both / server | JSON-lines protocol, worker processes (start, idle stop, restart) |
| `studio/project.py` | server | projects, presets, the stage graph, cache keys, the runner |
| `webui/studio_api.py` | server | GPU scheduler and `/api/studio/*` |
| `webui/studio.js`, `studio.css` | browser | the Studio tab |
| `studio/bench.py`, `metrics.py`, `musdb_fetch.py` | studio venv | benchmark |

The studio has its own venv (`.venv-studio`, `studio/install.sh`, pinned in `studio/requirements.txt`): current
audio-separator needs numpy 2 while RVC's stack is on numpy 1, and the new models run best on a current PyTorch
(2.15, CUDA 13.2 wheels). RVC keeps running in its own venv. The two never share a process; they exchange float32
WAV files in the cache.

### Workers and GPUs

The web server never runs inference. Each GPU gets up to two long-lived worker processes (separation, RVC),
started on first use and pinned with `CUDA_VISIBLE_DEVICES`; a CPU worker does mixing, mastering, alignment, analysis
and format conversion. Models stay loaded between steps (separation models are evicted least-recently-used past
`STUDIO_RESIDENT_GB`, default 4 GiB of weights); a worker stops after `studio_worker_idle_s` (600 s) without work so its
VRAM goes back to the rest of the machine, and restarts transparently next time (≈1 s plus model load). A crashed
worker fails only the step it was running, with its log path; the next step restarts it.

Scheduling: each GPU is a slot used by one thing at a time, a studio step or one of Hankify's own song/recording
jobs (they wait for each other, and before a Hankify job starts on a card the studio workers there unload their models).
A step goes to the free GPU with the most free memory, so independent steps run side by side when there are two
cards: the members of an ensemble, the two karaoke models of the Maximum preset, two projects of a batch. On one GPU
the same steps simply queue: everything works with a single card (and on CPU, slowly).

VRAM: GPUs are often shared with other programs, and a card that also drives a display fails badly when its free
memory reaches zero. Every worker caps its own CUDA allocations
(`torch.cuda.set_per_process_memory_fraction`, recomputed before each step) so the card always keeps a reserve free:
3 GiB on a card driving a display, 1.5 GiB otherwise (`studio_vram_reserve_mib` overrides, as a number or per GPU).
An out-of-memory step unloads the cached models and retries at batch size 1, then on the other GPU, before failing.
The Processing panel shows each card's memory, utilisation, what it is doing and recent step timings.

No NVLink or model parallelism: every model fits easily on one card, and running different models on different cards
is what buys time (measured below).

## Separation: research and choices

Researched 2026-12-13. Sources: the MVSep Multisong leaderboard (https://mvsep.com/quality_checker/multisong_leaderboard,
held-out multitrack songs, SDR = 10·log10(Σs²/Σ(s−ŝ)²), the MDX definition), audio-separator 0.49.1's model list and
checksums, the model authors' Hugging Face repos.

**Where the state of the art is.** The best Multisong vocal scores are MVSep's own models and ensembles: MVSep Ensemble
(12.48 dB vocals / 18.79 instrumental, 2026-11-20), BS-RoFormer 124 bands (12.33), SubRoformer, PolarFormer. As far as
we could find they are not downloadable and run only on mvsep.com, so they are out (Song Studio runs fully locally).
The best public checkpoints:

| model | MVSep Multisong vocals / instrumental SDR | public | license |
|---|---|---|---|
| BS-RoFormer **Leap** (unwa), vocals | 11.79 / 18.10 (overlap 2) | HF pcunwa/BS-Roformer-Leap | not stated |
| BS-RoFormer **Leap Xe** (unwa), vocals | 11.76 / 18.07 | same repo | not stated |
| BS-RoFormer HyperACE v2 (unwa), vocals | 11.40 / 17.71 | HF pcunwa/BS-Roformer-HyperACE | not stated |
| Mel-RoFormer **deux** (becruily), dual | 11.36 / 17.52 | HF becruily/mel-band-roformer-deux | CC BY-NC 4.0 |
| BS-RoFormer Resurrection (unwa) | 11.34 / 17.64 | HF + audio-separator | not stated |
| BS-RoFormer SW (6 stems) | 11.30 / 17.51; bass 14.62, drums 14.11, guitar 9.05, piano 7.83, other 8.72 | audio-separator | not stated |
| Mel-RoFormer Big Beta 6X (unwa) | 11.11 / 17.42 | audio-separator | not stated |
| SCNet XL (MVSep) | 10.97–11.11 / 17.28–17.42 | MVSep-hosted entries | — |
| Mel-RoFormer Kim | 10.98–11.08 / 17.28–17.39 | audio-separator | not stated |
| BS-RoFormer ViperX 1297 (ep 317) | 10.93–10.98 / 17.24 | audio-separator | not stated |

Common baseline checkpoints (`model_bs_roformer_ep_317_sdr_12.9755`, `ep_368_sdr_12.9628`,
`vocals_mel_band_roformer`) are all in the registry; their "12.97 / 12.96" names are the authors' own validation
numbers, not Multisong (where they score ≈10.9–11.1). Leap and Leap Xe are about 0.8 dB better on held-out songs.

Not integrated, with reasons:
- **HyperACE** ships its own modified `bs_roformer.py`; loading it means executing third-party model code, and it
  scores below Leap anyway.
- **SCNet XL**: not in audio-separator (it needs MSST's SCNet code); the MVSep entries score below Leap on vocals and
  below BS-RoFormer SW on bass/drums.
- **BS-RoFormer 124-band, SubRoformer, PolarFormer**: MVSep-only.
- **Logic Pro's Stem Splitter**: no published objective scores exist; the "compare" tools above measure it against
  ours on your own material (listening) or on MUSDB18 (numbers).

**Backend.** audio-separator (nomadkaraoke/python-audio-separator) 0.49.1 is used for the model architectures (its
BS-RoFormer / Mel-Band RoFormer implementations with the newer config keys), its catalogue, download mirrors and
published SHA-256s. Its own inference path was not used, for measured reasons: it runs RoFormers on fixed ~3 s windows
(`segment_size` 256 MDXC frames) instead of the 8–20 s windows the checkpoints were trained on; it caps output peaks
at ≤ 1.0 (breaking exact stem sums); its in-memory API takes only models from its own list (Leap and deux aren't); and
it is built to load a model per call. The studio engine (`studio/separation.py`) is the overlap-add scheme of
ZFTurbo's Music-Source-Separation-Training (the scheme these checkpoints are trained and scored with): windows of the
model's trained length (rounded to whole STFT hops, measured necessary: the models return ⌊n/hop⌋·hop samples),
`overlap` windows per position with linear cross-fades of chunk/10, reflect padding so the song's edges get full
context, float32 accumulation, fp16/bf16 autocast or fp32. YAML configs are loaded with a restricted `SafeLoader`
(adding only `!!python/tuple`), checkpoints are loaded through `audio-separator`'s `RoformerLoader`, and downloads are
SHA-256 verified against the registry (or pinned on first download). lucidrains/BS-RoFormer is the architecture's reference implementation
(no trained weights); MSST is the training framework whose inference we reproduce; the UVR GUI remains what Hankify's
Songs tab can drive.

**Exact stems.** A model's target stem is resampled back to the song's rate (only when the song isn't 44.1 kHz) and
everything else is derived by subtraction at the song's own rate: instrumental = mix − vocals, backing = vocals − lead,
"removed ambience" = lead − cleaned lead, and in 4/6-stem mode the SW model's residual is added to "other". So the
stems of a project always add back to the original song bit-for-bit (float rounding: ≈ −150 dB), the original is
never resampled into any stem, and nothing in the instrumental can be lost between stems.

**Lead and backing.** Karaoke models run on the *full mix*, not on the separated vocals: measured on a real song,
the BS-RoFormer karaoke model (frazer & becruily) put almost everything into "backing" when given an isolated vocal
(lead −30 dB below the rest), but tracked the lead correctly from the mix, which is what these models are trained and
ranked on. Backing = separated vocals − lead. The step reports lead/backing levels and warns if the lead is missing.

## Conversion, timing and fidelity

- Sample rates: the song's own rate end to end; resampling only into a model's rate (44.1 kHz) and out of RVC's
  (40/48 kHz), with soxr's very-high-quality mode.
- Precision: float32 everywhere except inside RVC, whose pipeline returns 16-bit samples (RVC's own design); the
  worker converts at a constant gain chosen so RVC's per-chunk input/output normalization never triggers (it rescales
  any chunk peaking over 0.95/0.99, which would put level steps at chunk joins), then restores the level exactly.
- No lossy step anywhere in processing or export. The browser preview is 16-bit FLAC (lossless at 16 bits).
- Length: every stem and the final song have exactly the original's sample count.
- Timing: RVC's output is measured against its input on log-RMS envelopes (1 ms frames, normalised
  cross-correlation within ±150 ms, sub-frame parabolic refinement) and shifted when the match is confident (≥ 0.5).
  Measured: −1.95 ms on a 5-minute song (−1.1 … −6.1 ms in 30 s windows, no drift), −1.17 ms on a 45 s excerpt,
  0.13 ms after dereverb. The applied offset and its confidence are shown on the Convert step.
- Level and position: the converted lead is level-matched to the original lead on the 200 Hz–4 kHz band over the
  frames where the original sings (RVC's missing top end fools full-band loudness), and panned to the original's
  measured left/right balance.
- Clipping: everything is summed in float; the master's lookahead limiter has true-peak detection (pedalboard 0.9.26
  `BrickwallLimiter(true_peak=True)`); its latency is measured and compensated (it is 0 in this version). Integer
  exports are clipped only at full scale, after the −1 dBTP ceiling.
- Backing vocals converted with RVC are converted channel by channel, keeping their stereo spread.

## Quality presets

| preset | vocals | lead/backing | cleanup | RVC | measured |
|---|---|---|---|---|---|
| **Fast** | BS-RoFormer Leap, overlap 2, fp16 | no split | none | fp16 | 12.69 dB vocal SDR, 14.7× realtime |
| **High quality** (default) | BS-RoFormer Leap Xe, overlap 4, fp16 | BS-RoFormer karaoke (frazer & becruily) | none | fp16 | 12.89 dB, 5.0× realtime |
| **Maximum** | Leap Xe + Leap averaged, overlap 4, fp16, one model per GPU | frazer & becruily + becruily Mel karaoke, averaged | reverb removed (anvuew) | fp32 | 12.91 dB; a 5:14 song end to end in 4 min 23 s |

Every choice comes from the benchmark below, not from model names: fp32 separation scored identically to fp16 (12.782 vs
12.782 dB) at 2.4× the time, so no preset uses it; 4× overlap is worth +0.10 dB; Leap Xe + Leap is the only ensemble
that beat its best member, and only slightly (+0.07 dB at overlap 2, +0.03 dB at overlap 4), so Maximum keeps it only
because, on two GPUs, the second model runs alongside the first at little wall-clock cost. Everything is overridable in
*Advanced*. The karaoke and cleanup choices can't be scored on MUSDB18 (it has no lead/backing or dry/wet references):
they follow MVSep's lead/back leaderboard and our own listening/level checks, and that is stated, not measured.

## Benchmark

10 MUSDB18-HQ test tracks (every fifth, 42 minutes of music), mean SDR over full tracks, on one
RTX 3090. Full tables, including SI-SDR, bleed/loss and every ensemble, are in
[studio-benchmarks.md](studio-benchmarks.md).

| | vocals | instrumental | speed | peak VRAM |
|---|---|---|---|---|
| Leap Xe + Leap, averaged, overlap 4 | **12.91** | **19.04** | (two GPUs) | 2.0 GB each |
| BS-RoFormer Leap Xe, overlap 4 | 12.89 | 19.02 | 5.0× | 2.0 GB |
| BS-RoFormer Leap Xe | 12.78 | 18.91 | 10.2× | 2.0 GB |
| BS-RoFormer Leap Xe, fp32 | 12.78 | 18.91 | 4.2× | 2.7 GB |
| BS-RoFormer Leap | 12.69 | 18.82 | 14.7× | 1.5 GB |
| Mel-RoFormer Kim FT2 Bleedless | 12.29 | 18.42 | 26.6× | 1.7 GB |
| Mel-RoFormer Big Beta 6X | 12.25 | 18.38 | 12.0× | 2.6 GB |
| BS-RoFormer Revive 2 | 12.23 | 18.36 | 12.5× | 1.5 GB |
| BS-RoFormer Resurrection | 12.21 | 18.34 | 20.0× | 1.3 GB |
| Mel-RoFormer deux (becruily) | 12.17 | 18.30 | 16.7× | 1.8 GB |
| Mel-RoFormer Kim (`vocals_mel_band_roformer`) | 12.16 | 18.29 | 26.6× | 1.5 GB |
| BS-RoFormer ViperX 1297 (`ep_317_sdr_12.9755`) | 12.15 | 18.28 | 12.9× | 1.3 GB |
| Mel-RoFormer Vocals FV4 (Gabox) | 11.90 | 18.03 | 26.5× | 1.5 GB |
| *Hankify's Songs separator: MDX23C InstVoc HQ, overlap 16 (audio-separator 0.49.1, as `uvr_stage.py` runs it)* | *10.88* | *15.51* | *4.1×* | |

Against what Hankify's Songs tab uses today, the studio's default (Leap Xe, overlap 4) is +2.0 dB on vocals and +3.5 dB on the instrumental, and faster; the instrumental gain is the one that matters for replacing a voice, since it is how much of the original singer is left under yours.

Ensembles (vocals SDR): averaging in the waveform and in the spectrum give the same result (the STFT is linear), and the
confidence-weighted spectrum is within 0.01 dB of a plain average. Min-spectrum is the cleanest (least excess energy,
−23.5 dB vs −22.0) but loses the most voice, max-spectrum the opposite; both score lower overall. Adding deux or a
third model to Leap Xe did not help (12.79 / 12.78 vs 12.78 alone). audio-separator's presets, as published:
`vocal_balanced` (Resurrection + Beta 6X, avg spectrum) 12.56, `vocal_clean` (Revive 2 + FT2 bleedless, min spectrum)
12.23 with the least bleed of all (−23.8 dB excess), `vocal_rvc` (Beta 6X + FV4, avg wave) 12.21: all below Leap Xe alone.

Multi-stem (BS-RoFormer SW, 4-stem fold): drums 12.92 / bass 8.01 / other 8.21 dB when run on the instrumental that
the vocal model left (the studio's way) vs 12.67 / 7.76 / 7.89 run on the full mix, so splitting after the vocals are
out is better on every stem. Bass is pulled down by two tracks whose synth bass MUSDB labels differently from the model
(AM Contra −1.4, Mu 0.9 dB; median bass 10.7 dB). The stems' own reconstruction error is −34 dB before the residual is
assigned to "other" and exact after.

Timing: every model output is sample-aligned (the lag metric is 0 for every track and model). RVC adds 1–4 ms, which
the convert step measures and removes (−3.78 ms at 0.93 confidence on the full test song).

Two GPUs: two different models on 5 tracks took 293 s one after the other on GPU 1 and 247 s side by side on GPUs 0
and 1 (1.19×). The gain is small because GPU 0 of the test machine was already 38 % busy with other work before
any studio work: the same model ran at 6.5× realtime there vs 10.2× on GPU 1. On the full
5:14 song with the Maximum preset both members of each ensemble ran concurrently on the two cards (61 s and 65 s
inside a 70 s step). The scheduler now prefers the less busy card for single steps.

Reproduce: `.venv-studio/bin/python studio/musdb_fetch.py --every 5 --tracks 10` (fetches the 10 test tracks by HTTP range from
Zenodo, ≈2 GB, CRC-checked), then `studio/bench.py separate|ensemble|multistem|throughput|compare|report` with the
studio venv (`studio/run_benchmark.sh` runs all of it, exactly as behind these numbers). Full tables: [studio-benchmarks.md](studio-benchmarks.md).

## Configuration (Hankify config.json)

| key | default | |
|---|---|---|
| `studio` | true | false turns the Studio off |
| `studio_python` | `.venv-studio/bin/python` | the studio venv |
| `studio_gpus` | the web UI's GPUs | e.g. `"0,1"`; GPU indices the studio may use |
| `studio_vram_reserve_mib` | 3072 display card / 1536 | VRAM never allocated by studio workers; number or `{"0": 4096}` |
| `studio_worker_idle_s` | 600 | stop idle workers after this many seconds |
| `studio_models_dir` | `models/studio` | where separation models live |

## Adding a model

No code change: put a JSON file in `models/studio/registry.d/` with the same fields as `studio/models.json`:

```json
{"models": [{
  "id": "my_bs_roformer", "name": "My BS-RoFormer (vocals)", "architecture": "bs_roformer", "task": "vocals",
  "target": "vocals", "checkpoint": "model.ckpt", "config": "config.yaml",
  "files": [{"name": "model.ckpt", "urls": ["https://…/model.ckpt"], "sha256": "…"},
            {"name": "config.yaml", "urls": ["https://…/config.yaml"]}],
  "source": "https://…", "license": "…", "benchmarks": [], "params": {"overlap": 2, "batch_size": 1}}]}
```

`architecture` is `bs_roformer` or `mel_band_roformer` (MSST-format checkpoint + YAML config); `task` is `vocals`,
`karaoke`, `multistem`, `dereverb`, `debleed` or `denoise`. A file without `sha256` is pinned to the hash seen on its
first download. `python3 studio/registry.py list|install|verify|remove` manages them from a shell.

## Limitations

- The final sound depends on the voice model: RVC keeps timing, melody, vibrato and dynamics, but breaths, growl and
  extreme notes outside what the voice was trained on come out softer or smeared.
- Separation is not perfect: residues of the original singer can remain in the instrumental (most audible where the
  vocal is loud and dry). The Maximum preset's ensemble and the bleed/reverb cleanup reduce it; listen in Mix with the
  new lead muted to hear what is left.
- Model licenses: several community checkpoints state no license, and becruily's deux is non-commercial (CC BY-NC 4.0).
  Fine for personal use; check before releasing anything made with them.
- MUSDB18 scores can be optimistic for models that saw MUSDB18 in training; compare models with each other, and use the
  MVSep numbers for absolute claims.
