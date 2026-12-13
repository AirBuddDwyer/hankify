# Hankifier

RVC voice conversion suite: drop in a song, pick a character voice, get the song sung by that character.

- `hankify/app.py`: Tkinter drag-and-drop GUI (needs `tkinterdnd2`, `Pillow`).
- `song-pipeline/`: the CLI pipeline the GUI drives. UVR5 stem separation (`uvr_stage.py`) -> RVC conversion
  (`rvc_stage.py`) -> vocal FX + ffmpeg mix (`combine_stage.py`, presets in `vocal_presets.json`).
  Run directly with `python3 pipeline.py <song> --voice <model.pth>`.

- `hankiplier/`: **Hankiplier**, the multi-voice version (see below).

Mastering chapter (the default "new way" mixer, combine_new.py, and the old preset chain): [docs/Mastering.md](docs/Mastering.md).

## Hankiplier (several voices in one song)
One song, up to 10 singers, each part in its own voice:
1. drag a song in and paste its Genius URL (or the lyrics with `[Verse 1: Artist]` headers);
2. it reads the parts (who sings which section and ad-lib) from the lyrics;
3. cast each performer to an RVC voice (pitch and "keep backing" per singer);
4. it renders each voice, finds the cut points (Whisper word timings + a per-singer voice match) and builds the song.
Every cut can be reviewed and moved before rebuilding. A song's setup (lyrics, parts, casting, cuts; never audio) can be
shared as a zip with **File > Export setup** or `python3 hankiplier/share.py export`, and imported by anyone with the same song.

Run: `./run_hankiplier.sh` on Linux (installed by `install_linux.sh` too), or double-click `Hankiplier.bat` in the Windows package.

## Web UI (use it from any machine on your network)
`./run_webui.sh` serves a drag-and-drop page on port 7860 (`--port`, `--host` to change): drop songs, pick a voice,
play or download the result. Voices (`.zip`, or `.pth` + `.index`) are dropped on the same page. Each NVIDIA GPU runs
one song at a time, so two cards work through the queue two at a time. There is no login, so keep it on a trusted
network. To run it as a service: [linux/hankify-web.service](linux/hankify-web.service).

**Microphone** (the switch at the top, or `/#mic`): record yourself in the browser and it plays back in the chosen
voice a few seconds after you stop. Voice memos dropped in that mode are converted the same way. Only the voice is
converted (no stem split, no music mix), levelled to -16 LUFS, and saved under `<output_dir>/Recordings`; recordings
go ahead of waiting songs in the queue. Browsers only allow the microphone on `https://` (or on localhost), so the same
port also answers HTTPS, with a self-signed certificate made on first start in `work/web/tls/`: open
`https://<host>:7860/#mic` and accept the warning once. `"web_tls": false` in the config turns HTTPS off.

Each recording is kept as a clip with its original (`work/web/takes/`), and the voices made from it sit in the
same card: pick **+ Another voice** to add one. Clips can be renamed (click the name), tagged, and found with the
search box (names, `#tags` and voices; `/` jumps to it) or the tag filters. **Edit** opens a waveform editor:
drag the edges to trim, drag across a part to cut it out or keep only it, **Trim silence**, and cleanup
(background noise, rumble, long pauses, volume). Edits never touch the original: saving makes a new cut, and the
voices can be re-made from it in the same step; voices made from an older cut are marked and have **Update**.

**Studio** (the third tab, or `/#studio`): a song-by-song vocal replacement workspace. Drop a song (or paste a YouTube link: that works in
every tab) and it is decoded to 32-bit float, separated with current RoFormer models (BS-RoFormer Leap Xe by default; 2, 4 or 6 stems; lead vs backing
vocals; optional reverb, bleed and noise removal), the lead is converted with your RVC voice (the same RVC engine and
voices as the rest of Hankify), re-aligned to the sample, and the song is rebuilt around it with a vocal chain, a mixer
(mute/solo/faders, original vs new vocal, original vs new song, all in sync) and a loudness-matched, true-peak-limited
master. Every step can be run on its own and is cached by content, so changing the voice only redoes the conversion
and changing effects only redoes the mix. Export is lossless (WAV/FLAC, plus MP3 for sharing) with every stem for a
DAW. It runs persistent GPU workers on every configured GPU (one step per card at a time, shared fairly with Hankify's
own jobs) and needs its own venv:
`./studio/install.sh`. Details, the model research and the benchmark: [docs/studio.md](docs/studio.md).

Big cards: the defaults fit a 4 GB GPU. `config.json` can raise them (`python3 song-pipeline/hankify_config.py show`
lists the keys). On a 24 GB card: `"rvc_fp32": true, "rvc_lean_attention": true, "rvc_x_max": 380, "rvc_x_center": 360,
"rvc_x_query": 20, "rvc_x_pad": 3, "rvc_max_chunk_sec": 640, "separator_overlap": 16, "separator_batch_size": 4`
converts songs up to about 6 minutes in one pass, in full precision.

## Linux (quick install)
```bash
git clone https://github.com/AirBuddDwyer/hankify.git && cd hankify
./install_linux.sh            # add --desktop for app-launcher entries; --cpu / --cuda 118|128 to force a PyTorch build
./run_hankify.sh              # or ./run_hankiplier.sh for the multi-voice version
```
Everything (uv, Python 3.12, PyTorch, RVC, models) goes inside the folder, like the Windows install; the only system
packages it needs are ffmpeg (with MP3 support), curl and tar, and it prints the install command for your distro if one
is missing. It never runs sudo. Rerun it any time to repair or update. Voices: **Import Voice...** in the app, or drop the
downloaded `.zip` files in `voices/` and run the installer again. The manual setup in [SETUP.md](SETUP.md) still works.

## Windows
Download the repo (Code > Download ZIP), unzip it to `C:\Hankify`, and follow **[README - START HERE.txt](README%20-%20START%20HERE.txt)**: double-click `Install Hankify.bat`, then `Hankify.bat`. No voice models are included: find them on [voice-models.com](https://voice-models.com) (or google "<character> RVC model") and add the downloaded `.zip` with **Import Voice...** in the app. Full steps: GETTING VOICES in the START HERE file.

## Setup (manual, advanced)
The quick install above is the easy way. **[SETUP.md](SETUP.md)** is the full manual walkthrough: installing RVC-WebUI and UVR5 at pinned commits (with the small
patches in `patches/`), picking the UVR models, and writing `~/.config/hankifier/config.json`.
Paths are configuration, not code: `python3 song-pipeline/hankify_config.py show` prints what is in effect.

Run: `./run_hankify.sh` (GUI), `./run_hankiplier.sh` (multi-voice GUI) or `python3 song-pipeline/pipeline.py song.mp3 --voice "Model.pth"` (CLI).

## Open problems
- **Pitch shifting (transpose) and index rate.** Shifting pitch for parts outside a character's range (e.g. a female vocal
  through a male model) has not been solved. Nothing here is a validated rule: the PDF guide says to drop the index rate to
  0.2 whenever pitch is not 0, but that has not been confirmed to help; the GUI defaults to 0.95 and the CLI to 0.75.
  Treat pitch + index rate as something to experiment with per song (render a couple of variants and listen).
  Experiments and results are welcome.

## Built on
Hankifier is glue code around these open-source projects, which are installed separately and keep their own licenses:
- [Ultimate Vocal Remover (UVR5)](https://github.com/Anjok07/ultimatevocalremovergui): stem separation (MDX23C, MDX-Net Karaoke).
- [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI): voice conversion, with RMVPE pitch tracking.
- [FFmpeg](https://ffmpeg.org/): mixing, loudness and MP3/MP4 export.
- [tkinterdnd2](https://github.com/Eliav2/tkinterdnd2) and [Pillow](https://python-pillow.org/): GUI.
- [Whisper](https://github.com/openai/whisper) and [scikit-learn](https://scikit-learn.org/): Hankiplier's word timings and singer matching.

The modified RVC files in `windows/rvc-overlay/` and the patches keep their upstream notices: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Voice models, songs and character art are not included and belong to their respective owners.
