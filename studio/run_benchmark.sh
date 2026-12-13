#!/usr/bin/env bash
# The benchmark behind docs/studio-benchmarks.md, end to end:  ./studio/run_benchmark.sh [GPU index, default 0]
# Fetches the 10-track MUSDB18-HQ test subset (if missing), scores every model, precision and overlap variant,
# the ensembles and audio-separator's presets, the 6-stem model, then single- vs dual-GPU throughput, and writes
# the report. Needs the studio venv (./studio/install.sh); models download on first use.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${1:-0}" PYTHONWARNINGS=ignore
[ -z "${HANKIFIER_CONFIG:-}" ] && [ -f config.json ] && export HANKIFIER_CONFIG="$PWD/config.json"
PY=.venv-studio/bin/python
B=studio/bench.py
$PY studio/musdb_fetch.py --every 5 --tracks 10
$PY studio/registry.py install bs_leap_xe_vocals mbr_deux_becruily bs_leap_vocals bs_resurrection_vocals mbr_big_beta6x \
    mbr_vocals_kim bs_viperx_1297 mbr_vocals_fv4_gabox bs_revive_v2_vocals mbr_kim_ft2_bleedless bs_roformer_sw
$PY $B separate --record --models bs_leap_xe_vocals,mbr_deux_becruily,bs_leap_vocals,bs_resurrection_vocals,mbr_big_beta6x,mbr_vocals_kim,bs_viperx_1297,mbr_vocals_fv4_gabox,bs_revive_v2_vocals,mbr_kim_ft2_bleedless
$PY $B separate --models bs_leap_xe_vocals --precision fp32
$PY $B separate --models bs_leap_xe_vocals,bs_leap_vocals --overlap 4
$PY $B ensemble --sets "bs_leap_xe_vocals+mbr_deux_becruily;bs_leap_xe_vocals+bs_leap_vocals" --algorithms avg_wave,avg_fft,min_fft,max_fft,confidence_fft
$PY $B ensemble --sets "bs_leap_xe_vocals+mbr_deux_becruily+bs_resurrection_vocals" --algorithms avg_wave,median_wave,avg_fft,min_fft,max_fft,median_fft,confidence_fft
$PY $B ensemble --sets "bs_leap_xe_vocals+bs_leap_vocals" --overlap 4 --algorithms avg_wave
$PY $B ensemble --sets "bs_resurrection_vocals+mbr_big_beta6x" --algorithms avg_fft            # audio-separator vocal_balanced
$PY $B ensemble --sets "bs_revive_v2_vocals+mbr_kim_ft2_bleedless" --algorithms min_fft        # audio-separator vocal_clean
$PY $B ensemble --sets "mbr_big_beta6x+mbr_vocals_fv4_gabox" --algorithms avg_wave             # audio-separator vocal_rvc
$PY $B multistem --model bs_roformer_sw
$PY $B multistem --model bs_roformer_sw --vocals bs_leap_xe_vocals
if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES= $PY $B throughput --models bs_leap_xe_vocals,mbr_deux_becruily --gpus 0,1 --tracks 5
fi
$PY $B report
