#!/usr/bin/env bash
# Offline only. Expensive replay, rerun, and read-only verification are separate modes.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
root="$PWD/unit_tests/task_p30w_s2r_arrival/long"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
module(){ local entry=$1; shift; "$py" -B -m "s2r_arrival.long_$entry" "$@"; }
case "${1:-verify}" in
  rebuild)
    # Independent, expensive V10 measurement. Timings may vary with system load.
    dest=$(mktemp -d "$root/rebuild.XXXXXXXX")
    echo "$dest"
    cp -n "$root/plan.md" "$dest/plan.md"
    "$gpu" -B -m s2r_arrival.long_source "$dest/replay"
    module times clocks "$dest/replay" "$dest/clock"
    module links "$dest" "$dest/links"
    module times release "$dest/replay" "$dest/clock" "$dest/delivery"
    module review native "$dest" "$dest/native"
    for v in D C_short C;do module route run "$dest" "$v";done
    module review compare "$dest" "$dest/summary"
    ;;
  simulate)
    dest=$(mktemp -d "$root/repeat.XXXXXXXX")
    echo "$dest"
    for s in clock replay delivery; do cp -r --no-clobber "$root/$s" "$dest/";done
    for v in D C_short C;do module route run "$dest" "$v";done
    module review compare "$dest" "$dest/summary"
    diff -qr "$dest/runs" "$root/runs"
    diff -qr "$dest/summary" "$root/summary"
    ;;
  verify)
    sha256sum --quiet -c "$root/SHA256SUMS"
    dest=$(mktemp -d "$root/audit.XXXXXXXX")
    echo "$dest"
    module review native "$root" "$dest/native"
    diff -qr "$dest/native" "$root/native"
    for v in D C_short C;do module route verify "$root" "$v";done
    module review compare "$root" "$dest/summary"
    diff -qr "$dest/summary" "$root/summary"
    echo MATCH
    ;;
  raw)
    dest=$(mktemp -d "$root/recheck.XXXXXXXX")
    echo "$dest"
    module times clocks "$root/replay" "$dest/clock"
    module links "$root" "$dest/links"
    module times release "$root/replay" "$dest/clock" "$dest/delivery"
    for x in clock links delivery; do diff -qr "$dest/$x" "$root/$x";done
    echo MATCH
    ;;
  *) echo 'workflow.sh [verify|raw|simulate|rebuild]' >&2;exit 2;;
esac
