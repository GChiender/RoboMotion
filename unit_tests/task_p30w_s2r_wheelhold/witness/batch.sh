#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
base=$1
mkdir -p "$base"
for case in power normal;do
 pids=()
 for mode in hybrid gpt;do
   "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bu -m s2r_wheelhold.witness_scene run "$base" "$mode" "$case" > "$base/$case-$mode.log" 2>&1 & pids+=($!)
 done
 rc=0
 for pid in "${pids[@]}";do wait "$pid" || rc=1;done
 tail -q -n1 "$base/$case-"*.log
 if [[ $rc == 1 ]];then exit 1;fi
done
