#!/usr/bin/env bash
set -euo pipefail
q=$1
out=$2
action=$3
limit=$4
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
control(){
 local event=$1 mode=$2
 local f="$q/$action-$event-$mode.log"
 "$py" -Bu -m s2r_station.contact "$action" "$out" "$mode" "$event" > "$f" 2>&1 || { echo FAIL "$f";tail -9 "$f"; return 1; }
 tail -1 "$f"|cut -c1-135
}
children=()
for event in absent trip red ok stale copy late common;do
 for mode in hybrid gpt;do
  while (( $(jobs -pr|wc -l) >= limit ));do sleep 2;done
  control "$event" "$mode" & children+=($!)
 done
done
rc=0
for job in "${children[@]}"; do wait "$job" || rc=1;done
exit "$rc"
