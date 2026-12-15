#!/usr/bin/env bash
set -euo pipefail
q=$1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
children=()
verify(){
 local event=$1 mode=$2
 local f="$q/check-$event-$mode.log"
 "$py" -Bu -m s2r_station.contact check "$q/接点" "$mode" "$event" > "$f" 2>&1 || { echo FAIL "$f";tail -9 "$f"; return 1; }
 echo "$event $mode $(tail -1 "$f")"
}
for event in absent red trip stale copy ok late common;do
 for mode in hybrid gpt;do
  for i in {1..300};do
   if [[ -s "$q/接点/$event/$mode/单穿/回执.json" ]];then break;fi
   sleep 2
  done
  while (( $(jobs -pr|wc -l)>=6 ));do sleep 2;done
  verify "$event" "$mode" & children+=($!)
 done
done
rc=0
for job in "${children[@]}";do wait "$job" || rc=1;done
exit "$rc"
