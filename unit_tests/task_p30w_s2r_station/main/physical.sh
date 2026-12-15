#!/usr/bin/env bash
set -euo pipefail
folder=$1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
pair(){
 local label="$1" n="$2"
 mkdir "$folder/$label"
 local root="$folder/$label/单穿"
 "$py" -Bu -m s2r_station.run run "$root" "$n" > "$folder/$label.log" 2>&1 || { tail -9 "$folder/$label.log";return 1; }
 date
 "$py" -Bu -m s2r_station.run check "$root" "$n" "$folder/$label/核验" > "$folder/核验$label.log" 2>&1 || { tail -9 "$folder/核验$label.log";return 1; }
 tail -1 "$folder/核验$label.log";date
}
pair 原路 16 & one=$!
pair 延长 16 & two=$!
wait "$one";wait "$two"
