#!/usr/bin/env bash
set -euo pipefail
folder=$1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
trial(){ "$py" -Bu -m s2r_foresight.run "$@"; }
mission(){
 local variant="$1" g="$2" n="$3"
 local root="$folder/$variant/$g"
 trial run "$root" "$n" > "$folder/$variant$g.log" 2>&1 || { tail -12 "$folder/$variant$g.log";return 1; }
 echo "simulated $variant $g";date
 trial check "$root" "$n" "$folder/$variant/核验" > "$folder/核验$variant$g.log" 2>&1 || { tail -14 "$folder/核验$variant$g.log";return 1; }
 tail -1 "$folder/核验$variant$g.log";date
}
full(){
 mkdir "$folder/原路" "$folder/预判"
 mission 原路 空场 12 & p1=$!
 mission 原路 单穿 10 & p2=$!
 (mission 预判 空场 4 && mission 预判 单穿 4) & p3=$!
 wait "$p1"
 trial schedule "$folder/原路/空场"
 wait "$p2"
 mission 原路 后向 18 & p4=$!
 mission 预判 后向 6 & p5=$!
 wait "$p3";wait "$p4";wait "$p5"
}
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then full;fi
