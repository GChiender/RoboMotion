#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export P30_SHADOW_SOURCE="$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉"
export P30_INITIAL="$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/初速置信01"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
u=unit_tests/task_p30w_s2r_legspeed
runner="${P30W_TEST_RUNNER:-unit_test_line.py}"
if [[ ${1:-} == previous ]];then filter="^task_";elif [[ $# -gt 0 ]];then filter="^task_p30w_s2r_legspeed/";else filter="^task_";fi
while read -r sub
do
    case "$sub" in
        task_p30w_s2r_contact/rgb|task_p30w_s2r_rate/gpu) [[ ${GPU_ONLY:-0} == 1 ]] || continue ;;
        *) [[ ${GPU_ONLY:-0} == 0 ]] || continue ;;
    esac
    env=p30-sim2sim
    case "$sub" in
        task_p30w_s2r_headstart/transport|task_p30w_s2r_headstart/stripe) env=isaaclab ;;
        task_p30w_s2r_isolation/tiles) env=isaaclab ;;
        task_p30w_s2r_rate/gpu) env=isaaclab ;;
        task_p30w_s2r_support/*|task_p30w_s2r_gapstudy/*) env=p30-sim2sim ;;
        task_p30w_s2r_unified/*|task_p30w_s2r_headstart/*|task_p30w_s2r_continuum/*|task_p30w_s2r_sameworld/*|task_p30w_s2r_hipphase/*|task_p30w_s2r_wheelphase/*|task_p30w_s2r_contactbias/*|task_p30w_s2r_rebound/*|task_p30w_s2r_floorframe/*|task_p30w_s2r_firstdiv/*|task_p30w_s2r_legspeed/*) env=p30-sim2sim ;;
        task_p30w_s2r_frameguard/real) env=isaaclab ;;
        task_p30w_s2r_unseen/optic|task_p30w_s2r_lighting/real|task_p30w_s2r_lighting/guard|task_p30w_s2r_scenecam/intrinsic|task_p30w_s2r_jointpatrol/optic|task_p30w_s2r_pivot/sight|task_p30w_s2r_prefix/vision|task_p30w_s2r_lookahead/optic|task_p30w_s2r_lookahead/window|task_p30w_s2r_coast/fresh|task_p30w_s2r_sweep/eyes|task_p30w_s2r_passage/ground|task_p30w_s2r_refuge/optic) env=isaaclab ;;
        task_p30w_s2r_frameguard/*|task_p30w_s2r_pairpath/*|task_p30w_s2r_camloop/*|task_p30w_s2r_crossdepth/*|task_p30w_s2r_newaisle/*|task_p30w_s2r_impulse/*|task_p30w_s2r_driveclock/*|task_p30w_s2r_waitstation/*|task_p30w_s2r_wheelhold/*|task_p30w_s2r_station/*|task_p30w_s2r_foresight/*|task_p30w_s2r_unseen/*|task_p30w_s2r_scenecam/*|task_p30w_s2r_jointpatrol/*|task_p30w_s2r_earlystop/*|task_p30w_s2r_reentry/*|task_p30w_s2r_clearview/*|task_p30w_s2r_crossing/*|task_p30w_s2r_stride/*|task_p30w_s2r_response/*|task_p30w_s2r_pivot/*|task_p30w_s2r_prefix/*|task_p30w_s2r_lookahead/*|task_p30w_s2r_coasting/*|task_p30w_s2r_sentinel/*|task_p30w_s2r_refuge/*|task_p30w_s2r_blind/*|task_p30w_s2r_watch/*|task_p30w_s2r_detour/*) env=p30-sim2sim ;;
        task_p30w_s2r_reserve/cam|task_p30w_s2r_visibility/stamp|*/bias|*/parallax|*/clock|*/image|*initial/optic|*/camera|*contact/rgb|*/verify_wheel|*/texture|*/still|*horizon/optic|*contactfit/vision|*margin/timing|*frontier/eye) env=isaaclab ;;
    esac
    if [[ "$sub" == "task_p30w_s2r_mapshift/sync" ]]; then env=isaaclab;fi
    interpreter="$HOME/miniconda3/envs/$env/bin/python"
    export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
    case "$sub" in
        */coverage/unit_tests/audit) export PYTHONPATH="$PWD/unit_tests/task_p30w_s2r_endtour/coverage:$PYTHONPATH";interpreter=/usr/bin/python3;;
        */media/unit_tests/media) export PYTHONPATH="$PWD/Tools/p30w_motion/s2r_endtour:$PYTHONPATH";interpreter=/usr/bin/python3;;
    esac
    d=$(/usr/bin/python3 "$runner" --root . --task task_p30w_s2r_legspeed --phase regression -- "$interpreter" -B -m unittest discover -v -s "$PWD/unit_tests/$sub")
    echo "$sub $d"
    tail -3 "$d/stderr.log"
done < <(grep "$filter" "$u/main/suites.txt" | awk -v k="${SHARD:-0}" -v n="${PARTS:-1}" '(NR-1)%n==k' | if [[ ${1:-} == previous ]]; then grep -v "^task_p30w_s2r_legspeed/"; else cat; fi)
