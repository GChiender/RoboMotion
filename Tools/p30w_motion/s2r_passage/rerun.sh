#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_passage"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_passage.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    list|atlas|fleet) exec bash "$PWD/Tools/p30w_motion/s2r_refuge/rerun.sh" "$@";;
    routes) cat "$q/汇总/路线.csv";;
    dispatch) shift; job decision "$@";;
    aim|ground|optics) shift; exec bash "$u/$mode/replay.sh" "$@";;
    view) exec bash "$u/view/replay.sh" "$q/全长通道复盘.html";;
    restore) job recover "$o";;
    dock)
        tmp=$(mktemp -d)
        echo "$tmp"
        p="$u/dock"
        root=$p
        if [[ ${2:-check} == simulate ]];then
            root=$tmp
            job dock run "$root/相位"
            cmp "$root/相位/回执.json" "$p/相位/回执.json"
        fi
        job dock_check "$root/相位" "$tmp/复核"
        diff -qr "$tmp/复核" "$p/复核"
        echo 'MATCH dock';;
    phase)
        tmp=$(mktemp -d)
        echo "$tmp"
        p="$u/phase"
        if [[ ${2:-restore} == restore ]];then
            job phase_archive restore "$p" "$tmp/回读"
            root="$tmp/回读"
        elif [[ $2 == simulate ]];then
            root=$tmp
            job phase run "$root/相位"
            cmp "$root/相位/回执.json" "$p/相位/回执.json"
        else exit 2;fi
        job phase check "$root/相位" "$tmp/核验"
        job phase_score "$root" "$tmp/时差"
        for d in 核验 时差;do diff -qr "$tmp/$d" "$p/$d";done
        echo 'MATCH phase';;
    check|simulate|repeat)
        tmp=$(mktemp -d)
        echo "$tmp"
        root=$q
        case "$mode" in
            simulate)
                root=$tmp
                job study "$root/实验" 20
                job crawl "$root/慢行" 16
                for d in 实验 慢行;do for f in 设计 回执;do cmp "$root/$d/$f.json" "$q/$d/$f.json";done;done;;
            repeat)
                job resistance "$tmp/整段"
                job rescore "$tmp/整段" "$tmp/停转核验"
                for d in 整段 停转核验;do diff -qr "$tmp/$d" "$q/$d";done
                echo "MATCH $mode";exit 0;;
        esac
        job audit "$root/实验" "$tmp/核验" 20
        job crawl_check "$root/慢行" "$tmp/降速核验" 12
        job verdict "$tmp" "$tmp/汇总" "$root"
        for d in 核验 降速核验 汇总;do diff -qr "$tmp/$d" "$q/$d";done
        echo "MATCH $mode";;
    *) echo 'rerun.sh list | routes | dispatch R501 [deg] | check | simulate | repeat | dock [simulate] | phase [simulate] | restore | fleet [simulate] | atlas | aim [simulate] | ground | optics | view' >&2;exit 2;;
esac
