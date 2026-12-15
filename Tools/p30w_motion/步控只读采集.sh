#!/usr/bin/env bash
set -eu

usage() {
    cat <<'USAGE'
用法：步控只读采集.sh [--profile 冻结包/profiles.json]
      步控只读采集.sh --help

检查本机配置，核验 P30W 身份后只读订阅。每次在
~/Workspace/RoboDog/实验/P30W_运动采集/ 新建一个带 UTC 时间的场次。
等 READY 后先静止至少 1 秒。末次动作结束后再保持至少 1.5 秒，
按一次 Ctrl+C，等分析完成，再打开本场 calibration/现场报告.md。
默认从同目录的较早实机录制训练；--profile 指定已有的同机冻结参数。
已有独立核验的本机隧道可用原生入口 motion record 新场次 --endpoint 127.0.0.1:端口。
USAGE
}

if [[ $# == 1 && ($1 == --help || $1 == -h) ]]; then
    usage
    exit 0
fi
if [[ $# != 0 && ( $# != 2 || $1 != --profile || -z ${2:-} ) ]]; then
    usage >&2
    exit 2
fi

motion="$(dirname -- "$(realpath -- "$0")")/motion"
"$motion" doctor
session="$HOME/Workspace/RoboDog/实验/P30W_运动采集/步控_$(date -u +%Y%m%dT%H%M%S_%NZ)"
exec "$motion" record "$session" "$@"
