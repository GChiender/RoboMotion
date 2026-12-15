#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"
old=${old:-../../P30W_can3_相机_20261210T055907Z/历史记录}
export old
mkdir -p partial
g++ -O3 -std=c++17 -o scan scan.cpp
printf '%s\0' "$old"/j*.tar.zst "$old"/续传.tar.zst | xargs -0 -n1 -P 10 bash -c 'set -e -o pipefail; f="$1"; b=${f##*/}; zstd -qdc "$f" | tar -xOf - | ./scan > "partial/${b%%.*}.tsv"' _
/usr/bin/python3 -B summarize.py
/usr/bin/python3 -B extract.py
