#!/bin/bash
set -eu
cd "$(dirname "$0")"
for name in 复采 既有150秒; do
  if test ! -e "$name.npz"; then
    cat ../"$name"/telemetry/0*/decoded.jsonl.gz > "$name.jsonl.gz"
    /usr/bin/python3 -B export.py "$name.jsonl.gz" "$name.npz"
  fi
done
