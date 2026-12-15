#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
u=unit_tests/task_p30w_s2r_prefix/edge
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
scope(){
 "$py" -B - "$1" <<'PY'
import numpy as np,sys
from pathlib import Path
from collections import Counter
from s2r_coasting.brake_sim import DEV,CHECK,read
from s2r_clock.edge import eligible,transitions,quality,write,need
from s2r_prefix.edge_roll import MS
seen=set()
stats=[]
small=[]
for keys in DEV,CHECK:
    for key,raw,args,_ in read(keys):
        t=raw['raw_target_send_ns']
        u=raw['raw_target']
        first,last=map(int,args['t'][[0,-1]])
        need(t[0]<first-30*MS and t[-1]>last+20*MS,'neighboring support')
        take=(t>=first)&(t<=last)
        prior=seen.copy()
        ids={int(v) for v in t[take]}
        seen.update(ids)
        repeated=prior&ids
        c,x=transitions(u)
        quiet,alone=eligible(t,c)
        selected=take&~np.isin(t,list(repeated))
        only=selected&(c.sum(1)==1)
        n=sum(selected&np.any(alone,axis=1))
        for k in np.flatnonzero(only):
            j,=np.flatnonzero(c[k])
            v=np.flatnonzero(u[k,j,:6]!=u[k-1,j,:6])
            need(list(v)==[2],'unexpected single-axis command field')
            lo,hi=t.searchsorted([t[k]-30*MS,t[k]+20*MS])
            other=int(np.sum(c[lo:hi])-np.sum(c[lo:hi,j]))
            small.append(dict(series=key,stamp=t[k],joint=raw['joint_names'][j],quiet=bool(quiet[k,j]),
                              step_Nm=u[k,j,2]-u[k-1,j,2],other_updates=other))
        stats.append(dict(series=key,first=first,last=last,**quality(t[take],u[take,:,6]),
                        duplicates=len(repeated),unique=int(sum(selected)),physical=int(sum(c[selected].any(1))),
                        single=int(sum(only)),isolated=int(n)))
need(len(seen)==sum(x['unique'] for x in stats),'clock')
write(Path(sys.argv[1])/'独立.json',dict(windows=stats,single=small,
    largest_Nm=max(abs(x['step_Nm']) for x in small),
    total={k:sum(x[k] for x in stats) for k in ['duplicates','unique','physical','single','isolated']}))
PY
}
case "${1:-verify}" in
   verify)
      sha256sum --quiet -c "$u/SHA256SUMS"
      "$py" -B -m unittest discover -v -s "$u"
      tmp=$(mktemp -d "$u/verify-XXXXXXXX")
      trap 'rm -r -- "$tmp"' EXIT
      "$py" -B -m s2r_prefix.edge_score "$u/正式"
      scope "$tmp"
      cmp "$u/正式/独立.json" "$tmp/独立.json"
      echo "edge checks passed" ;;
   run)
      out=${2:?new output path}
      "$py" -Bu -m s2r_prefix.edge_roll "$out"
      "$py" -Bu -m s2r_prefix.edge_horizon "$out"
      "$py" -Bu -m s2r_prefix.edge_score "$out" emit
      "$py" -Bu -m s2r_prefix.edge_report "$out"
      scope "$out"
      diff -qr -x '报告.md' "$u/正式" "$out"
      echo "edge rollouts match" ;;
   scope) scope "${2:?directory}" ;;
   *) exit 2 ;;
esac
