"""Read native SE2 arbitration and wheel feedback on the same board interval. No robot I/O."""
import gzip,json,sys,hashlib,bisect
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Tools/p30w_motion'))
from prepare import NAMES,packets

S=Path(sys.argv[1]).resolve()
files=sorted((S/'raw').glob('*.jsonl.gz'))
def first(file):
    with gzip.open(file,'rb') as src:
        return json.loads(src.readline())[1]
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
starts=[first(p) for p in files]
feet=[i for i,n in enumerate(NAMES) if n.endswith('_foot_joint')]

def clip(path):
    m=json.loads((path/'manifest.json').read_bytes())
    if Path(m['session']) != S:
        raise ValueError(path)
    a,b=m['start_ns'],m['end_ns']
    if b-a<1000000000:
        return dict(seconds=(b-a)/1e9,reason='shorter_than_1s')
    r=path/'raw.jsonl.gz'
    def rows(paths):
        return packets(paths,a,b,{},Counter())
    values=[(t,np.asarray(v).reshape(16,8)[feet,:]) for k,(t,_,_,v) in rows([r]) if k=="state"]
    if len(values)<2:
        return dict(reason="missing_state")
    st,states=map(np.asarray,zip(*values))
    if np.any(np.diff(st)<=0):
        return dict(reason="invalid_joint_clock")
    ok=np.all((states[:,:,5]==4096)&(states[:,:,6]==0),axis=1)
    result=dict(seconds=(b-a)/1e9,source=m["name"],manifest_status=m["status"],issues=m["issues"],
                state_count=len(st),invalid=int((~ok).sum()),board_t0_ns=int(st[0]),board_t1_ns=int(st[-1]),
                joint_max_gap_ms=float(np.diff(st).max()/1e6),raw_sha256=digest(r))
    if np.any(ok):
        w=np.abs(states[ok,:,1])
        result.update(wheel_abs_p95_rad_s=np.percentile(w,95,axis=0).tolist(),wheel_abs_peak_rad_s=w.max(axis=0).tolist())
    ids=files[max(0,bisect.bisect_right(starts,a)-1):bisect.bisect_right(starts,b)]
    com=[(t,v) for k,(t,_,_,v) in rows(ids) if k=="cmd" and st[0]<=t<=st[-1]]
    result.update(se2_shards={p.name:digest(p) for p in ids},se2_frames=len(com))
    if len(com)>1:
        t,v=map(np.asarray,zip(*com))
        result.update(se2_max_gap_ms=float(np.diff(t).max()/1e6),se2_min=v.min(axis=0).tolist(),
                    se2_max=v.max(axis=0).tolist(),se2_abs_p95=np.percentile(abs(v),95,axis=0).tolist())
    return result

selected=[S/"分动作数据"/s for s in ('前进_001','后退_001','原地左旋_001','原地右旋_001','左横移_002','右横移_001')]
selected.extend(S/"自动补录"/s/"data" for s in ("原地右转60度_002","后退_002"))
report=dict(order=[NAMES[i] for i in feet],se2="x m/s, y m/s, yaw rad/s; not measured chassis speed",clips={})
for p in selected:
    if (p/'manifest.json').exists():
        key=str(p.relative_to(S))
        x=report['clips'][key]=clip(p)
        print(key,round(x.get('seconds',0),3),x.get('manifest_status'),x.get("issues"),x.get("se2_frames"),
              np.round(x.get("se2_min",[]),3),np.round(x.get("se2_max",[]),3),
              np.round(x.get("wheel_abs_peak_rad_s",[]),3),flush=True)
Path(sys.argv[2]).write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
