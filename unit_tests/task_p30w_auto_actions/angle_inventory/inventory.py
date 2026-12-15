"""Read sealed P30W captures only. Never start a transport or issue commands."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"Tools/p30w_motion"))
from auto_turn_report import _trial
from auto_turn_tail import (_shard_rows, _check_capture_events, _motion_codec,
                            SE2, _Unavailable, decode_imu_heading, load_vendor)
from auto_action_turn import settling_limits

ROOT=Path.home()/"Workspace/RoboDog/实验/P30W_运动采集"
C=ROOT/"步控_20261212T022002_376950376Z"
D=C/"定向遥测实录"
IMU="latentos/imu"
MS=1_000_000
NS=1_000_000_000
HALF=500*MS
REQUESTED=[10,15,30,90,180,360]


def need(condition,msg):
    if not condition:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def unwrap(t,h,yaw):
    """Local consecutive samples only. Refuse gaps and heading resets."""
    dt=np.diff(t)
    dh=np.diff(h)
    need(len(dt)>0 and np.all((dt>0)&(dt<=10*MS)&(dh>=0)&(dh<=20*MS)),"imu_gap")
    d=np.diff(yaw)
    step=np.arctan2(np.sin(d),np.cos(d))
    need(np.all(np.abs(step)<=dt/NS+.02),"heading_jump")
    return np.degrees(np.r_[0.,np.cumsum(step)])


def collect(lo,hi,paths):
    _check_capture_events(D,{IMU},lo,hi-1)
    _check_capture_events(C,{SE2},lo,hi-1)
    packets=[(h,*decode_imu_heading(w)) for h,w in _shard_rows(D,IMU,lo,hi-1,paths)]
    arb=[]
    codec=_motion_codec()
    for host,wire in _shard_rows(C,SE2,lo,hi-1,paths):
        m=codec.decode(wire)
        need(len(wire)==49 and m.schema_version==codec.SCHEMA_VERSION and m.send_time_ns>0,"invalid_se2")
        arb.append((host,m.send_time_ns,m.x,m.y,m.yaw))
    need(len(packets)>2 and len(arb)>2,"no_data")
    h,t,yaw,g=map(np.array,zip(*packets))
    ah,a,x,y,z=map(np.array,zip(*arb))
    need(0<=h[0]-lo<=20*MS and 0<hi-h[-1]<=20*MS,"imu_boundary")
    need(0<=ah[0]-lo<=100*MS and 0<hi-ah[-1]<=100*MS,"arbiter_boundary")
    need(np.all(np.isfinite([x,y,z])) and np.all((np.diff(a)>0)&(np.diff(a)<=100*MS)
         &(np.diff(ah)>=0)&(np.diff(ah)<=100*MS)),"arbiter_gap")
    return h,t,yaw,g,ah,a,x,y,z


def observe(lo,hi,first=None,manual=False):
    paths=[]
    h,t,yaw,g,ah,a,x,y,z=collect(lo,hi,paths)
    ang=unwrap(t,h,yaw)
    hits=np.flatnonzero(z!=0)
    out=dict(host_bounds=[lo,hi],files=sorted({str(f.relative_to(C)) for f in paths}),
             imu=len(t),imu_max_board_ms=float(np.diff(t).max()/MS),imu_max_host_ms=float(np.diff(h).max()/MS),
             se2=len(a),yaw_nonzero=len(hits),xy_nonzero=int(((x!=0)|(y!=0)).sum()),
             wraps=int((np.abs(np.diff(yaw))>np.pi).sum()),max_abs_step_deg=float(np.max(abs(np.diff(ang)))))
    out["label_medians_deg"]=float(np.median(ang[t>=t[-1]-HALF])-np.median(ang[t<=t[0]+HALF]))
    out["label_span_deg"]=float(np.ptp(ang))
    if not len(hits):
        out["status"]="no_arbiter_turn"
        return out
    i,j=hits[0],hits[-1]
    if first is not None and ah[i]!=first:
        out["status"]="nearby_rotation"
        return out
    if (not i or j+1>=len(a) or np.any(np.diff(hits)!=1) or np.any(z[hits]*z[i]<=0)
            or out['xy_nonzero'] or a[i]-a[0]<HALF or a[-1]-a[j+1]<HALF):
        out["status"]="not_isolated"
        return out
    # Baseline must finish before the first nonzero board command, endpoint at final IMU.
    before=(t>=a[i]-HALF)&(t<a[i])
    after=t>=t[-1]-HALF
    need(before.sum()>=90 and after.sum()>=90 and t[-1]-HALF>=a[j+1],"no_still_window")
    span_limit,gyro_limit=settling_limits(1.)
    bias=float(np.median(g[before]))
    out["reference_bias_rad_s"]=bias
    still=abs(bias)<=.045
    for k,mask in [('pre',before),('post',after)]:
        span=float(np.ptp(ang[mask]))
        peak=float(np.abs(g[mask]-bias).max())
        out[k]=dict(n=int(mask.sum()),span_deg=span,peak_corrected_rad_s=peak,
                    board_ns=[int(t[mask][0]),int(t[mask][-1])])
        still=bool(still and span<=span_limit and peak<=gyro_limit)
    angle=float(np.median(ang[after])-np.median(ang[before]))
    left=np.flatnonzero(before)[len(t[before])//2]
    right=np.flatnonzero(after)[len(t[after])//2]
    ix=slice(left,right+1)
    gyro=float(np.degrees(np.trapz(g[ix]-bias,x=(t[ix]-t[left])/NS)))
    out.update(first_nonzero_offset_s=float((ah[i]-lo)/NS),zero_offset_s=float((ah[j+1]-lo)/NS),
               command_host_ns=[int(ah[i]),int(ah[j+1])],command_board_ns=[int(a[i]),int(a[j+1])],
               command_range=[float(z[hits].min()),float(z[hits].max())],
               status="stationary_endpoints" if still else "endpoint_not_still",
               local_degrees=angle if still else None,body_z_integral_deg=gyro,
               coverage_after_zero_ms=float((t[-1]-a[j+1])/MS))
    return out


def main():
    load_vendor()
    c,d=read(C/'session.json'),read(D/'session.json')
    need(c['capture_id']==d['parent_capture_id']=='2de55b108fce4a01a1c92836c11f00aa'
         and c['source_kind']==d['source_kind']=='real' and c['boot_id']==d['boot_id'],'identity')
    scans=read(HERE/'primary.json')
    signs={}
    for name,s in scans["sessions"].items():
        need(len(list((ROOT/name/"raw").glob("*.jsonl.gz")))==s["source"]["count"],"new shards")
        markers=ROOT/name/"markers.jsonl"
        if markers.exists():
            for row in lines(markers):
                if row["event"] in ("start","end") and any(x in row["name"] for x in ("旋","转")):
                    need(name==C.name,"other turn labels")
                    signs.setdefault(row["name"],[]).append((row["event"],row["host_mono_ns"]))
    labeled={}
    replay={}
    for path in sorted(ROOT.glob("步控_*/自动补录/*/trial.json")):
        meta=read(path)
        if 'relative_yaw_deg' not in meta['target']:
            continue
        need(path.parents[2]==C and meta["source"]==D.name,"automatic scope")
        name=meta["name"]
        row=_trial(path)
        replay[name]=row
        st=row["settled_tail"]
        data=path.parent/"data"
        m=read(data/"manifest.json")
        export=read(data/"export.json")
        labeled[name]=dict(start_ns=meta["start_ns"],end_ns=meta["end_ns"],target=row["target_yaw_deg"],
            verification=row["verified"],execution=meta["execution_status"],reason=meta.get("reason"),
            controller_deg=row["measured_yaw_deg"],tail_deg=st.get("measured_yaw_deg"),
            tail_unavailable=st.get("reason"),export_status=m["status"],issues=m["issues"],
            sent=export["sent"]["nonzero_sent"],arbitrated=export["arbitrated"]["nonzero"],
            gaps=lines(data/"缺口.jsonl"),path=str(path.relative_to(C)))
        if row['target_yaw_deg'] in REQUESTED:
            labeled[name]['clip']=observe(meta['start_ns'],meta['end_ns'])
    for path in sorted(ROOT.glob("步控_*/分动作数据/原地*旋*/manifest.json")):
        m=read(path)
        name=m['name']
        lo,hi=m['start_ns'],m['end_ns']
        need(m["session"]==str(C) and m["telemetry_source"]==str(D),"manual scope")
        result=observe(lo,hi,manual=True)
        need(result["imu"]==m["telemetry_counts"][IMU],"imu count")
        labeled[name]=dict(start_ns=lo,end_ns=hi,target=None,verification=False,execution="manual",
                           export_status=m["status"],issues=m['issues'],gaps=lines(path.parent/'缺口.jsonl'),
                           clip=result,path=str(path.relative_to(C)))
    need(set(labeled)==set(signs),"unmatched marker names")
    for n,r in labeled.items():
        need(signs[n]==[('start',r['start_ns']),('end',r['end_ns'])],"action boundary")
    others=[]
    for n,s in scans["sessions"].items():
        for ev in s["stops"]:
            need(n==C.name,"additional actions outside C")
            h=ev["drive"]["first_host_mono_ns"]
            if any(r["start_ns"]<=h<r["end_ns"] for r in labeled.values()):
                continue
            zero=ev["zero"]
            end=min(zero["first_host_mono_ns"]+2*NS,zero["last_host_mono_ns"]+1)
            try:
                info=observe(h-750*MS,end,first=h)
            except (_Unavailable,ValueError) as exc:
                info=dict(status="unavailable",reason=str(exc))
            others.append(dict(first_host_ns=h,stop=ev,clip=info))
    return dict(source=str(C),capture_id=c["capture_id"],requested=REQUESTED,primary=scans["total"],
                verified_requested=[n for n,r in labeled.items() if r["verification"]
                                    and abs(r['target']) in REQUESTED],
                labeled=labeled,unlabeled=others,automatic_replay=replay)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    result=main()
    dest=HERE/"result.json"
    if args.write:
        with dest.open("x") as f:
            json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    else:
        need(result==read(dest),"changed evidence")
    for n,r in result['labeled'].items():
        print(n,r.get('controller_deg'),r.get('tail_deg'),r.get('clip',{}).get('local_degrees'))
    for u in result['unlabeled']:
        print(u['first_host_ns'],u['clip']['status'],u['clip'].get('local_degrees'),u['clip'].get("reason"))
