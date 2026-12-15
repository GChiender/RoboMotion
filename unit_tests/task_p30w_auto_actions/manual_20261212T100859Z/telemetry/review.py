"""Offline streaming readback. No robot connections or controller imports."""
from pathlib import Path
from collections import Counter
from array import array
from bisect import bisect_left
import json, sys, argparse, struct, math

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'preflight_095912'))
import preflight as pf
p=pf.base.p
MS=10**6
NS=10**9
ROOT=(Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集/手动双向三圈_20261212T100859Z')
IDS=['53db074df5474674804aa45eaf3fbfb1','d11fb4be1c674e929c15a1540788a210']
LABELS=['parent','direct']
def faults(k,b,h):
    result=[]
    if not 0<b<=p.DEVICE_LIMIT_MS[k]*MS: result.append('board')
    if not 0<=h<=p.HOST_LIMIT_MS[k]*MS: result.append('host')
    return result

def spans(rows):
    def test(x,y,z):
        return 'CW' if z<0 else 'CCW' if z>0 else 'XY' if x or y else None
    result=[]
    last=None
    for j,row in enumerate(rows):
        d=test(*row[2:])
        if d==last: continue
        if last: result[-1].update(after=j,return_zero=d is None)
        if d: result.append(dict(first=j,direction=d,after=len(rows),return_zero=False))
        last=d
    return result

def overlap(a,b,c,d):
    return min(b,d)>max(a,c)

class Stream:
    def __init__(self,k):
        self.k=k
        self.b=array('q')
        self.h=array('q')
        self.count=Counter()
        self.maxdb=self.maxdh=self.same_max=0
        self.sig=self.heart=None
        self.status=set()
        self.errors=set()
        self.events=[]
        self.peak=[0.0]*4

    def add(self,b,h,x,loc,seq):
        k=self.k
        j=len(self.b)
        db,dh=(b-self.b[-1],h-self.h[-1]) if j else (0,0)
        reasons=faults(k,db,dh) if j else []
        if seq: reasons.append('sequence')
        self.maxdb=max(self.maxdb,db)
        self.maxdh=max(self.maxdh,dh)
        good=True
        details={}
        if k=='imu':
            good=all(map(math.isfinite,x))
            if x[:6]!=self.sig: self.sig,self.since=x[:6],b
            self.same_max=max(self.same_max,b-self.since)
            if b-self.since>=100*MS:
                good=False
                reasons.append('frozen')
        elif k=='cmd':
            good=all(map(math.isfinite,x))
        else:
            good=all(all(map(math.isfinite,row)) for row in x)
            for i,axis in enumerate((3,7,11,15)):
                self.peak[i]=max(self.peak[i],abs(x[axis][1]))
            if k=='state':
                self.status.update(a[5] for a in x)
                self.errors.update(a[6] for a in x)
                bad={p.NAMES[m]:v[5:7] for m,v in enumerate(x) if v[5]!=4096 or v[6]!=0}
                if bad:
                    good=False
                    details['axis_status_error']=bad
            else:
                beat=x[0][6]
                if any(v[6]!=beat for v in x): reasons.append('heart_mismatch')
                if self.heart is not None and (beat-self.heart)%200!=1:
                    reasons.append('heart_step')
                    details.update(previous_heart=self.heart,heart=beat)
                self.heart=beat
        if not good:reasons.append('invalid')
        self.count.update(reasons)
        if reasons:
            self.events.append(dict(key=k,shard=loc[0],line=loc[1],frame=j+1,cause=reasons,
                board_ns=b,host_ns=h,prev_board_ns=b-db,prev_host_ns=h-dh,
                board_ms=db/MS,host_ms=dh/MS,**details))
        self.b.append(b)
        self.h.append(h)
        return bool(reasons),good

    def summary(self):
        assert len(self.b)>1
        d=dict(frames=len(self.b),hz=(len(self.b)-1)*NS/(self.b[-1]-self.b[0]),
            board_limits_ms=p.DEVICE_LIMIT_MS[self.k],host_limits_ms=p.HOST_LIMIT_MS[self.k],
            max_board_ms=self.maxdb/MS,max_host_ms=self.maxdh/MS,issues=dict(self.count),
            board_host_first_ns=[self.b[0],self.h[0]],board_host_last_ns=[self.b[-1],self.h[-1]])
        if self.k=='imu': d['max_repeat_ms']=self.same_max/MS
        if self.k=='state': d.update(status=sorted(self.status),errors=sorted(self.errors))
        if self.k in ('state','target'):d['wheel_dq_abs_peak']=self.peak
        return d

    def section(self,lo,hi,hlo,hhi):
        i,j=bisect_left(self.b,lo),bisect_left(self.b,hi)
        relevant=[n for n,e in enumerate(self.events)
                  if overlap(e['prev_board_ns'],e['board_ns'],lo,hi) or lo<=e['board_ns']<hi]
        host_only=[n for n,e in enumerate(self.events)
                   if overlap(e['prev_host_ns'],e['host_ns'],hlo,hhi) and n not in relevant]
        counts=Counter(cause for n in relevant for cause in self.events[n]['cause'])
        return dict(board_frames=j-i,covered=self.b[0]<=lo and self.b[-1]>=hi,
                    issues=dict(counts),event_indices=relevant,additional_host_overlap=host_only)

def sealed(root,direct):
    cap=json.loads((root/'capture.json').read_text())
    ss=json.loads((root/'session.json').read_text())
    pf.require(ss['capture_id']==IDS[direct] and ss['capture_only'] and ss['source_kind']=='real' and
               ss['device']=='P30W-C0-HW0D3','identity')
    if direct: pf.require(ss['parent_capture_id']==IDS[0] and Path(ss['parent_session'])==ROOT,'parent')
    paths=sorted((root/'raw').glob('*.jsonl.gz'))
    stopped=cap['state']=='completed'
    if direct and cap['state']=='incomplete' and cap['reason']=='owner_or_operator_stop':
        stop=p.session_events(root,False)[-1]
        parent=json.loads((ROOT/'capture.json').read_text())
        stopped=(stop['event']=='capture_stop' and stop['state']=='incomplete'
                 and stop['host_mono_ns']==cap['stop_mono_ns'] and not cap['queue_loss_by_topic']
                 and min(cap['last_seen_mono_ns'][k] for k in ss['topic_order'])>=parent['stop_mono_ns'])
    pf.require(stopped and cap['closed_segments']==len(paths) and
               len(paths)==len(list((root/'raw').iterdir())) and
               all(f.name==f'{i:06d}.jsonl.gz' for i,f in enumerate(paths,1)),'not fully closed')
    return cap,ss,paths

def scan(root,direct,cap,ss,paths):
    raw=Counter()
    streams={k:Stream(k) for k in ('imu','state','target')}
    if not direct: streams['cmd']=Stream('cmd')
    windows={'three':pf.base.Window(['imu','state','target'])}
    if not direct: windows['four']=pf.base.Window(list(streams))
    cmds=[]
    proof=pf.CommandProof()
    stamp=None
    seqs={}
    if direct:
        edge=struct.Struct(ss['edge_struct'])
        fd=(root/'接收边沿.bin').open('rb')
    try:
        for path in paths:
            for n,(k,(b,wall,h,x)) in enumerate(p.packets([path],None,None,{},raw),1):
                pf.require(stamp is None or h>=stamp,'host order')
                stamp=h
                seq_bad=False
                if direct:
                    idx,q,db,_callback,_kernel,dw,dh=edge.unpack(fd.read(edge.size))
                    pf.require(p.TOPICS[ss['topic_order'][idx]]==k and (db,dw,dh)==(b,wall,h),'edge mismatch')
                    seq_bad=k in seqs and q!=seqs[k]+1
                    seqs[k]=q
                loc=(int(path.name[:6]),n)
                bad,good=streams[k].add(b,h,x,loc,seq_bad)
                for w in windows.values():w.add(k,b,h,bad,good)
                if k=='cmd':
                    proof.add(*loc,b,h,x)
                    cmds.append((b,h,*x))
        if direct:pf.require(not fd.read(1),'trailing edge')
    finally:
        if direct:fd.close()
    pf.require(raw==Counter(cap['frames']),'frame count')
    log=p.session_events(root,False)
    counts=dict(input=str(root),duration_s=(cap['stop_mono_ns']-cap['start_mono_ns'])/NS,
                capture_id=ss['capture_id'],state=cap.get("state"),reason=cap['reason'],shards=len(paths),queue_loss=cap['queue_loss_by_topic'],
                journal_gaps=p.intervals(log),stream={k:v.summary() for k,v in streams.items()},
                windows={k:pf.summarize_window(w.finish(),cap['start_mono_ns']) for k,w in windows.items()},
                issues={k:v.events for k,v in streams.items()})
    if not direct: counts['arbitration']=proof.finish()
    return streams,counts,cmds

def run():
    dirs=(ROOT,ROOT/'定向遥测实录')
    params=[sealed(root,i) for i,root in enumerate(dirs)]
    pf.require(params[0][1]['boot_id']==params[1][1]['boot_id'],'host boot differs')
    result={'sources':{},'windows':[]}
    sources={}
    for i,root in enumerate(dirs):
        streams,counts,cmds=scan(root,i,*params[i])
        if i==0:
            commands=cmds
            start=params[0][0]['start_mono_ns']
        sources[LABELS[i]]=streams
        result['sources'][LABELS[i]]=counts
        print(LABELS[i],{k:z['frames'] for k,z in counts['stream'].items()},flush=True)
    for seg in spans(commands):
        i,j=seg['first'],seg['after']
        b,h=commands[i][:2]
        hi,hhi=commands[j][:2] if j<len(commands) else (commands[-1][0]+1,commands[-1][1]+1)
        seg.update(board_ns=[b,hi],host_ns=[h,hhi],offset_s=[(h-start)/NS,(hhi-start)/NS],
                   n=j-i,xy_nonzero=sum(bool(x or y) for _,_,x,y,z in commands[i:j]),
                   sources={label:{k:v.section(b,hi,h,hhi) for k,v in streams.items()} for label,streams in sources.items()})
        result['windows'].append(seg)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    data=run()
    dest=HERE/'readback.json'
    if args.write:
        with dest.open('x') as out:
            json.dump(data,out,ensure_ascii=False,allow_nan=False,indent=2)
    else:
        pf.require(data==json.loads(dest.read_text()),'reread mismatch')
    print('SE2 windows',len(data['windows']))
