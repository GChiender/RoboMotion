from s2r_hipphase.frame_delay import ROOT,read,dump,sha,require
from s2r_wheelphase.vision_trigger import HOME as PREV
from .vision_camera import rays,depth
from .vision_gate import Guard,Image

HOME=ROOT/'unit_tests/task_p30w_s2r_contactbias/vision'
PIN='025668963a6d56b4c7a291bafdcbfdf8c6ff68b6da143311f3edc4d1e021ed46'
CASES=('second_close','frozen','pause','common_miss','late_close')
OFFSETS=dict(a=0,b=10)

def stations(ablation=False):
    from s2r_hipphase.patrol import panel
    f=PREV/'正式/场地.csv'
    seal=PREV/'SHA256SUMS'
    require(sha(seal)==PIN and sha(f)+'  '+str(f.relative_to(ROOT)) in seal.read_text().splitlines(),'pin')
    refs={x['site']:x for x in read(f)}
    for site,arm,mode,delay,(_,scene,cfg),idx in panel():
        if arm!='normal':continue
        a=refs.pop(site)
        leg=cfg['normal']['result']['legs'][1]
        rigs={k:rays(scene['size'],leg,k) for k in OFFSETS}
        clear={k:depth(r,scene['boxes']) for k,r in rigs.items()}
        block={k:depth(r,scene['boxes']+cfg['detour']['extra']) for k,r in rigs.items()}
        if ablation:
            for key in ('shift','tilt'):
                rig=rays(scene['size'],leg,key)
                require((depth(rig,scene['boxes'])==3600).all(),'reference corridor')
                rigs[key]=rig
        yield a,rigs,clear,block,cfg['detour']['extra'][0]
    require(not refs,'scope')

def emit(case,t,onset,offsets,clear,block,scope,origin):
    packets={}
    for k,d in offsets.items():
        cap=t-20-d
        active=cap>=onset
        if active and k=='a' and case=='pause':continue
        old=active and case=='frozen'
        hw=cap if not old else onset-20+d
        busy=active and k=='b' and case not in ('common_miss','frozen')
        data=block[k] if busy else clear[k]
        ready=cap+20+int(busy and case=='late_close')
        packets[k]=Image(scope,k,cap,hw,origin[k]+hw//20,ready,data)
    return packets

def markers(info,clear,block):
    onset=int(info['close_ms'])
    require(onset>0 and onset%20==0,'trigger')
    rows=[]
    for case in CASES:
        scope=info['scope']
        origin=dict(a=1597,b=2687)
        g=Guard(scope,onset-40,OFFSETS,{k:p.shape for k,p in clear.items()},origin=origin)
        for t in range(onset-20,onset+101,20):
            g.advance(t,emit(case,t,onset,OFFSETS,clear,block,scope,origin))
        rows.append(dict(site=info['site'],case=case,commit_ms=info['commit_ms'],move_ms=info['move_ms'],
             onset_ms=onset,solid_ms=onset,capture_ms=g.capture if g.stop>=0 else onset,
             stop_ms=g.stop,reason=g.reason or 'no_alarm',trace_sha=info['trace_sha'],close_gap_m=info['close_gap_m']))
    return rows

if __name__=='__main__':
    rows=[r for info,_,clear,block,_ in stations() for r in markers(info,clear,block)]
    dump(HOME/'触发时刻.csv',rows)
    print(len(rows),sha(HOME/'触发时刻.csv'))
