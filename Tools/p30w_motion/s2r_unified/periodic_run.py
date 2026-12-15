"""Reproducible investigation of board-stamp gaps without ingesting a trigger log."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from s2r_newaisle.texture_run import write,digest,require
from s2r_transfer.sessions import LIMIT,BASE,SHA,DEVICE
from s2r_pairpath.link_source import camera
from .periodic import MS,PERIOD,epochs,scan,around,breaks
from .periodic_input import sources

PER={'imu':PERIOD,'target':120709*MS}
GROUP={'C':'expanded','D':'development'}


def measure(a,k,j):
    t,h,q,l,c=map(int,a[j])
    pt,ph,pq,pl,pc=map(int,a[j-1])
    return dict(before_shard=pq,before_line=pl,shard=q,line=l,previous_board=pt,previous_host=ph,board=t,host=h,
        board_gap=t-pt,host_gap=h-ph,next_board=int(a[j+1,0])-t if j+1<len(a) else None,
        counter_before=pc if k=='target' else None,counter=c if k=='target' else None)


def sample(name,origin,key,a,idx,allrows):
    event=[]
    pred=[]
    near=[]
    for n,j in enumerate(idx):
        d=measure(a,key,j)
        t,h=d['board'],d['host']
        common=dict(span=name,group=origin,channel=key,order=n+1,ordinal=j+1)
        event.append(dict(**common,**d))
        if key not in PER:continue
        if n:
            old=idx[n-1]
            p=PER[key]
            pred.append(dict(**common,packets=j-old,board_period=t-int(a[old,0]),
                host_period=h-int(a[old,1]),period_error=t-int(a[old,0])-p,
                cumulative_error=t-int(a[idx[0],0])-n*p,host_error=h-int(a[old,1])-p))
        for lane,b in allrows.items():
            q,r=around(b,h)
            require(q is not None,'missing local peer')
            left,right=b[:,1].searchsorted([h-1000*MS,h+1000*MS])
            require(q>0 and q+1<len(b),'boundary')
            lo=max(0,left)
            hi=min(len(b)-1,right-1)
            # Host minus board difference only compared across each local window.
            shift=int(b[hi,1]-b[hi,0])-int(b[lo,1]-b[lo,0])
            i=b[:,0].searchsorted(int(a[j-1,0]),'right')
            v=b[:,0].searchsorted(t,'left')
            near.append(dict(**common,lane=lane,ordinal_at_gap=q+1,**measure(b,lane,q),
                board_offset=int(b[q,0])-t,host_offset=int(b[q,1])-h,
                longest_rx_gap=int(b[r,1]-b[r-1,1]),host_at_rx_gap=int(b[r,1])-h,
                within_board_gap=int(v-i),window_start=int(b[lo,1])-h,window_end=int(b[hi,1])-h,
                delta_host_minus_board=shift))
    return event,pred,near


def collect(src):
    bundles={k:[] for k in ['来源','各段','事件','周期','邻域','跨钟','本机配置','收包间隔']}
    for s,spans,pin,raw in src:
        bundles['来源'].append(pin)
        parts={k:epochs(v,spans) for k,v in raw.items()}
        for n,(start,end) in enumerate(spans):
            tag=s+str(n+1)
            group=GROUP.get(s,'other')
            data={k:b[n] for k,b in parts.items()}
            for k,a in data.items():
                require(len(a)>1 and np.all(np.diff(a[:,0])>0),'board order')
                bad=scan(a[:,0],LIMIT[k])
                for number,i in enumerate(scan(a[:,1],20),1):
                    bundles["收包间隔"].append(dict(span=tag,group=group,channel=k,order=number,ordinal=i+1,**measure(a,k,i)))
                hb=breaks(a[:,4]) if k=='target' else []
                events,preds,neighbors=sample(tag,group,k,a,bad,data)
                bundles['事件'].extend(events)
                bundles['周期'].extend(preds)
                bundles['邻域'].extend(neighbors)
                bundles['各段'].append(dict(span=tag,group=group,lane=k,samples=len(a),
                   start=int(start),end=int(end),first_ns=int(a[0,0]),last_ns=int(a[-1,0]),
                   board_bad=len(bad),host_bad=len(scan(a[:,1],20)),heartbeat_bad=len(hb) if k=='target' else None,
                   state_nonzero=int((a[:,4]!=0).sum()) if k=='state' else None,
                   before_first_ns=int(a[bad[0],0]-a[0,0]) if bad else None,
                   after_last_ns=int(a[-1,0]-a[bad[-1],0]) if bad else None))
            if tag=='D1':
                (_,__),sides=next(iter(camera('D').items()))
                z=data['imu']
                for n,i in enumerate(scan(z[:,0],10),1):
                    for side,b in zip(('front','rear'),sides):
                        j=b[:,4].searchsorted(z[i,0])
                        bundles['跨钟'].append(dict(order=n,lens=side,seq=int(b[j,0]),
                            imu_board=int(z[i,0]),imu_host=int(z[i,1]),cam_board=int(b[j,4]),
                            cam_mono=int(b[j,1]),cam_rx=int(b[j,3]),cam_wall=int(b[j,6]),
                            board_offset=int(b[j,4]-b[j,1]),host_offset=int(b[j,6]-b[j,3]),
                            rx_minus_cam_mono=int(b[j,3]-b[j,1])))
    r=BASE/'P30W_can3_相机_20261210T055907Z/主板文件'
    cfg=r/'share/latentos_config/robot/P30W/C0/HW0D3/common/echo'
    for p,words in [(cfg/'mode/client_shm.yaml',['pool_size: 67108864']),
                    (cfg/'key/bridge/imu.yaml',['latentos/imu','config: "client_shm"']),
                    (cfg/'key/bridge/joint.yaml',['latentos/joint_state','latentos/joint_command_mit','config: "client_shm"']),
                    (r/'include/latentos/echo/detail/zenoh_shm_topic_impl.h',['.alloc_gc_defrag_blocking(total_size)','publisher_->put(ZenohShmMakeWireBytes'])]:
        lines=p.read_text().splitlines()
        for word in words:
            hits=[str(k) for k,line in enumerate(lines,1) if word in line]
            require(hits,'reference')
            bundles['本机配置'].append(dict(file=str(p.relative_to(r)),sha256=digest(p),field=word,lines=','.join(hits)))
    return bundles


def execute(dest):
    from .periodic_report import summary,describe
    data=collect(sources())
    x=summary(data)
    report=describe(x)
    dest.mkdir(exist_ok=False)
    for k,v in data.items():write(dest/(k+'.csv'),v)
    (dest/'汇总.json').write_text(json.dumps(dict(x,device=DEVICE,urdf=SHA),ensure_ascii=False,indent=2)+'\n')
    (dest/'报告.md').write_text(report)
    print('PASS', {k:len(v) for k,v in data.items()})


def main():
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('dest',type=Path)
    args=ap.parse_args()
    if not args.verify:
        execute(args.dest)
        return
    with TemporaryDirectory(dir=args.dest.parent) as d:
        check=Path(d)/'expected'
        execute(check)
        for name in check.iterdir():
            require(digest(args.dest/name.name)==digest(name),name.name)


if __name__=='__main__':main()
