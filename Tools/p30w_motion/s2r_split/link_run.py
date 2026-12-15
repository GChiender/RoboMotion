"""Offline reproducible per-camera arrival reconstruction. No simulation or inference."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from .link_source import Sources,require
from .link import MS,bound,difference,projection,shift

def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def pairwise(d,udp,archive):
    front,rear=d['video2',1],d['video0',1]
    q=udp['f3'].copy()
    h=udp['f6'].copy()
    prior,full,gpu=archive
    out=[]
    for n,(f,r,old,g) in enumerate(zip(front,rear,full,gpu,strict=True)):
        require(n==f['seq']==r['seq']==old['seq']==g['seq'] and f['boot']==r['boot'],'pair')
        require(old['received_ns']==max(f['h'],r['h']) and g['due']==[r['h'],f['h']]
                and old['stamp_ns']==min(f['s'],r['s']) and f['v']<r['v'],'archived pair')
        if n==2775:
            require(not any(v[level]["alarm"] for v in g["views"] for level in ("first","full")),
                    "archived signal changed")
        ftx,rtx=projection(f,r)
        lower,upper=difference(f['q'],r['q'],f['h'],r['h'])
        probe=shift(q,h,min(f['q'],r['q']),min(f['h'],r['h']))
        row=dict(seq=n,dq_diff=r['q']-f['q'],rx_diff=r['h']-f['h'],diff_lb=lower,diff_hi=upper,
                 margin=max(f['uncert'],r['uncert']),legacy_pair_tx=old['received_ns']-old['stamp_ns']-
                 (max(f['q'],r['q'])-f['v']),first_result=min(g['first']),finish=g['done'])
        for idx,(side,a,tx) in enumerate([('rear',r,rtx),('front',f,ftx)]):
            ref=prior[n*2+idx]
            require(a['camera']==ref['camera'] and ref['seq']==n and ref['stamp_ns']==a['s'] and
                    ref['host_ns']==a['h'] and ref['anchors']=={k:a['board_ns']+a[k+'_shift'] for k in ('imu','state','target')},
                    'archived side')
            lb,w=bound(q,h,a['q'],a['h'])
            values=dict(v=a['v'],dq=a['q'],rx=a['h'],stamp=a['s'],bytes=a['bytes'],own_tx=a['tx'],tx=tx,
                        lb=lb,udp_row=w+1 if w is not None else None,udp_q=int(q[w]) if w is not None else None,
                        udp_h=int(h[w]) if w is not None else None,
                        probe=a['h']-a['q']-probe if lb is not None and probe is not None else None,
                        decode_done=g['end'][idx],first=g['first'][idx],complete=g['complete'][idx])
            row.update({side+'_'+k:v for k,v in values.items()})
        require(row['legacy_pair_tx']==max(f['q']+ftx,r['q']+rtx)-max(f['q'],r['q']) and
                r['q']+rtx-f['q']-ftx==row['rx_diff'],'arrival projection')
        if n:
            prev=out[-1]
            start=prev['front_v']-prev['margin']
            row['old_age']=max(f['q']+ftx,r['q']+rtx)-start
            row['same_lb']=max(a['q']-start+(old['received_ns']-a['h'])*100//101 for a in (r,f))
            if row['rear_lb'] is not None and row['front_lb'] is not None:
                row['udp_age_lb']=max(row[s+'_dq']+row[s+'_lb'] for s in ('front','rear'))-start
        out.append(row)
    return out

def alternate(b,pairs):
    """Repeat the existing 15 Hz counterfactual, keeping the D-side residuals separate."""
    b=b['video2',1][6:]
    d=pairs[7:]
    require(len(b)==858 and len(d)==5294,'reference cadence')
    track=[]
    for k in range(8074):
        epoch,j=divmod(2*k,len(b)-1)
        p=d[k%len(d)]
        f=b[j]['v']-b[0]['v']+epoch*(b[-1]['v']-b[0]['v'])+d[0]['front_v']-d[0]['rear_v']
        r=f+p['rear_v']-p['front_v']
        qf=f+b[j]['q']-b[j]['v']
        qr=r+b[j+1]['q']-b[j+1]['v']
        old=max(qf,qr)+p['legacy_pair_tx']
        rf=qf+p['front_tx']
        rr=qr+p['rear_tx']
        item=dict(k=k,seq=k+7,d_seq=p['seq'],b_seq=b[j]['seq'],image_seq=(k+4473)%5301,front=f,rear=r,
                  qf=qf,qr=qr,old=old,rf=rf,rr=rr,join=max(rf,rr),change=max(rf,rr)-old,lead=rr-rf,
                  margin=p['margin'])
        if track:
            item.update(old_gap=old-track[-1]['old'],split_gap=item['join']-track[-1]['join'],
                front_gap=rf-track[-1]['rf'],rear_gap=rr-track[-1]['rr'])
        track.append(item)
    require(track[-2]['rear']<=540000*MS<track[-1]['rear'],'counterfactual horizon')
    return track

def run(out):
    src=Sources()
    udp=src.udp()
    streams={}
    main={}
    for label in 'BD':
        main[label]=src.history(label)
        streams[label]=src.video(label,main[label])
        save(out/f'{label}逐帧.csv',[x for v in streams[label].values() for x in v])
    pairs=pairwise(streams['D'],udp,src.replay())
    save(out/'D双摄.csv',pairs)
    track=alternate(streams['B'],pairs)
    save(out/'拆分15Hz.csv',track)
    from .link_gap import check
    detail=check(src,pairs,udp,main['D'],save,out)
    (out/'2775核验.json').write_text(json.dumps(detail,indent=2))
    (out/'来源.json').write_text(json.dumps(src.used,ensure_ascii=False,indent=2,sort_keys=True))
    print('pairs',len(pairs),pairs[2775])
    print('ages',[(r['k'],r['d_seq'],r['change'],r['lead']) for r in track if r['d_seq']==2775])

if __name__=='__main__':run(Path(sys.argv[1]))
