"""D-stage reconstruction with non-overlapping splits and worst-phase tests."""
from pathlib import Path
import json,sys,csv
import numpy as np
from s2r_camloop.audit import require,sha,csvrows,load,overruns
from s2r_rgb.inputs import jsonl
from s2r_crossdepth.clockfit import table
from s2r_recovery.simulate import CAM,route
from .stages import ARMS,MS,HERE,intervals
from .window import maximum,original,profile
from s2r_camloop.report import save

def summarize(kind,values):
    x=np.array(values,dtype=float)
    require(x.size>0 and np.isfinite(x).all(),'measurements')
    return dict(metric=kind,n=len(x),p05=np.percentile(x,5),p50=np.median(x),p95=np.percentile(x,95),
                p99=np.percentile(x,99),minimum=x.min(),maximum=x.max(),mean=x.mean())

def historical():
    p,v=original()
    gpu=jsonl(CAM/'gpu.jsonl')
    historic=route.original(CAM)
    window={r['seq']:r['window'] for r in table()}
    summaries=[];rows=[]
    keys=['dq','to_rx','decode_schedule','decode','wait_peer','infer_wait','first_both','finish_both','sync_publish']
    for i,f,r,dq,t,margin in p.tolist():
        g=gpu[i];u=historic[i];rx=u['received_ns']
        j=g['due'].index(rx)
        require(i==u['seq']==g['seq'] and max(g['due'])==rx and t-f==g['done']-u['stamp_ns']==u['age_ns'],'stage time')
        dur=intervals([f,dq,t-(g['done']-rx)])
        dur+=intervals([rx,g['begin'][j],g['end'][j],max(g['end']),g['infer'],max(g['first']),max(g['complete']),g['done']])
        require(sum(dur)==t-f and sum(dur[2:])==v[i-7] and t-f>=margin,'timeline')
        rows.append(dict(seq=i,window=window.get(i,'other'),oldest_raw_ns=f,latest_raw_ns=r,ready_ns=t,
                   **{k:d/MS for k,d in zip(keys,dur,strict=True)},age=(t-f)/MS,post_rx=v[i-7]/MS,
                   post_dq=(t-dq)/MS,oldest_uncertainty=margin/MS))
    for tag in ['all','D7','D8','D9','D10']:
        sub=[r for r in rows if tag=='all' or r['window']==tag]
        for key in keys+['age','post_rx','post_dq','oldest_uncertainty']:
            summaries.append(dict(window=tag,**summarize(key,[r[key] for r in sub])))
    return rows,summaries,gpu

def thresholds():
    p,service=original()
    variates={'recorded':p[:,4],'rx_only':p[:,4]-service,'no_wire':p[:,3]+service,'only_dq':p[:,3],
               'zeroDQ':profile('zeroDQ')[:,4],'zeroDQ_wire0':p[:,2]+service}
    variates.update({'rx'+str(n):p[:,1]+n*MS+service for n in [10,12,14,15,20,25,30,35,40]})
    rows=[]
    for tag,ready in variates.items():
        require(np.all(ready>=p[:,2]) and np.all(np.diff(ready)>0),'clock inversion')
        for phase in range(20):
            due=(ready[1:]+phase*MS+20*MS-1)//(20*MS)*(20*MS)-phase*MS
            ages=due-p[:-1,1]+p[:-1,5]
            misses=np.where(ages>250*MS)[0]
            rows.append(dict(arm=tag,phase_ms=phase,transitions=len(ages),gaps=len(misses),first_seq=None if not len(misses)
                else int(p[misses[0]+1,0]),longest_ms=ages.max()/MS,worst_seq=int(p[np.argmax(ages)+1,0]),
                below_zero_margin_ms=float(np.maximum(0,ages-250*MS).sum()/MS)))
    bounds=[]
    for a,b in zip(p,p[1:]):
        seq,f,r,dq,end,m=b.tolist()
        width=maximum(int(a[1]),f,int(a[5]),int(service[seq-7]))
        bounds.append(dict(seq=seq,latest_rx_from_front_ms=width/MS,after_rear_ms=(width-(r-f))/MS,
                           recorded_rx_ms=(end-f-service[seq-7])/MS,headroom_ms=(width-(end-f-service[seq-7]))/MS,
                           max_service_real_rx_ms=(width-(end-f-service[seq-7])+service[seq-7])/MS))
    return rows,bounds

def gpu_verify(root,ref):
    from . import bench
    require(sha(Path(bench.__file__))==load(root/'setup.json')['sha'],'GPU program')
    rows=csvrows(root/'benchmark.csv')
    expected=CAM.parent/'横穿余量01/fast/逐对.csv'
    require(sha(expected)=='bf1f95a175351ca7058e7b8c9e9cd182b77ede829e27932a38a83d12f4862bdd','old reference')
    prior={int(r['seq']):r for r in csvrows(expected) if r['arm']=='base'}
    require([(r['arm'],int(r['seq'])) for r in rows]==[(a,i) for a in ARMS for i in range(4465,5049)],'complete runs')
    out=[];summaries=[];diffs=[];record={}
    from s2r_reserve.fast_core import canonical
    import hashlib
    def hashed(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
    for row in rows:
        a=row['arm'];n=int(row['seq']);g=ref[n]
        d={k:int(v) for k,v in row.items() if k not in ('arm','full0','full1','anon0','anon1')}
        for j in '01':
            old=g['views'][int(j)]
            require(g['due'][int(j)]==d['due'+j] and row['full'+j]==prior[n]['detail'+str(int(j)*2)]
                and row['anon'+j]==prior[n]['terminal'+str(int(j)*2)]
                and d['ref'+j]==int(row['anon'+j]==hashed(old)),'unequal outcomes')
            intervals([d[x+j] for x in ('due','begin','decode','prepared')]+[d['infer']])
            if n>=4473:
                require(d['ref'+j] and d['warn'+j]==old['first']['alarm'] and d['alert'+j]==old['full']['alarm'],'historical mismatch')
        rx=max(g['due'])
        j=str(g['due'].index(rx))
        step=intervals([rx,d['begin'+j],d['decode'+j],d['prepared'+j],max(d['prepared0'],d['prepared1']),
                d['infer'],d['first1'],d['secondary'],d['feature'],d['done']])
        require(sum(step)==d['services'] and d['infer']<d['first0']<=d['first1'],'cost')
        if n>4465:require(d['infer']>previous,'inference queue')
        previous=d['done']
        if n<4473:continue
        warn=[d['first'+j] for j in '01' if d['warn'+j]]
        r=dict(arm=a,seq=n,crops=d['crops'],**{k:x/MS for k,x in zip(
            ['schedule','decode','prepare','peer','queue','first_both','secondary','regions','tracking'],step,strict=True)},
            first_alarm_ms=(min(warn)-rx)/MS if warn else None,service_ms=sum(step)/MS,
            age_ms=(d['done']-route.original(CAM)[n]['stamp_ns'])/MS,
            remaining_ms=(route.original(CAM)[n-1]['stamp_ns']+250*MS-route.original(CAM)[n-1]['conversion_ns']-d['done'])/MS)
        out.append(r)
        record[a,n]=r
    metrics=['schedule','decode','prepare','peer','queue','first_both','secondary','regions','tracking','first_alarm_ms','service_ms','age_ms','remaining_ms']
    for a in ARMS:
        for k in metrics:summaries.append(dict(arm=a,**summarize(k,[r[k] for r in out if r['arm']==a and r[k]!=None])))
    for run in '12':
        for k in metrics:
            delta=[]
            for n in range(4473,5049):
                u=record['A'+run,n][k];v=record['B'+run,n][k]
                if u is not None:delta.append(v-u)
            a,b=[next(q for q in summaries if q['arm']==p+run and q['metric']==k) for p in 'AB']
            diffs.append(dict(run=run,**summarize(k,delta),faster=sum(v<0 for v in delta),p50_change=b['p50']-a['p50'],
                              p95_change=b['p95']-a['p95']))
    return out,summaries,diffs

def process(dest):
    hist,summary,g=historical()
    grid,bounds=thresholds()
    measurements,statistics,change=gpu_verify(HERE/'GPU',g)
    dest.mkdir()
    for name,rows in [('阶段',hist),('阶段分布',summary),('预算',grid),('余量',bounds),('推理',measurements),
            ('推理汇总',statistics),('前后差',change)]:save(dest,name,rows)
    print('RX bound',min(bounds,key=lambda v:v['latest_rx_from_front_ms']))
    for r in statistics:
        if r['metric'] in ('first_alarm_ms','service_ms','remaining_ms'):print(r['arm'],r['metric'],r['n'],round(r['p50'],3),round(r['p95'],3),round(r['maximum'],3))
if __name__=='__main__':process(Path(sys.argv[1]))
