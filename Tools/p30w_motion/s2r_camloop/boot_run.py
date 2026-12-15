"""Offline camera skew and first paired delivery calibration for P30W."""
import csv,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from .boot import MS,COUNT,select,forecast,tick,require
from .boot_source import SETS,cameras,windows
from .boot_check import audit as prior_audit,exceptions,missing,rejected_startup


def rounded(x):
    return round(float(x),6)


def dump(folder,name,rows):
    with (folder/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def streams(sources):
    boots={}
    audit=[]
    valid={}
    excluded=[]
    for label in SETS:
        source=cameras(label)
        if label=='B':
            sources['B_diagnostic']=rejected_startup(source)
        for (cam,epoch),h in source.items():
            r=h['frames']
            other=source.get(('video2' if cam=='video0' else 'video0',epoch))
            boot=boots.setdefault(h['boot'],'boot'+str(len(boots)+1))
            reason=('empty' if not len(r) else 'rate' if h['hz']!=10 else
                    'epoch' if not other or not len(other['frames']) else
                    'boot' if other['boot']!=h['boot'] else 'rate' if other['hz']!=10 else 'ok')
            audit.append(dict(session=label,epoch=epoch,boot=boot,cam=cam,hz=h['hz'],frames=len(r),
                              first=int(r[0,0]) if len(r) else '',last=int(r[-1,0]) if len(r) else '',
                              missed=int(r[-1,0]-r[0,0]+1-len(r)) if len(r) else 0,check=reason))
            if reason!='ok':
                if len(r):excluded.append((label,cam,epoch,len(r),reason))
                continue
            if cam!='video2':
                continue
            name=label+str(epoch)
            rear=other['frames']
            ix,rejected=select(r[:,:3],rear[:,:3],(label,h['boot'],epoch),(label,other['boot'],other['epoch']))
            f,g=r[ix[:,0]],rear[ix[:,1]]
            q=f[:,0]
            require(np.array_equal(q,g[:,0]),'sequence')
            origin=np.minimum(f[:,1],g[:,1])
            ready=np.maximum(f[:,2],g[:,2])
            targets={'phase':(g[:,1]-f[:,1])/MS,'pair_ready':(ready-f[:,1])/MS}
            pred={k:forecast(q,origin,ready,x) for k,x in targets.items()}
            use=np.isfinite(pred['phase']['boot'])
            require(all(np.array_equal(use,np.isfinite(x)) for z in pred.values() for x in z.values()),
                    'prediction coverage')
            first=int(np.flatnonzero(use)[0])
            require(first>=COUNT and np.all(np.diff(q[:COUNT])==1) and ready[COUNT-1]<origin[first],
                    'warmup availability')
            row=dict(stream=name,boot=boot,front=len(r),rear=len(rear),accepted=len(ix),warmup=first,
                     scored=int(use.sum()),start_seq=int(q[0]),end_cal_seq=int(q[COUNT-1]),
                     test_seq=int(q[first]),test_after_s=rounded((origin[first]-origin[0])/1e9),
                     phase_ms=rounded(pred['phase']['boot'][first]),ready_ms=rounded(pred['pair_ready']['boot'][first]),
                     phase_all_ms=rounded(np.median(targets['phase'])),
                     phase_last31_ms=rounded(np.median(targets['phase'][-COUNT:])),
                     splits=int(np.count_nonzero(np.diff(q)!=1)))
            for k in ('front_only','rear_only','start','gap','late','skew','neighbor'):
                row[k]=rejected.get(k,0)
            valid[name]=dict(seq=q,front=f,rear=g,targets=targets,pred=pred,use=use,row=row,
                             stamp=f[:,1]-f[0,1],raw=(r,rear))
    require(set(valid)=={'C1','C2','S1','P1','D1'} and len(boots)==3 and
            sum(x[3] for x in excluded)==3604,'stream coverage')
    sources['excluded']=excluded
    return audit,valid


def actions(data,info):
    coverage=[]
    for name,x in data.items():
        groups={'later':x['use']}
        if name not in info:
            x['groups']=groups
            continue
        index=3 if name=='C1' else 4
        def inside(ts):
            return (ts[:,index]>=a)&(ts[:,index]<b)
        buckets=defaultdict(lambda:np.zeros(len(x['seq']),bool))
        for event,label,a,b in info[name]:
            mask=inside(x['front'])&inside(x['rear'])
            groups[event]=mask&x['use']
            bucket=label if name=='C1' else ('D7_ref' if event=='D7' else 'D8-10')
            require(not np.any(buckets[bucket]&mask),'overlap')
            buckets[bucket]|=groups[event]
            nr,nl=(int(inside(arr).sum()) for arr in x['raw'])
            coverage.append(dict(stream=name,event=event,status=label,
                                 clock='host_rx_mono_ns' if index==3 else 'board_unix_ns',start_ns=a,end_ns=b,
                                 front=nr,rear=nl,both=int(mask.sum()),tested=int(groups[event].sum())))
        groups.update({k:v for k,v in buckets.items() if k!='D7_ref'})
        x['groups']=groups
    return coverage


def evaluate(x,name,window,mask):
    if not np.any(mask):
        return []
    result=[]
    for target,y in x['targets'].items():
        vals=y[mask]
        for key,forecasted in x['pred'][target].items():
            pred=forecasted[mask]
            error=pred-vals
            dist=np.abs(error)
            row=dict(stream=name,window=window,quantity=target,method=key,n=len(vals),
                     truth_ms=rounded(np.median(vals)),pred_ms=rounded(np.median(pred)),
                     bias_ms=rounded(np.mean(error)),mae_ms=rounded(dist.mean()),
                     p95_ms=rounded(np.percentile(dist,95)),max_ms=rounded(dist.max()),
                     gt1=int((dist>1+1e-10).sum()),gt4=int((dist>4+1e-10).sum()),
                     tick_early=None,tick_late=None)
            if target=='pair_ready':
                ticks=lambda lag:tick(x['stamp'][mask]+np.rint(lag*MS).astype(np.int64))
                shift=ticks(pred)-ticks(vals)
                row.update(tick_early=int((shift<0).sum()),tick_late=int((shift>0).sum()))
            result.append(row)
    return result


def blocks(name,x):
    rows=[]
    seq=x['seq']
    phase=x['targets']['phase']
    for j,ix in enumerate(np.array_split(np.flatnonzero(x['use']),10),1):
        w=phase[ix]
        row=dict(stream=name,part=j,first=int(seq[ix[0]]),last=int(seq[ix[-1]]),n=len(ix),
                 start_s=rounded(x['stamp'][ix[0]]/1e9),end_s=rounded(x['stamp'][ix[-1]]/1e9),
                 p05_ms=rounded(np.percentile(w,5)),median_ms=rounded(np.median(w)),
                 p95_ms=rounded(np.percentile(w,95)),
                 ready_ms=rounded(np.median(x['targets']['pair_ready'][ix])))
        for key in ('boot','median31','periodic'):
            row[key+'_mae_ms']=rounded(np.abs(x['pred']['phase'][key][ix]-w).mean())
        rows.append(row)
    return rows


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    require(not any(folder.iterdir()),'output exists')
    sources=dict(sessions={k:dict(folder=path,sha256=pin) for k,(path,pin) in SETS.items()})
    audit,data=streams(sources)
    marker_windows=windows()
    actions_table=actions(data,marker_windows)
    require(all(not np.any((cam[:,3]>=a)&(cam[:,3]<b)) for cam in data['C2']['raw']
                for name,label,a,b in marker_windows['C1']),'host marker after reboot')
    d=data['D1']
    mask=d['groups']['D7']
    ref={key:float(np.median(y[mask])) for key,y in d['targets'].items()}
    require(ref['phase']==5.264 and int(mask.sum())==100 and int(d['groups']['D8-10'].sum())==301,
            'D7 clock reference')
    stats=[]
    sections=[]
    for name,x in data.items():
        for key,preds in x['pred'].items():
            preds['D7']=np.full(len(x['seq']),ref[key])
            if key=='phase':
                preds['old']=np.full(len(x['seq']),-4.)
        for window,mask in x['groups'].items():
            stats.extend(evaluate(x,name,window,mask))
        sections.extend(blocks(name,x))
    checked=[r for name,x in data.items() for r in prior_audit(name,x)]
    rejected=[r for name,x in data.items() for r in exceptions(name,x)]
    rows=[x['row'] for x in data.values()]
    require(len(rejected)==sum(sum(row[k] for k in ('front_only','rear_only','start','gap','late','skew','neighbor')) for row in rows),'exceptions')
    gaps=[r for name,x in data.items() for r in missing(name,*x['raw'])]
    dump(folder,'缺号',gaps)
    dump(folder,'因果复算',checked)
    dump(folder,'未配对',rejected)
    for fname,output in [('开流检查',audit),('有效配对',rows),('动作窗',actions_table),('后段漂移',sections),('误差',stats)]:
        dump(folder,fname,output)
    focus=[r for r in stats if r['window'] in ('later','exported','D8-10')]
    result=dict(offline_only=True,independent_physical_validation=False,sources=sources,
                convention='rear minus front driver time, pair_ready = max(board dequeue) minus front driver time',
                calibration_pairs=COUNT,D7_reference_ms=ref,streams=rows,prior_only=checked,scores=focus)
    with (folder/'汇总.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    print('Verified',len(audit),'camera starts,',len(rows),'qualified pairs of streams,',
          sum(r['scored'] for r in rows),'subsequent pairs,',len(actions_table),'action windows')


if __name__=='__main__':
    main(Path(sys.argv[1]))
