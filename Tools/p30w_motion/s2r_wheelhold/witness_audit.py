"""Rebuild raw detector decisions and stop evidence; score truth only after the simulated action."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from s2r_station import contact as c,evidence as e
from .witness_scene import HERE,SETUPS,origin,sha,load,plan,require
from .witness_replay import plant,archived,replay,digest,export

def compare(item,reference,case):
    row,votes,path,rgb,entry,folder=item
    before,shots,old,images,_,_=reference
    site=row['site']
    docs=load(path.with_name('review.json'))
    rejected=case=='power'
    if rejected:
        veto=int(row['review_ms'])
        check,=(r for r in votes if not int(r['accepted']))
        step=int(check['action'].split(':')[-1])
        require(row['reason']=='contact_shaft_rate' and row['complete']=='0' and len(votes)==2 and
            check['station']=='2' and check['truth']=='alarm' and check['vote']=='normal' and
            veto==int(check['time_ms'])+1400 and e.terminal(docs['events'],veto,step),'veto')
        require(not any(r['accepted'] and r['ms']>=veto for r in docs['replies']),'accepted after denial')
    else:
        require(row==before and votes==shots and row['qualified']=='1' and len(votes)==3,'normal deviation')
        veto=int(row['end_ms'])
    require(all((v['time_ms'],v['action'],v['image'])==(oldshot['time_ms'],oldshot['action'],oldshot['image'])
                for v,oldshot in zip(votes,shots)),'differing photos')
    k=veto//20
    quiet=0
    speed=yaw=None
    with np.load(path) as z,np.load(old) as previous:
        for field in ('plant','observations','command','requested','mit','torques'):
            require(len(z[field])>=k and np.array_equal(z[field][:k],previous[field][:k]),'before decision '+field)
        if rejected:
            p=z['plant'][k:]
            quiet=len(p)
            speed=float(np.max(np.hypot(*p[:,7:9].T)))
            yaw=float(np.max(abs(p[:,12])))
            require(not z['command'][k:].any() and not z['requested'][k:].any() and not z['observations'][k:,17].any()
               and speed<=.01 and yaw<=.05 and quiet>=30,'after veto')
    with np.load(rgb) as now,np.load(images) as prev:
        i=int(sum(now['clock'][:,0]<veto))
        require(i>0 and np.array_equal(now['clock'][:i],prev['clock'][:i]) and
           np.array_equal(now['rgb'][:i],prev['rgb'][:i]),'before decision RGB')
    return dict(aligned_steps=k,aligned_frames=i,comparison_end_ms=veto,zero_commands=quiet,
                max_stop_mps=speed,max_stop_rad_s=yaw)

def audit(data,base,out):
    rows=[];records={}
    for case,(event,loss) in SETUPS.items():
        for mode in c.MODES:
            src=base/case/mode
            active=e.matrix(src,plan(mode,case))
            require(set(active)==set(c.SITES),'map coverage')
            for site,item in active.items():
                r,votes,path,rgb,entry,folder=item
                reference=data[site,mode,event]
                seen,stored=archived(site,item)
                counts=folder/(site+'-shaft.json')
                logs,samples,journal=replay(site,seen,plant.device(loss))
                require(sha(counts)==entry['shaft'] and load(counts)==samples and logs==stored and
                    journal==sha(path.parent.parent/'panel.jsonl'),'raw replay')
                require(len(samples)==len(votes) and int(r['alarm_signed'])==0 and
                    sum(log['allow'] for log in logs)==(1 if case=='power' else 3),'station count')
                require(all(a['allow']==bool(int(v['accepted'])) for a,v in zip(logs,votes,strict=True)),'signed count')
                checks=compare(item,reference,case)
                info=dict(site=site,provider=mode,condition=case,reference=event,cut_ms=loss,approved=sum(x['allow'] for x in logs),
                    completion=int(r['complete']),status=r['reason'],end_ms=int(r['end_ms']),trace=r['trace'],rgb=r['rgb'],
                    control=reference[0]['trace'],counter_sha=entry['shaft'],contact_sha=entry['contact'],review_sha=r['log'],
                    panel_sha=journal,**checks)
                rows.append(info)
                records['/'.join((case,mode,site))]=dict(inputs=stored,observations=samples,
                       photos=[v['image'] for v in votes],receipt=entry,details=info)
    require(len(rows)==8 and Counter(v['status'] for v in rows)=={'contact_shaft_rate':4,'complete':4},'trial count')
    for site in c.SITES:
        for case in SETUPS:
            a,b=[r for r in rows if r['site']==site and r['condition']==case]
            require(a['trace']==b['trace'] and a['rgb']==b['rgb'],'branch mismatch')
    e.csv_out(out/'整图验证.csv',rows)
    origin.write(out/'闭环记录.json',dict(device=False,live_model=False,review_only=True,simulation=records))
    print('MATCH closed loop',len(rows),sum(r['zero_commands'] for r in rows))
if __name__=='__main__':
    base,out=map(Path,sys.argv[1:])
    audit(export(out),base,out)
