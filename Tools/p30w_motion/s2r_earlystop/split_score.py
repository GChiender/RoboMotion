"""Rebuild each offline receipt and compare complete triplets, including all failures."""
from pathlib import Path
from statistics import median
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np

from s2r_reentry import brake_loss,brake_score as prior
from s2r_sweep.clock_review import table
from s2r_coast.proof import check
from s2r_crossing.grade import read
from .split import first,brake,inputs,label,verify,sha,write,load,require
from .coast_data import archived,decode
from .coast_score import prefix
from .split_report import render

PILOT='1344b8733cfd43d37bf36f823e26c7b8987a6ae849afd54913998d4bdb31515b'
MODES=('base','long','split')


def triads(rows):
    out=[]
    for site in sorted({v['site'] for v in rows}):
        group=[v for v in rows if v['site']==site]
        if (len(group)!=3 or set(v['kind'] for v in group)!=set(brake.KINDS) or
                len({v['phase'] for v in group})!=1):
            raise ValueError('three distinct situations per site')
        record=dict(phase=group[0]['phase'],site=site,steps=sum(v['steps'] for v in group))
        for m in MODES:
            for field in ('passed','signed'):
                k=m+'_'+field
                record[k]=sum(v[k] for v in group)
            record[m+'_all']=int(record[m+'_passed']==3)
            record[m+'_max_deg']=max(v[m+'_peak_deg'] for v in group)
            record[m+'_failures']='|'.join(sorted(v['kind'] for v in group if not v[m+'_passed']))
        out.append(record)
    return out


def aggregate(rows):
    if not rows:raise ValueError('empty')
    out=dict(sites=len({r['site'] for r in rows}),n=len(rows),steps=sum(r['steps'] for r in rows))
    for mode in MODES:
        prefix=mode+'_'
        if any(r[prefix+'passed'] not in (0,1) or not 0<=r[prefix+'signed']<=r['steps'] or
               not np.isfinite(r[prefix+'peak_deg']) or r[prefix+'peak_deg']<0 for r in rows):
            raise ValueError('invalid result')
        for key in ('signed','passed'):
            out[prefix+key]=sum(v[prefix+key] for v in rows)
        peaks=[v[prefix+'peak_deg'] for v in rows]
        out[prefix+'max_peak_deg']=max(peaks)
        out[prefix+'median_peak_deg']=median(peaks)
        if mode=='split':continue
        out['lost_'+mode]=sum(v[prefix+'passed']>v['split_passed'] for v in rows)
        out['saved_'+mode]=sum(v[prefix+'passed']<v['split_passed'] for v in rows)
        out[prefix+'worse_peak']=sum(v[prefix+'peak_deg']<v['split_peak_deg'] for v in rows)
        out[prefix+'median_delta_deg']=median(v['split_peak_deg']-v[prefix+'peak_deg'] for v in rows)
        saved=[v[prefix+'end_ms']-v['split_end_ms'] for v in rows if v[prefix+'passed'] and v['split_passed']]
        out[prefix+'common']=len(saved)
        out[prefix+'median_saved_ms']=median(saved) if saved else None
    return out


def losses(d,site,arms):
    """For a new loss, re-fit all three at its actual final stop, if reached."""
    p,row,_,_=arms[-1]
    if row['passed']:return []
    with np.load(p) as z:
        step=brake_loss.terminal(z['command'],z['observations'][:,1])
    task=load(p.with_name('review.json'))['tasks'][step-1]
    out=[]
    for f,v,h,changed in arms:
        require(load(f.with_name('review.json'))['tasks'][step-1]==task,'wrong task')
        if changed is None:changed=decode(f,v,h,v['mode'])[1]
        mon=load(f.parent.parent/'monitor.json')
        with patch.dict(prior.FOCUS,{site:(step,task[1])}):
            out.append(prior.focus(f,d['cfg']['maps'][site],v,mon,v['mode'],changed))
    return out


def score(args):
    d,j,phase,folder,rec,refs,expected=args
    s,k=j[2:4]
    require(rec['mode']=='split' and rec['result']['job']==j,'ordered job')
    candidate,path,_=prior.score(folder,d,rec['result'],'split')
    check(path,True)
    _,changed,pick,ob,_=decode(path,candidate,rec['raw'],'split')
    starts=[]
    for old,row,h in refs:
        require(sha(old)==row['trace'],'reference')
        for field in prior.CLOCK+('steps','provider','route_hash'):
            value=candidate[field]
            require(('' if value is None else str(value))==row[field],'clock '+field)
        starts.append(prefix(path,old))
    first_edit=20*min(pick) if pick else -1
    first_short=min((20*i for i,t in pick.items() if t==6),default=-1)
    require(starts==[first_edit,first_short] and (first_edit==-1 or first_edit>=d['horizon']),'first difference')
    with np.load(path) as z:
        command=z['command'];req=z['requested']
        require(not req[ob[:,17]==0].any(),'permit')
        prev=np.vstack((np.zeros((1,3)),command[:-1]))
        np.testing.assert_allclose(command,prev+np.clip(req-prev,[-.02,-.02,-.04],[.02,.02,.04]),rtol=0,atol=1e-12)
    review=candidate['review_ms']
    result=dict(site=s,kind=k,phase=phase,steps=candidate['steps'],vs_base_ms=first_edit,vs_long_ms=first_short,
                short_count=sum(v==6 for v in pick.values()),long_count=sum(v==12 for v in pick.values()),
                edits=int(changed.sum()),blocked=int(sum(changed&(ob[:,7]>0))),
                review=int(changed[review//20:].sum()) if review is not None else 0)
    arms=[(*ref,None) for ref in refs]+[(path,candidate,rec['raw'],changed)]
    for _,v,_,_ in arms:
        prefix_name=v['mode']+'_'
        for field in ('passed','signed','end_ms'):
            result[prefix_name+field]=int(v[field])
        for field in ('reason','trace','alarm_ms','review_ms'):
            result[prefix_name+field]=v[field]
        result[prefix_name+'peak_deg']=float(v['peak_deg'])
    for m in MODES[:2]:
        for field in ('passed','signed','peak_deg'):
            result['delta_'+m+'_'+field]=result['split_'+field]-result[m+'_'+field]
    if expected:
        require(all(expected[key]==('' if candidate[key] is None else str(candidate[key]))
                    for key in ('trace','passed','signed','peak_deg','reason','end_ms')),'pilot score')
    for key in ('route_hash','provider','pictures','monitor','log','peaks','link','pose','first_permit','release_ms','strict500'):
        result[key]=candidate[key]
    result['source']=('coast/三维/split/' if phase=='pilot' else 'split/三维/'+label(j)+'/')+candidate['source']
    result['raw']=rec['raw']
    return result,losses(d,s,arms)


def pilot():
    src=first.ROOT
    require(sha(src/'SHA256SUMS')==PILOT,'pilot lock')
    repo=src.parents[2]
    for line in (src/'SHA256SUMS').read_text().splitlines():
        digest,relative=line.split('  ',1)
        require(sha(repo/relative)==digest,'locked '+relative)
    rows=read(src/'正式/轨迹.csv')
    main={(r['site'],r['kind']):r for r in rows if r['mode']=='split'}
    require(len(main)==12,'pilot rows')
    return main


def prepare(root):
    d,spec=inputs()
    require(load(root/'设计.json')==spec,'different extension design')
    archive=archived()
    old=first.ROOT/'三维'
    expected=pilot()
    group={}
    for r in load(old/'回执.json'):
        if r['mode']!='split':continue
        j=r['result']['job']
        key=tuple(j[2:4])
        require(j in spec['pilot'] and key not in group,'pilot roster')
        group[key]=(d,j,'pilot',old/'split/三维',r,archive[key],expected[key])
    for j,r in zip(spec['jobs'],load(root/'回执.json'),strict=True):
        key=tuple(j[2:4])
        path=root/label(j)
        require(r==verify(path,j) and key not in group,'extension roster')
        group[key]=(d,j,'extension',path/'三维',r,archive[key],None)
    require(set(group)==set(archive),'all matched')
    return [group[k] for k in sorted(group)]


def report(root,out,n):
    require(1<=n<=9,'worker count')
    jobs=prepare(root)
    with ProcessPoolExecutor(n) as pool:records=list(pool.map(score,jobs))
    rows=[r for r,detail in records]
    details=[v for r,detail in records for v in detail]
    maps=triads(rows)
    require(len(rows)==96 and len(maps)==32,'coverage')
    proof=dict(device=False,prior=first.PIN,pilot=PILOT,design=sha(root/'设计.json'),receipt=sha(root/'回执.json'))
    groups=[]
    for phase,count in (('pilot',12),('extension',84),('all',96)):
        rr=[r for r in rows if phase=='all' or r['phase']==phase]
        mm=[r for r in maps if phase=='all' or r['phase']==phase]
        require(len(rr)==count==3*len(mm),'partition')
        proof[phase]=aggregate(rr)
        for m in MODES:
            proof[phase][m+'_all_three']=sum(v[m+'_all'] for v in mm)
        for key in ('short_count','long_count','edits','blocked','review'):
            proof[phase][key]=sum(r[key] for r in rr)
        for k in ('all','dynamic',*brake.KINDS):
            selected=[r for r in rr if k=='all' or r['kind']==k or k=='dynamic' and r['kind']!='avoid_clear']
            groups.append(dict(phase=phase,condition=k,**aggregate(selected)))
    proof['failed']=[(r['site'],r['kind'],r['split_reason']) for r in rows if not r['split_passed']]
    require(len(details)==3*len(proof['failed']),'failure details')
    out.mkdir()
    table(out,'逐任务',rows)
    table(out,'逐图',maps)
    table(out,'分组',groups)
    if details:table(out,'失败停点',details)
    proof['tables']={f.name:sha(f) for f in sorted(out.glob('*.csv'))}
    write(out/'回执.json',proof)
    (out/'报告.md').write_text(render(proof,rows,groups,details),encoding='utf-8')
    print(proof['all'],proof['failed'],flush=True)


if __name__=='__main__':report(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),int(sys.argv[3]))
