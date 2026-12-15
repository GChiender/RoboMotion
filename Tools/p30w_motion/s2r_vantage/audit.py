"""Rescore the sealed baseline and new jobs under the same audit, also at every re-entry."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
from s2r_detour import score
from s2r_detour.score import load,read,sha,csv_out,require
from . import study,metrics
from .study import HERE,OLD,CONFIG

measure=score.additional
OLD_ROOT=OLD/'复验'


def save(out,name,rows):
    columns=dict.fromkeys(key for row in rows for key in row)
    csv_out(out/(name+'.csv'),[columns|r for r in rows])


def one(args):
    mode,root,cfg,model,key,rec=args
    s,k,a=key
    episodes=[]
    def extra(path,q,spec,c,z,body,log,ob,h,scan,arm,cells):
        data,ticks=measure(path,q,spec,c,z,body,log,ob,h,scan,arm,cells)
        p,inside,_,_,_,_,_,_,x,y,_=score.audit.geometry(c,q)
        center,ms,wall,events=metrics.scenario(spec,c,q,p,inside,x,y,ob,z['command'],ticks,
                                  h['peak_xy'][160:],h['peak_spin'][160:])
        require(len(events)==data['episodes'] and sum(e['overlap'] for e in events)==data['overlap_ms'],'entry check')
        data.update(center_mm=center,circle_ms=ms,wall_mm=wall,world_valid=int(wall is None or wall>=-1e-6),
                    all_still=int(all(e['still'] for e in events)),line_offset=c.get('line_offset',0))
        for j,e in enumerate(events):
            episodes.append(dict(site=s,kind=k,layout=mode,event=j+1,**e))
        for j,tick in enumerate(ticks):
            tick.update(vx=z['command'][j,0],vy=z['command'][j,1],omega=z['command'][j,2],
                        ask_x=z['requested'][j,0],ask_y=z['requested'][j,1],ask_w=z['requested'][j,2],
                        speed=float((body[j,7]**2+body[j,8]**2)**.5))
        return data,ticks
    with patch.object(score,'additional',extra):
        groups=score.one((root,cfg,model,key,rec))
    row,=groups[0]
    if mode!='old':row['source']='路线/'+mode+'/'+row['source'].split('/',1)[1]
    for group in groups:
        for r in group:r['layout']=mode
    row['passed']=int(row['joint'] and row['all_still'] and row['world_valid'])
    return (*groups,episodes)


def tasks(root):
    configs,model=study.design()
    old=load(OLD_ROOT/'设计.json')
    refs={(r['site'],r['kind']):r for r in read(OLD/'核验/任务.csv')}
    todo=[]
    cfgs={'old':old,**configs}
    for mode,cfg in cfgs.items():
        folder=root/mode if mode!='old' else OLD_ROOT
        require(cfg==load(folder/'设计.json'),'plan drift')
        for key,rec in zip(cfg['jobs'],load(folder/'回执.json'),strict=True):
            s,k,a=key
            if k.split('_')[0] not in study.ex.BYPASS:continue
            if k not in ('avoid_plus','avoid_minus'):
                require(old['conditions'][k][s]==cfg['conditions'][k][s] and
                        cfg['closures'][s]['cells']==old['closures'][s]['cells'],'world drift')
            todo.append((mode,folder,cfg,model,key,rec))
    return todo,cfgs,refs


def matrix(root,out,n):
    todo,cfgs,refs=tasks(root)
    require(len(todo)==210,'scope')
    with ProcessPoolExecutor(n) as pool:values=list(pool.map(one,todo))
    groups=[[r for part in g for r in part] for g in zip(*values,strict=True)]
    rows=groups[0]
    for r in rows:
        if r['layout']=='old':
            ref=refs[r['site'],r['kind']]
            for k in ('trace','strict','joint','overlap_ms','gap_mm','high_ms','end_ms','still500','reason','pose','source'):
                require((str(r[k]) if r[k] is not None else '')==ref[k],'old '+k)
        else:require(sha(root.parent/r['source'])==r['trace'],'source')
    require(sum(r['signed'] for r in rows)==len(groups[2]) and sum(r['episodes'] for r in rows)==len(groups[4]),'receipts')
    out.mkdir()
    for name,rows in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
        save(out,name,rows)
        print(name,len(rows),flush=True)


if __name__=='__main__':matrix(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
