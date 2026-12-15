"""Independent table, trace and rule pairing checks for one frozen release."""
import sys,csv
from pathlib import Path
import numpy as np
from s2r_async.ground import sha,load,require


def read(folder,key):
    with (folder/(key+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def independent(folder,extra):
    report=load(folder/'核验.json')
    for name,h in report['outputs'].items():require(sha(folder/name)==h,name)
    rows=read(folder,'任务');acks=read(folder,'回执');restarts=read(folder,'恢复')
    pairs=read(folder,'对照')
    require(len(rows)==(8 if extra else 80) and len(pairs)==len(rows)//2,'total')
    require(len(set((r['site'],r['surface'],r['model'],r['rule']) for r in rows))==len(rows),'unique')
    for a,b in zip(rows[::2],rows[1::2]):
        require(a['rule']=='base' and b['rule']=='xyz' and all(a[k]==b[k] for k in
            ('site','model','surface','ms','strict','trigger','first_resume_ms','review_ms','reason')),'pair')
        data=[]
        if not a['trigger']:continue
        for r in (a,b):
            d=folder/r['surface']/r['rule']/r['source']
            p=d/load(d/'case.json')['name']
            with np.load(p/'trace.npz') as z:
                data.append([z[k] for k in ('command','requested','plant','mit')])
        require(all(np.array_equal(w,z) for w,z in zip(*data)),'different physical action')
    require(not any(int(p['shifted']) for p in pairs),'arrival times')
    require(all(v['strict']=='1' and float(v['xyz'])<=.05 and float(v['speed_full_mm_s'])<=10 for v in acks+restarts),'substep')
    require(all(float(v['mm_full'])<=80 and float(v['deg_full'])<=5 for v in acks),'pose')
    require(sum(int(r['strict']) for r in rows)==(4 if extra else 64),'denominator')
    require(sum(int(r['review']) for r in rows)==(4 if extra else 16),'review')
    require(sum(int(r['acks']) for r in rows)==len(acks)==(50 if extra else 970),'receipt')
    require(sum(int(r['resume']) for r in rows)==len(restarts)==(4 if extra else 72),'resume')
    for r in rows:
        if r['trigger']:
            require(r['mixed_exposed_frames']==(r['exposed_frames'] if extra else '0'),'excitation')
    print(folder.name,len(rows),len(acks),len(restarts),'OK')


root=Path(sys.argv[1])
independent(root,False)
independent(root/'横穿压力',True)
