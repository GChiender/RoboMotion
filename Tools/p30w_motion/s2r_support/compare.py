"""Fit on C only and validate against a different historical recording."""
from pathlib import Path
from .plant import FIT,BASE,ERRORS,AXES,PROBES,save,real,audit,require,load,sha,select,CANDIDATES
from .feedback import pairs,FIELDS
import sys,json
import numpy as np

def timing(r):return tuple(int(2*float(r[n])) for n in ['joint','imu'])

def freeze(root):
    f=root/'标定/试验.csv'
    a=real.load_rows(f)
    index={(r['clip'],timing(r)):r for r in a}
    require(len(index)==len(a)==len(FIT)*len(CANDIDATES),'incomplete')
    panel=[]
    stats=[]
    for key in CANDIDATES:
        y=[]
        for c in FIT:
            z=index[c,key]
            ref=index[c,BASE]
            require(z['command']==ref['command'] and z['t0']==ref['t0'] and int(z['mask'])==0,'comparable')
            y.append([float(z[k])/float(ref[k]) for k in ERRORS])
        peak=max(float(index[c,key]['peak_deg']) for c in FIT)
        values=np.mean(y,axis=0)
        panel.append((key,values,peak))
        stats.append(dict(joint=key[0]/2,imu=key[1]/2,peak=peak,score=float(values.mean()),**dict(zip(ERRORS,values))))
    winner=select(panel)
    alt=min((entry for entry in panel if entry[0]!=BASE and entry[2]<=15),key=lambda r:(float(r[1].mean()),r[0]))[0]
    return dict(code=audit(),logic=sha(Path(__file__)),fit=sha(f),winner=list(winner),challenger=list(alt),scores=stats)

def delta_table(root,folder):
    rows=real.load_rows(root/'迁移/试验.csv');keys=load(root/'冻结.json')
    require(len(rows)==2 and list(timing(rows[1]))==keys['challenger'] and timing(rows[0])==BASE,'candidate')
    axes=real.load_rows(root/'迁移/逐轴.csv')
    obs=[dict(axis=k,unit='rad' if i<12 else 'rad/s',baseline=float(axes[i]['rmse']),
              changed=float(axes[i+16]['rmse']),difference=float(axes[i+16]['rmse'])-float(axes[i]['rmse'])) for i,k in enumerate(AXES)]
    require([r['axis'] for r in axes]==list(AXES)*2,'joint order')
    save(folder,'D轴差',obs)
    gases=[dict(field=k,baseline=float(rows[0][k]),changed=float(rows[1][k]),ratio=float(rows[1][k])/float(rows[0][k])) for k in ERRORS]
    save(folder,'D整体',gases)
    return dict(improved=sum(x['difference']<0 for x in obs),worse=sum(x['difference']>0 for x in obs),
        accepted=keys['winner']!=list(BASE) and all(x['ratio']<=1 for x in gases) and
            all(x['difference']<=0 for x in obs) and float(rows[1]['peak_deg'])<=15)

def effects(root,folder):
    rows=real.load_rows(root/'信号/试验.csv')
    require(len(rows)==192,'incomplete panel')
    results=[];edges=[];ranges=[]
    for c in PROBES:
        x={int(r['mask']):r for r in rows if r['clip']==c}
        require(len(x)==64 and all(len({r[k] for r in x.values()})==1 for k in
            ('clock','command','t0','cutoff_ns','steps','updates')),'unpaired')
        peak=np.array([float(x[i]['peak_deg']) for i in range(64)])
        risk=peak>15
        early=np.array([float(x[i]['prefix_peak_deg']) for i in range(64)])
        require(np.array_equal(risk,[bool(x[i]['first_s']) for i in range(64)]),'threshold')
        ranges.append(dict(clip=c,exceeds=int(risk.sum()),stable=int((~risk).sum()),
            simulated_peak=peak[0],all_logged_peak=peak[-1],all_first_s=x[63]['first_s'],updates=x[63]['updates'],
            matches=x[63]['matches'],first_four_tenths=float(np.max(early))))
        for i,k in enumerate(FIELDS):
            left,right=np.array(pairs(i)).T
            for j,l in zip(left,right):
                edges.append(dict(clip=c,field=k,without=j,with_input=l,from_peak=peak[j],to_peak=peak[l],
                     from_flag=int(risk[j]),to_flag=int(risk[l]),change_deg=peak[l]-peak[j],
                     early_change=early[l]-early[j],other=x[j]['logged']))
            results.append(dict(clip=c,field=k,pairs=len(left),new=int(sum(~risk[left]&risk[right])),
                avoided=int(sum(risk[left]&~risk[right])),both=int(sum(risk[left]&risk[right])),
                neither=int(sum(~risk[left]&~risk[right])),median_change=float(np.median(peak[right]-peak[left])),
                early_change=float(np.median(early[right]-early[left])),only_one=peak[1<<i],
                only_simulated=peak[63^(1<<i)]))
    save(folder,'各段',ranges)
    save(folder,'相同条件',edges)
    save(folder,'信号差',results)
    return ranges

if __name__=='__main__':
    mode=sys.argv[1];root=Path(sys.argv[2]);d=freeze(root)
    if mode=='freeze':
        with (root/'冻结.json').open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2)
        print(d['winner'],d['challenger'],[round(o['score'],4) for o in d['scores']])
    elif mode=='check':
        require(d==load(root/'冻结.json'),'changed')
        folder=root/'对比'
        folder.mkdir()
        save(folder,'五段',d['scores'])
        print(delta_table(root,folder))
        print(effects(root,folder))
    else:raise ValueError('unknown')
