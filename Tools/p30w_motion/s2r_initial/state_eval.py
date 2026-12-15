"""Evaluate predeclared episodes and horizons. Replay nominal autonomous controls separately."""
from pathlib import Path
import sys,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .state_score import (MS,source,forecast,compare,p,REF,CAND,prefix,signed,measure,csv_out,sha,write,require,load)
from .state import window
PRIMARY=2000
PREFIX=(800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000)


def variants(best):
    return dict(free=None,bare=(REF,False),memory=(REF,True),vertical=(('z',0.,1.),True),
                spatial=(('xyz',0.,1.),True),tuned=(tuple(best),True))


def ranges(t,i,edge,next_time):
    out={}
    for n in (20,40,100,200,500,1000,2000,3000):
        out[str(n)]=(1,len(window(t,i,n)))
    end=int(edge[1])
    last=t.searchsorted(end-1000*MS)-i-1
    release=t.searchsorted(end)-i
    bound=t.searchsorted(min(int(next_time),end+1500*MS))-i-1
    require(150<=last<release<=bound,'short')
    return dict(out,long=(1,last),motion=(1,release-1),release=(release,bound),all=(1,len(t)-1-i))


def admission(contract,n):
    require(n in p.TRAIN+p.TEST and set(contract.get('train',()))==set(p.TRAIN)
            and set(contract.get('regression',()))==set(p.TEST),'wrong population')


def metrics(base,raw,i,sim,mit):
    n=len(sim)
    tt=base['board'][i+1:i+n]
    pos=raw['target_board_ns'].searchsorted(tt,'right')-1
    cmd=raw['target'][pos][:,base['order'].argsort(),:6]
    require(len(mit)==2*(n-1) and (tt-raw['target_board_ns'][pos]).max()<=4*MS,'command clock')
    e=mit[1::2]-cmd
    return compare(base,i,sim),e[:,:12,0],e[:,12:,1]


def score(measures,sl):
    d,u,v=measures
    first,last=sl
    require(1<=first<=last<=len(u),'slice')
    left=first-1
    m,axes=measure(tuple(a[left:last+1] for a in d),last-left)
    m['mit_leg']=float(np.mean(u[left:last]**2)**.5)
    m['mit_wheel']=float(np.mean(v[left:last]**2)**.5)
    return m,axes


def evaluate(job):
    inputs,n,path,best,freeze=job
    raw,b=source(inputs,n)
    stamps=b['board']
    rows=[];axis=[];seeds=[];files=[]
    for j,edge in enumerate(b['edges']):
        tag=signed(n,j)
        next_time=b['edges'][j+1][0] if j+1<len(b['edges']) else stamps[-1]+1
        for age in (PREFIX if n.startswith('D') else (1000,2000,3000)):
            i,est,clocks=prefix(inputs,n,j,age)
            windows=ranges(stamps,i,edge,next_time)
            until=len(stamps) if age==PRIMARY else i+1+windows['long'][1]
            seeds.append(dict(tag=tag,age=age,t=est['t'],quiet=est['quiet'],clocks=clocks,
                          velocity=est['velocity'].tolist(),guard=est['times'].tolist()))
            for key,item in variants(best).items():
                if age!=PRIMARY and key not in ('free','memory','tuned'):continue
                if item is None:
                    sim=b['sim'][i:until]
                    mit=b['sim_mit'][2*i:2*(until-1)]
                    xyz=None
                    info={}
                else:
                    spec,memory=item
                    sim,mit,xyz,info=forecast(inputs,n,j,age,spec,(until-i-1)*20,memory)
                require(len(sim)==until-i,'shape')
                diff=metrics(b,raw,i,sim,mit)
                extra=dict(cohort='development' if n in p.TRAIN else 'historical',source=n,segment=tag,
                           age=age,model=key,at_ns=est['t'],offset_ms=(est['t']-edge[0])/MS)
                if age==PRIMARY:
                    file=path/f'{tag}_{key}.npz'
                    data=dict(board=stamps[i:],sim=sim,sim_mit=mit,axis_names=b['axis_names'],
                              imu=b['imu'][i:],actual=b['actual'][i:],order=b['order'],edges=b['edges'])
                    if item is not None:
                        data.update(speed=xyz,seed_mit=est['mit'],seed_u=est['times'],seed_state=est['state'],
                             driver=info['observations'],offset_ms=info['offset_ms'],height=info['start_h'])
                    with file.open('xb') as f:np.savez_compressed(f,**data)
                    files.append(dict(file=file.name,sha256=sha(file),at=est['t'],tag=tag,model=key,
                                 freeze=freeze,input_proof=b['proof']))
                for hz,win in windows.items():
                    if age!=PRIMARY and hz in ('motion','release','all'):continue
                    a,vec=score(diff,win)
                    row=dict(**extra,horizon=hz,start_ns=stamps[i+win[0]],through_ns=stamps[i+win[1]])
                    rows.append(dict(**row,**a))
                    if age==PRIMARY:
                        for name,x,lim in zip(raw['joint_names'],vec,p.LIMIT,strict=True):
                            axis.append(dict(**row,joint=name,rmse=x,limit=lim,passed=int(x<=lim)))
        print(tag,len(rows),len(files),flush=True)
    return rows,axis,seeds,files


def run(inputs,base):
    train=base/'开发'
    f=train/'freeze.json'; doc=load(f)
    require(all(sha(train/k)==v for k,v in doc['proof'].items()),'frozen')
    x=load(train/'design.json')
    require(all(sha(Path(__file__).with_name(k))==v for k,v in x['code'].items()),'code')
    winner=tuple(doc['winner']['spec'])
    require(winner in CAND,'outside candidate')
    out=base/'复验'
    out.mkdir()
    write(out/'design.json',dict(ages=PREFIX,primary=PRIMARY,sources=p.TRAIN+p.TEST,models=variants(winner),
        training=sha(f),script=sha(Path(__file__))))
    tasks=[]
    for n in p.TRAIN+p.TEST:
        admission(x,n)
        tasks.append((inputs,n,out,winner,sha(f)))
    with ProcessPoolExecutor(max_workers=5) as pool:
        all_rows=list(pool.map(evaluate,tasks))
    for k,label in enumerate(['轨迹.csv','逐轴.csv','初态.json','原始索引.json']):
        records=[v for a in all_rows for v in a[k]]
        (csv_out if k<2 else write)(out/label,records)
        print(label,len(records))


if __name__=='__main__':
    *inputs,base=map(Path,sys.argv[1:])
    run(tuple(inputs),base)
