"""Exploratory, split-by-capture delay transfer. Only two lateral clips select a candidate."""
import numpy as np
from .recording import NAMES
FIT=NAMES[:2]
GRID=(0,1,2,3,4,5,5.5,6)

def pick(items):
    board={(r['clip'],r['lag']):r for r in items}
    if len(board)!=len(items) or set(board)!={(k,d) for k in FIT for d in GRID}:raise ValueError('fit set')
    for k in FIT:
        sizes={board[k,d]['events'] for d in GRID}
        if len(sizes)!=1 or min(sizes)<1:raise ValueError('event mismatch')
    if not all(np.isfinite(r['cost']) and r['cost']>=0 for r in items):raise ValueError('invalid cost')
    return min(GRID,key=lambda lag:(sum(board[k,lag]['cost'] for k in FIT),lag))

from .recording import lat,MS,require,records,extract,order,steps,real,sha
from .plant import predict,replay,held,sample,STEP,WHEELS
from .steps import detect,compare
from .metrics import output
from s2r_station.drive_stream import ref
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from pathlib import Path
import sys,json

def group(key,events,lag):
    observed=[e for e in events if e['real_ms'] is not None]
    paired=[e for e in observed if e['error'] is not None]
    errors=[abs(e['error']) for e in paired]
    return dict(clip=key,lag=lag,events=len(events),observed=len(observed),paired=len(paired),
                null_hits=sum(e['null'] for e in events),missed=len(observed)-len(paired),
                extra=sum(e['real_ms'] is None and e['sim_ms'] is not None for e in events),
                cost=(sum(errors)+16*(len(observed)-len(paired)))/len(observed),
                mae=mean(errors) if errors else None,
                within=sum(e['screen']=='within' for e in paired),
                rmse=(sum(e['sq'] for e in events)/sum(e['n'] for e in events))**.5)

def test_tapes(key,seg,r,a,perm,grid,z,state):
    mt=r['raw_target_send_ns']
    jt=r['send_ns']
    tape=r['raw_target'][:,perm,:6]
    groups=defaultdict(list)
    for k,j in seg:groups[k].append(j)
    out=[]
    for k,axes in groups.items():
        t0=mt[k]
        i=(t0-16*MS-a['t'][0])//STEP
        clock=a['t'][0]+(i+np.arange(72))*STEP
        j0,j1=jt.searchsorted([t0-14*MS,t0+19*MS])
        t=jt[j0:j1]
        post=(t>=t0)&(t<t0+16*MS)
        last=t.searchsorted(t0)-1
        sl=slice(k-18,k+13)
        require(mt[sl][0]<clock[0]-6*MS and mt[sl][-1]>clock[-1] and np.diff(mt[sl]).max()<=4*MS,'local coverage')
        for lag in grid:
            delay=np.repeat([4*MS,0,int(lag*MS)],[4,8,4]).astype(np.int64)
            controls=held(mt[sl],tape[sl],clock,delay)
            x,_=replay(state['world'],state[i],controls)
            np.testing.assert_array_equal(x[0],z['history'][i])
            v=sample(clock,x[:,38:],t,STEP)
            for j in axes:
                sign=np.sign(tape[k,j+12,1]-tape[k-1,j+12,1])
                full=r['dq'][:,perm[12+j]]
                obs=full[j0:j1]
                y=v[:,j]
                h=detect(t,obs,t0,sign)
                neg=slice(j0-4,j1)
                null=detect(jt[neg],full[neg],t0-10*MS,sign,10)
                p=detect(t,y,t0,sign)
                pair=compare(h,p)
                err=(y[post]-y[last])-(obs[post]-obs[last])
                out.append(dict(clip=key,event_ns=int(t0),axis=WHEELS[j],lag=lag,real_ms=h and h[1],sim_ms=p and p[1],
                       error=pair and pair[0],screen=pair[3] if pair else 'missing',null=int(null is not None),
                       sq=float(err.dot(err)),n=len(err)))
    print(key,len(seg),grid,flush=True)
    return out

def branch(key,r,a,perm,segments,grid):
    mt=r['raw_target_send_ns']
    picks={(mt[k]-16*MS-a['t'][0])//STEP for _,seg in segments for k,j in seg}
    z,state,previous=predict(key,r,a,picks)
    rows=[]
    for name,events in segments:rows.extend(test_tapes(name,events,r,a,perm,grid,z,state))
    return rows,dict(key=key,state=real.fingerprint(z['history']),mit=real.fingerprint(z['mit']),
        previous=previous,cmd=real.fingerprint(r['cmd_t'],r['cmd']),start=int(a['t'][0]))

def c(job):
    case,grid=job
    k,_,_,r,a,p,_,events=case
    return branch(k,r,a,p,[(k,events)],grid)

def d(grid):
    r,a,_=ref.source('D12')
    p=order(r['joint_names'],a['names'])
    mt=r['raw_target_send_ns']
    segments=[]
    for row in real.load_rows(lat.INDEX/'脉冲.csv'):
        if row['clip']!='D' or int(row['pulse']) not in (7,8,9,10):continue
        on,off=int(row['start_ns']),int(row['stop_ns'])
        for name,gap in [('send_ns',4),('raw_imu_send_ns',10),('cmd_t',50)]:
            lat.span(r[name],on-50*MS,off+50*MS,gap*MS)
        ix=lat.span(mt,on-50*MS,off+50*MS,4*MS)
        m=r['raw_target'][ix]
        require(lat.jumps(m)==0,'D packet counter')
        edges=steps(mt[ix],m[:,p[-4:],:6],on,off)
        segments.append(('D'+row['pulse'],[(int(ix[k]),j) for k,j in edges]))
    return branch('D1',r,a,p,segments,grid)

def reduced(done):
    values=defaultdict(list)
    for part,proof in done:
        for row in part:values[row['clip'],row['lag']].append(row)
    return [group(k,g,lag) for (k,lag),g in values.items()]

def main(dest,n):
    dest.mkdir(parents=True,exist_ok=False)
    jobs,source=records()
    with ProcessPoolExecutor(n) as pool:
        fit=list(pool.map(c,[(extract(*job),GRID) for job in jobs[:2]]))
        scores=reduced(fit)
        output(dest,'标定',scores)
        winner=pick(scores)
        locked=dict(arms=GRID,fit=FIT,choice=winner,fit_sha=sha(dest/'标定.csv'),scope='historical')
        lock=dest/'冻结.json'
        with lock.open('x') as fp:print(json.dumps(locked,ensure_ascii=False,indent=2),file=fp)
        print('frozen',winner,flush=True)
        options=tuple(sorted({0,winner}))
        future=pool.submit(d,options)
        test=list(pool.map(c,[(extract(*job),options) for job in jobs[2:]]))+[future.result()]
    require(locked['fit_sha']==sha(dest/'标定.csv') and json.loads(lock.read_text())['choice']==winner,'fit changed')
    output(dest,'对照',reduced(test))
    output(dest,'预测',[b for _,b in fit+test])
    output(dest,'逐次',[row for x,_ in fit+test for row in x])

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
