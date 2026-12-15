"""Post hoc profile of timing ambiguity. No parameter selection."""
from .latency_run import (Path,sys,models,prepare,load,dyn,np,sha,write,require,table,
                           analyze,SWITCHES,latency,ProcessPoolExecutor,WORK)

def job(q):
    folder,scene,lead,scope,subset=q
    w=load(folder,scene)
    bot,primary=models()['common5']
    args=prepare(w,lead)
    times=w['target_send_ns']
    begin=times.searchsorted(args[0]-12_000_000,'right')-1
    end=times.searchsorted(args[1],'right')
    require(begin>=0 and times[end-1]==args[3][-1],'expanded prehistory')
    args=(*args[:3],times[begin:end],w['target'][begin:end,:,:6])
    heading=f'pre{lead}_common5_'
    with np.load(folder/(scene+'_long.npz'))as f:ref={k:f[heading+k]for k in ('t_ns','q','dq')}
    output=[]
    for lag in subset:
        par={n:dict(v,delay_ms=lag)if scope=='all' or n.endswith('_calf_joint')else v
                for n,v in primary.items()}
        sim=dyn.simulate(bot,*args,parameters=par)
        if lag==5:
            for k,v in ref.items():np.testing.assert_array_equal(sim[k],v)
        obs=analyze(w,sim)
        for name,p in obs.items():
            r,s=p['real'],p['sim']
            result=latency.pair(r,s)
            output.append(dict(scene=scene,initial=lead,scope=scope,ms=lag,joint=name,
                observed_ms=r.get('delay_ms'),simulated_ms=s.get('delay_ms'),status=s['status'],
                comparable=int(result is not None),inside=int(bool(result and result[3])),
                same_sample=int(bool(result and result[0]==0)),low=result[1] if result else None,
                high=result[2]if result else None))
    return output

def run(folder,out):
    grid=[i*.5 for i in range(25)]
    jobs=[(folder,s,h,kind,grid[i:i+5])for s in SWITCHES[1:]for h in (1000,2000)
          for kind in ('all','calf')for i in range(0,len(grid),5)]
    with ProcessPoolExecutor(5)as pool:
        data=[v for group in pool.map(job,jobs)for v in group]
    require(len(data)==3200,'coverage')
    table(out/'延迟网格.csv',data)
    rows=[]
    for kind in ('all','calf'):
        for name in dyn.JOINTS:
            cells=[a for a in data if a['joint']==name and a['scope']==kind]
            r=dict(scope=kind,joint=name)
            for k in ['same_sample','inside']:
                choices=[str(lag)for lag in grid if sum(z[k] for z in cells if z['ms']==lag)==4]
                r[k]=' '.join(choices)
            rows.append(r)
            if r['inside']:print(r,flush=True)
    table(out/'重合区间.csv',rows)
    write(out/'网格依据.json',dict(code=sha(Path(__file__)),plan=sha(WORK/'sensitivity.md')))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
