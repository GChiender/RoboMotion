"""Descriptive stratification after scoring. Existing thresholds; no model selection."""
from s2r_drift.torque_run import *
from s2r_contact.history import classify

def run(inputs,out):
    cases=defaultdict(list)
    for stage in ['开发','复验']:
        for row in read(out/stage/'轨迹.csv'):
            file=out/stage/row['file']
            require(sha(file)==row['sha256'],'input changed')
            with np.load(file)as z:
                e=z['sim'][:,0,1,38:42]-z['truth'][:,0,12:,1]
                replay=z['replay'][:,0,1,38:42]-z['truth'][:,0,12:,1]
                p=body.load(inputs,row['segment'])
                for i,t in enumerate(z['proxy_ns']):
                    if t<0:continue
                    k=p['t'].searchsorted(t)
                    require(t==p['t'][k],'match')
                    speed=p['state'][k,[3,11,7,15],1]
                    np.testing.assert_array_equal(speed,z['truth'][i,0,12:,1])
                    for j,h in enumerate([0,2,1,3]):
                        g,b,c=[p[a][k,h] for a in ('gap','balance','command')]
                        m=int(classify(g,b,c))
                        require(m==z['support'][i,j],'proxy')
                        slot='bottom' if g<=.0005 else 'raised' if g>=.015 else 'between'
                        force='high' if min(b,c)>=85 else 'low' if max(b,c)<85 else 'split'
                        cases[row['source'],m,slot,force].append([e[i,j],replay[i,j],z['normal'][i,0,j]])
    records=[]
    for (n,m,slot,force),items in cases.items():
        v,q,a=np.array(items).T
        records.append(dict(group=n,level=m,gap=slot,force=force,count=len(v),rmse=RMS(v),
            replay=RMS(q),sse=sum(v*v),unloaded_sim=sum(a<1),high_sim=sum(a>=85),mean_N=a.mean()))
    csv_out(out/'代理拆解.csv',records)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
