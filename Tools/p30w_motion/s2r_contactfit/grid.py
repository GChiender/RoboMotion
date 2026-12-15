"""Local sensitivity search with both directions held together, grouped by known D1/D2."""
from itertools import product
from .settle import (np,sys,Path,ProcessPoolExecutor,p,require,m,read,csv_out,b,prev,per_window,
                     hazard,rms,DT,world)
BASE='1000-590-3000-sr9'


def select(rows,test):
    require(test in ('D1','D2') and rows,'holdout')
    rank=[]
    for param in sorted(set(r['param'] for r in rows)):
        part=[r for r in rows if r['param']==param]
        require(sorted((r['batch'],int(r['event'])) for r in part)==[('D1',1),('D1',2),('D2',3),('D2',4)],
                'unpaired')
        values=[float(r['score']) for r in part if r['batch']!=test]
        require(np.isfinite(values).all(),'scores')
        rank.append((sum(values)/2,param!=BASE,param))
    return min(rank)[-1]


def score(q):
    gyro=rms(np.array([q['gyro_'+x] for x in 'xyz']))
    return (q['yaw_rmse']+q['tilt_rmse']+q['leg_rmse']/.02+q['wheel_rmse']/.15+gyro/.05)/5


def job(args):
    inputs,o,out,wheel,arm=args
    target=out/'邻域'
    eng=world()
    p.alter(eng.world.model,(wheel,0.,0.,0.,arm))
    save={};scores=[]
    for batch in ('D1','D2'):
        raw,*_=p.read(inputs,batch)
        frames=read(o/'视觉/转向约束01'/batch/'逐侧.csv')
        with np.load(out/'分支'/(batch+'.npz')) as z:z=dict(z)
        names=list(z['axis_names'])
        order=np.array([list(raw['joint_names']).index(s) for s in names])
        for ref in read(out/'分支/收尾.csv'):
            if ref['batch']!=batch or ref['method']!='predict':continue
            e=int(ref['event']);key='e%d_'%e
            t=z[key+'time'];x=z[key+'truth'];imu=z[key+'imu']
            at=int(t[0]);prefix=b.prefix(raw,at)
            pair=[r for r in frames if r['phase']=='tail' and int(r['event'])==e]
            real=np.array([float(r['imu']) for r in pair])
            visual=np.array([float(r['angle']) for r in pair])
            for bias,mode in product([-.003,-.0015,0.],['sr9','all5','calf5']):
                delay=eng.delay[:,0].copy()
                if mode=='all5':delay[:]=10
                if mode=='calf5':delay[8:12]=10
                param='%d-%d-%d-%s'%(round(wheel*1000),round(arm*1000),round(-bias*1e6),mode)
                v,u,n,clip,init=b.forecast(eng.world,prefix,at,order,names,bias,delay,40*(len(t)-1))
                if param==BASE:require(np.array_equal(v,z[key+'predict']),'reference')
                save[key+param]=v
                windows=[];axes=[]
                per_window({},t,x,imu,v,windows,axes,names)
                turns=prev.monitor(t,v,pair)
                short=windows[0]
                scores.append(dict(batch=batch,event=e,param=param,wheel=wheel,hip=arm,height_mm=1000*bias,
                    delay=mode,score=score(short),long_score=score(windows[1]) if len(windows)>1 else None,
                    turn=turns.mean(),imu_mae=np.mean(abs(real-turns)),vis_mae=np.mean(abs(visual-turns)),
                    **{k:f for k,f in short.items() if k!='ms'},**hazard(v,clip)))
    with (target/('%d-%d.npz'%(round(wheel*1000),round(arm*1000)))).open('xb') as f:
        np.savez_compressed(f,**save)
    return scores


def main(inputs,o,out):
    dest=out/'邻域';dest.mkdir()
    with ProcessPoolExecutor(9) as pool:
        rows=sum(pool.map(job,[(inputs,o,out,d,h) for d,h in product([.85,1.,1.15],[.54,.59,.64])]),[])
    require(len(rows)==324,'count')
    csv_out(dest/'试算.csv',rows)
    report=[]
    for test in ['D1','D2']:
        opt=select(rows,test)
        for tag,par in [('base',BASE),('calibrated',opt)]:
            for r in rows:
                if r['batch']==test and r['param']==par:report.append(dict(method=tag,**r))
    csv_out(dest/'互验.csv',report)

if __name__=='__main__':main(tuple(map(Path,sys.argv[1:-2])),*map(Path,sys.argv[-2:]))
