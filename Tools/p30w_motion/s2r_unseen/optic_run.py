"""Joint measurement support, lag sensitivity, and free simulation comparison."""
import csv,sys,json
from collections import Counter
from pathlib import Path
import numpy as np
from .optic_data import read,require,sha,prior
from .optic_math import geodesic,estimate,supported,GRID

def table(path,rows):
    with path.open('x',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k:('' if isinstance(v,float) and not np.isfinite(v) else v) for k,v in r.items()})

def timing(out,good):
    rows=[]
    obs=np.array([r['obs'] for r in good])
    ref=np.array([r['raw'] for r in good])
    dist={k:geodesic(obs,np.array([r[k] for r in good])) for k in ('raw','smooth','linear')}
    for i,axis in enumerate('xyz'):dist[axis]=abs(obs[:,None,i]-ref[:,:,i])
    for i,r in enumerate(good):
        for k in ('raw','linear','smooth'):r[k+'_deg']=float(dist[k][i,31])
    for group in list(prior.EVENTS)+['C184','C','Cearly','Clate','D2first','D2last']:
        ev=np.array([r['event'] for r in good])
        cases={'C':['C'+str(i) for i in range(1,8)],'Cearly':['C1','C2','C3','C4'],'Clate':['C5','C6','C7']}
        included=cases.get(group,['D2' if group.startswith('D2') else group])
        ix=np.isin(ev,included)
        times=np.array([r['pair_ns'] for r in good])
        if group.startswith('D2') and group!='D2':
            mid=int(min(times[ix]))+(int(max(times[ix]))-int(min(times[ix])))//2
            ix&=(times<mid if group=='D2first' else times>=mid)
        origin={k:min(times[ev==k]) for k in included}
        for side in ['pair','video0','video2','rich']:
            j=ix.copy()
            if side=='rich':j&=np.array([r['pair_pts']>=80 for r in good])
            elif side!='pair':j&=np.array([r['cam']==side for r in good])
            if not np.any(j):continue
            keys=np.array([e+'_'+str((t-origin[e])//1_000_000_000) for e,t in zip(ev[j],times[j])])
            methods=[('raw','cauchy')]
            if side=='pair':methods+=[('raw','huber'),('raw','square')]+[(k,'cauchy') for k in ('x','y','z','linear','smooth')]
            for clock,loss in methods:
                stats=estimate(dist[clock][j],keys,loss)
                rows.append(dict(group=group,side=side,model=clock,loss=loss,n=int(sum(j)),**stats))
    table(out/'相位.csv',rows)
    return [r for r in rows if r['side']=='pair' and r['model']=='raw' and r['loss']=='cauchy']

def measure(out,good,archive):
    report=[];sweep=[]
    for group in ('C184','D1','D2'):
        source='C184' if group=='C184' else 'D12'
        sub=[r for r in good if r['event']==group]
        a,b=[np.array([r[k]+11000000 for r in sub]) for k in ('start','end')]
        args=[archive[source+'_'+k] for k in ('it','iq','t','q')]
        real=supported(*args[:2],a,b,10000000)
        sim=supported(*args[2:],a,b,20000000)
        obs=np.array([r['obs'] for r in sub])
        gyro=np.array([r['raw'][31] for r in sub])
        grid=(GRID-11)*1_000_000
        aa=(a[:,None]+grid).ravel();bb=(b[:,None]+grid).ravel()
        rr=supported(*args[:2],aa,bb,10000000).reshape(len(a),-1,3)
        ss=supported(*args[2:],aa,bb,20000000).reshape(len(a),-1,3)
        support=np.isfinite(rr+ss).all(axis=(1,2)).reshape(-1,2).all(axis=1).repeat(2)
        np.testing.assert_allclose(rr[support,31],real[support],atol=1e-10,rtol=0)
        np.testing.assert_allclose(ss[support,31],sim[support],atol=1e-10,rtol=0)
        im,sm=[np.sqrt(np.mean(geodesic(obs[support],x[support])**2,axis=0)) for x in (rr,ss)]
        for delta,x,y in zip(GRID,im,sm):
            sweep.append(dict(event=group,intervals=int(support.sum()),offset_ms=delta,image_imu=x,image_sim=y,gap=y-x))
        ok=np.isfinite(real+sim).all(axis=1)
        both=ok.reshape(-1,2).all(axis=1).repeat(2)
        for r,on in zip(sub,both):r['support']=int(on)
        for mode,u,v in [('image_imu',obs,real),('image_sim',obs,sim),('image_gyro',obs,gyro),
                         ('imu_sim',real,sim),('imu_gyro',real,gyro)]:
            dif=geodesic(u[both],v[both])[:,0]
            for row,d in zip((r for r in sub if r['support']),dif):row[mode]=float(d)
            for side in ('video0','video2','pair'):
                ix=np.array([(side=='pair' or r['cam']==side) for r in sub if r['support']])
                d=dif[ix]
                dz=(u[both]-v[both])[ix,2]
                report.append(dict(event=group,arm=mode,side=side,intervals=len(d),excluded=int((~both).sum())//(1 if side=='pair' else 2),
                    rmse=float(np.sqrt(np.mean(d*d))),p95=float(np.percentile(d,95)),z_rmse=float(np.sqrt(np.mean(dz**2))),
                    z_bias=float(np.mean(dz)),z_max_abs=float(np.max(abs(dz)))))
    table(out/'同窗.csv',report)
    table(out/'扫描.csv',sweep)
    return [x for x in report if x['side']=='pair']

def main(out,path):
    out.mkdir()
    full,meta=read()
    good=[r for r in full if r['status']=='ok']
    require(len(full)==1531 and len(good)==1500,'inventory')
    for i in range(0,len(good),2):
        a,b=good[i:i+2]
        require(a['cam']=='video0' and b['cam']=='video2' and (a['event'],a['seq'])==(b['event'],b['seq']),'order')
        a['pair_pts']=b['pair_pts']=min(a['points'],b['points'])
    meta['status']=dict(Counter(r['status'] for r in full))
    meta['substep_max_deg']=max(r['numeric'] for r in good)
    meta['phase']=timing(out,good)
    with np.load(path) as z:meta['comparison']=measure(out,good,z)
    fields='event cam seq status start end wait points sha previous pair_ns pair_pts raw_deg linear_deg smooth_deg numeric support image_imu image_sim image_gyro imu_sim imu_gyro'.split()
    table(out/'逐帧.csv',[{k:r.get(k) for k in fields} for r in full])
    meta['files']={p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    meta['code']={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('optic*.py'))}
    meta['new_blind_trial']=False
    with (out/'摘要.json').open('x') as f:
        json.dump(meta,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(len(full),len(good),meta['status'],meta['substep_max_deg'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
