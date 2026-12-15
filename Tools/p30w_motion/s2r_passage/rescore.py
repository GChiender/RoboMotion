"""Reconcile parameters, board edge timing and per-camera tails against untouched sources."""
from pathlib import Path
import sys,numpy as np
from .resistance import SETS,GRID,P,save,sha,require,load,rotation
from s2r_detour.score import read


def recompute(root,out):
    board=read(P/'板时.csv');frames=read(P/'逐侧.csv')
    edges=[];pair=[];report=[];candidates=[]
    frozen=load(root/'冻结.json')
    require(frozen['dev']==sha(root/'开发/比较.csv'),'development change')
    chosen=frozen['slot']
    for stage,keys in SETS.items():
        p=root/stage
        records=read(p/'记录.csv')
        metrics=read(p/'比较.csv')
        require(len(records)==30 and set((i['series'],int(i['slot'])) for i in records)==
            set((k,j) for k in keys for j in range(10)),'coverage')
        for key in keys:
            with np.load(P/(key+'.npz')) as r:t=r['board'];state=r['states'];mit=r['mit']
            events=[v for v in board if v['phase']=='exit' and v['event'].startswith(key)]
            for r in [row for row in records if row['series']==key]:
                slot=int(r['slot'])
                path=p/f'{key}_{slot}.npz'
                require(sha(path)==r['trace'] and r['valid']=='True','trajectory integrity')
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['board'],t)
                    if slot==0:
                        np.testing.assert_array_equal(z['states'],state)
                        np.testing.assert_array_equal(z['mit'],mit)
                    q=z['states'][:,[4,5,6,3]];u=z['mit'][:,-4:]
                    # Two firing slots per 20 ms interval at +1.5 and +11.5 ms.
                    require(u.shape==(2*len(t),4,6),'target grid')
                    switch=np.flatnonzero(((u[1:,:,4]==5)&(u[:-1,:,4]==3)&(u[1:,:,1]==0)).all(axis=1))+1
                    for index,e in zip(switch,events,strict=True):
                        ref=int(e['anchor']);zero=int(e['se2_ns'])
                        stamp=t[index//2]+(1_500_000 if index%2==0 else 11_500_000)
                        delta=(stamp-ref)/1e6
                        edges.append(dict(stage=stage,slot=slot,series=key,event=e['event'],zero_ns=zero,
                          real_ns=ref,sim_ns=stamp,real_ms=(ref-zero)/1e6,sim_ms=(stamp-zero)/1e6,
                          difference_ms=delta,within4=int(abs(delta)<=4),status=e['status']))
                        if slot not in (0,chosen):continue
                        for x in frames:
                            if x['event']!=e['event'] or x['phase']!='long' or x['status']!='ok' or not x['sim'] or not x['optic']:continue
                            v=rotation(t,q,int(x['a']),int(x['b']))
                            require(slot!=0 or abs(float(x['sim'])-v)<1e-10,'original exposure')
                            pair.append(dict(stage=stage,series=key,slot=slot,event=x['event'],camera=x['camera'],
                                a=x['a'],b=x['b'],optic_deg=x['optic'],sim_deg=v,error_deg=v-float(x['optic'])))
        by={(r['series'],r['period'],int(r['slot'])):r for r in metrics}
        for (key,period,slot),ref in by.items():
            if slot:continue
            alt=by[key,period,chosen]
            compare=dict(stage=stage,series=key,period=period,slot=chosen,truth=ref['real_deg'])
            for col in ('pred_deg','error_deg','path_rmse_deg','leg_max','wheel_max','gyro_max'):
                compare[col+'_base']=ref[col];compare[col+'_fit']=alt[col]
                compare[col+'_delta']=abs(float(alt[col]))-abs(float(ref[col]))
            report.append(compare)
        for slot in range(10):
            avg=lambda col,items:sum(abs(float(x[col])) for x in items)/len(items)
            rows=[v for v in metrics if int(v['slot'])==slot]
            low=[v for v in rows if v['period'].startswith('C') and v['period'].endswith('long')]
            early=[v for v in rows if v['period'].endswith('exit')]
            path=[v for v in rows if v['period']=='drive']
            candidates.append(dict(stage=stage,slot=slot,picked=int(slot==chosen),mean_long_C=avg('error_deg',low),
                mean_first_half=avg('error_deg',early),mean_path=avg('path_rmse_deg',path)))
    require(min((r['mean_long_C'],r['slot']) for r in candidates if r['stage']=='开发')[1]==chosen,'selection')
    for e in set(v['event'] for v in edges):
        lines=[v for v in edges if v['event']==e]
        require(len(lines)==10 and len({v['sim_ns'] for v in lines})==1,'timing')
    require(len(edges)==80 and len(report)==sum(r['period']=='drive' or r['period'].endswith(('long','exit','hold')) for r in report),'coverage')
    out.mkdir()
    for name,data in [('时标',edges),('镜头',pair),('复查',report),('选择',candidates)]:save(out,name,data)
    for r in report:
        if r['stage']=='复查':
            print(r['series'],r['period'],*(round(float(r[f+'_'+k]),3) for f in ['error_deg','path_rmse_deg','wheel_max'] for k in ['base','fit']))
    print('timing',[(e['event'],e['difference_ms']) for e in edges if e['slot']==0])


if __name__=='__main__':recompute(Path(sys.argv[1]),Path(sys.argv[2]))
