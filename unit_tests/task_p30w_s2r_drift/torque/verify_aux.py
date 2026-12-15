from s2r_drift.torque_run import *
*inputs,dest=map(Path,sys.argv[1:])
delta=0.
total=0
for stage in ('开发','复验'):
    rows=read(dest/stage/'同轴.csv')
    for source in read(dest/stage/'轨迹.csv'):
        tag=source['segment']
        raw,b,indices,s,e=series(tuple(inputs),source['source'],int(tag.startswith('D')and tag.endswith('R')))
        a,c=raw['state_board_ns'].searchsorted([s,e])
        total+=4*(c-a)
        for j,axis in enumerate(raw['joint_names']):
            if 'foot' not in axis:continue
            r=next(x for x in rows if x['segment']==tag and x['axis']==axis and x['group']=='all')
            t=raw['state_board_ns'][a-1:c]
            ids=np.searchsorted(raw['target_board_ns'],t-5500000,side='right')-1
            x=raw['target'][ids,j,1]
            v=raw['state'][a-1:c,j,1]
            eff=raw['state'][a:c,j,2]
            pred=1.125*x[1:]+.375*x[:-1]-2.*v[1:]+.5*v[:-1]
            delta=max(delta,abs(RMS(pred-eff)-float(r['model'])))
            assert int(r['count'])==len(eff)
    if stage=='开发':
        metric={n:[]for n in TRAIN}
        for name in TRAIN:
            for m in NAMES:
                a=[r for r in read(dest/stage/'开发指标.csv')if r['source']==name and r['model']==m]
                metric[name].append(np.array([[float(v[k])for k in ('wheel','leg','gyro')]for v in a]))
        assert choose(metric)==(9,9)
print('samples',total,'peak',delta,'winner','ramp')
assert total==132000 and delta<1e-10
