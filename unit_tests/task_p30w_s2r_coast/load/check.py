"""Reopen every trace, reconstruct controls independently and summarize paired statistics."""
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np

def rows(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(folder,name,rows):
    with (folder/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify(out):
    receipt=json.loads((out/'回执.json').read_text())
    cases=rows(out,'接触初态')
    metrics=rows(out,'轨迹')
    terms=rows(out,'力矩分项')
    prior=Path(__file__).resolve().parents[2]/'task_p30w_s2r_sweep/seeded/正式'
    old=rows(prior,'逐段')
    arms=receipt['arms']
    assert len(cases)==59 and len(metrics)==118 and len(terms)==472
    assert len(rows(out,'逐轴'))==1888 and len(rows(out,'各轮'))==236
    assert len(rows(out,'静力估计'))==48
    for k in receipt['references']:
        with np.load(prior/(k+'_body.npz')) as src:
            base=src['states'][:50]
            board=src['board'][:50]
        inputs={}
        for arm in (arms if k=='CL2' else [*arms,'fixed']):
            filename=out/(k+'_'+arm+'.npz')
            item,=[row for row in cases if row['series']==k and row['arm']==arm]
            assert hashlib.sha256(filename.read_bytes()).hexdigest()==item['trace']
            with np.load(filename) as z:
                x=z['states'];bias=z['bias']
                assert x.shape==(2000,42)
                assert np.isfinite(z['force']).all() and np.min(z['force'])>=-1e-6
                assert np.isfinite(z['depth']).all()
                np.testing.assert_array_equal(z['clock_ns'][::40],board)
                if arm=='body':
                    np.testing.assert_array_equal(x[::40],base)
                    for label in ('stand','early'):
                        a,=[r for r in metrics if r['series']==k and r['arm']==arm and r['period']==label]
                        b,=[r for r in old if r['series']==k and r['arm']==arm and r['period']==label]
                        for u,v in zip(['yaw_deg','tilt_deg','leg','wheel','gyro'],
                              ['yaw_rmse_deg','tilt_rmse_deg','leg_max_rad','wheel_max_rad_s','gyro_max_rad_s']):
                            np.testing.assert_allclose(float(a[u]),float(b[v]),rtol=0,atol=1.e-10)
                if arm.startswith('bias'):
                    np.testing.assert_allclose(x[0,10:26]-bias,base[0,10:26],atol=1e-14)
                elif arm=='fixed':
                    assert receipt['donor']['start_ns']<int(board[0])
                    np.testing.assert_array_equal(bias,receipt['donor']['bias'])
                    with np.load(out/'CL2_bias.npz') as initial:
                        np.testing.assert_array_equal(bias,initial['bias'])
                    with np.load(out/(k+'_effort.npz')) as control:
                        np.testing.assert_array_equal(x[0],control['states'][0])
                else:assert not bias.any()
                q,v,ff,kp,kd,cap=np.moveaxis(z['mit'],-1,0)
                torque=ff+kp*(q-(x[:,10:26]-bias))+kd*(v-x[:,26:42])
                np.testing.assert_allclose(np.clip(torque,-cap,cap),z['applied'],rtol=0,atol=1e-10)
                times=z['clock_ns']
                stamp=z['feedback_ns']
                prev=times.searchsorted(stamp,'right')-1
                assert np.all((stamp>=times[prev])&(stamp<times[prev]+500000))
                np.testing.assert_array_equal(z['applied'][prev],z['sim_tau'])
                group='lag' if arm.endswith('_lag') else 'regular'
                inputs.setdefault(group,z['mit'])
                np.testing.assert_array_equal(inputs[group],z['mit'])
    def subset(data,**conditions):
        return [r for r in data if r['quiet']=='1' and all(r[k]==v for k,v in conditions.items())]
    def median(block,fields):
        assert len(block)==5
        return {k:float(np.median([float(row[k]) for row in block])) for k in fields}
    out1=[]
    out2=[]
    for arm in arms:
        for period in ('stand','early'):
            case=subset(cases,arm=arm)
            rows1=subset(metrics,arm=arm,period=period)
            raw=subset(metrics,arm='body',period=period)
            cols=['tilt_deg','yaw_deg','leg','wheel','gyro']
            paired=lambda x:{r['series']:float(r[x]) for r in raw}
            wins={k+'_better':sum(float(r[k])<paired(k)[r['series']] for r in rows1) for k in cols}
            out1.append(dict(arm=arm,period=period,n=5,
                **median(case,['max_delta_rad','peak200_N','f0_rmse_proxy_N','f20_rmse_proxy_N','f200_rmse_proxy_N']),
                **median(rows1,cols),**wins))
            for group in ('hip','thigh','calf','wheel'):
                x=subset(terms,arm=arm,period=period,group=group)
                out2.append(dict(arm=arm,period=period,group=group,n=5,
                    **median(x,['observed','total','state','grid','readout','cross_Nm2']),
                    half_readout=median(x,['half_readout'])['half_readout'] if group=='wheel' else ''))
    save(out,'静立组对比',out1)
    save(out,'静立组力矩',out2)
    comparisons=[]
    for period in ('stand','early'):
        for arm in ['body','effort','bias','fixed']:
            pool=[r for r in subset(metrics,arm=arm,period=period) if r['series']!='CL2']
            assert len(pool)==4
            comparisons.append(dict(arm=arm,period=period,n=4,
                   **{k:float(np.median([float(row[k]) for row in pool])) for k in cols}))
    save(out,'后续四段',comparisons)
    print('59 traces, fixed inputs per clock, all torques and six reference histories verified')


if __name__=='__main__':verify(Path(sys.argv[1]))
