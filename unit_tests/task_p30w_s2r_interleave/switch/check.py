"""Verify additive identities independently of the simulation and compare frozen references."""
from pathlib import Path
import csv
T=Path(__file__).resolve().parent
def read(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def close(a,b):
    assert abs(a-b)<2e-9,(a,b)
def check():
    old=read(T.parent/'plane/正式/连续.csv')
    for g in read(T/'正式/合计.csv'):
        def select(rows):
            return [r for r in rows if r['change']==g['change']]
        def get(name):
            return select(read(T/'正式'/(name+'.csv')))
        prior=select(old)
        rows=get('分段')
        wheels=get('四轮')
        tails=get('回零')
        bins=get('百毫秒')
        assert [len(x) for x in (rows,wheels,tails,bins)]==[17,119,4,522]
        for a,b in zip(rows,rows[1:]):
            assert a['stop_ns']==b['start_ns']
        for a,b in zip(bins,bins[1:]):assert a['t1']==b['t0']
        assert bins[0]['t0']==rows[1]['start_ns'] and bins[-1]['t1']==rows[-1]['stop_ns']
        close(sum(float(r['add_deg']) for r in bins)+float(g['before']),float(prior[0]['end_deg']))
        close(float(g['total_deg']),float(prior[0]['end_deg']))
        close(float(g['gyro_deg'])+float(g['model_closure'])-float(g['observed_closure']),float(g['total_deg']))
        close(sum(float(r['bias']) for r in tails),float(g['common_deg']))
        close(sum(float(r['total_reset']) for r in tails),float(g['reset']))
        for x in tails:
            assert float(x['mit_wheel_rmse'])==0 and int(x['off'])<int(x['common'])<=int(x['common_imu_ns'])<int(x['until'])
            close(float(x['prediction'])-float(x['truth']),float(x['bias']))
        for p in prior[1:]:
            first,later=[r for r in rows if r['clip']==p['clip']][:2]
            close(float(first['local_deg'])+float(later['add_deg']),float(p['end_deg']))
        for row in rows:
            close(float(row['sim_deg'])-float(row['real_deg']),float(row['add_deg']))
            close(float(row['local_deg'])+float(row['bridge_deg']),float(row['add_deg']))
            group={r['axis']:r for r in wheels if r['stage']==row['stage'] and r['clip']==row['clip']}
            for field in ('measured','sim','bias','mit_bias','target_at_joint','follow'):
                by=lambda a:float(group[a][field])
                x=(by('FR')+by('RR')-by('FL')-by('RL'))*.5
                close(x,by('RminusL'))
    print('CHECK 3 full trajectories, 12 pulses, 12 holds, 357 wheel summaries')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    check()
