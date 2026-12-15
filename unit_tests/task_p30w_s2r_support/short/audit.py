"""Verify the sampled comparisons and provenance without loading a simulator."""
import csv,json,sys
from pathlib import Path
from statistics import median
def check(root):
    def data(name):
        with (root/(name+'.csv')).open(encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))
    attempts=data('起点')
    rows=data('窗口')
    axes=data('逐轴')
    assert (len(attempts),len(rows),len(axes))==(125,2250,18000)
    assert len({r['axis'] for r in axes})==16
    assert len({r['origin_ns'] for r in attempts})==25
    assert all(int(r['imu_ns'])<int(r['origin_ns']) and int(r['joint_ns'])<int(r['origin_ns'])
               and int(r['mit_first_ns'])<=int(r['origin_ns'])-4_000_000 for r in attempts)
    assert len({r['applied_sha'] for r in attempts})==25
    assert len({r['seed_sha'] for r in attempts})==25
    origin,=[r for r in attempts if r['phase']=='origin' and r['variant']=='zero']
    assert float(origin['first15_ms'])==2206.44521
    assert all(r['torque_sha'] or r['variant']=='hold' for r in attempts)
    for k in ('zero','rolling','near','mount','hold'):
        motion=[r for r in attempts if r['variant']==k and r['group']=='motion']
        assert len(motion)==20
        assert sum(bool(r['confirm15_ms']) for r in motion)=={'zero':9,'rolling':14,'near':10,'mount':9,'hold':0}[k]
        for a in motion:
            select=[r for r in rows if r['clip']==a['clip'] and r['phase']==a['phase'] and r['variant']==k]
            for field in ('joints','imu'):
                bins=sum(int(r[field]) for r in select if r['window']=='bin')
                assert bins==int(a['joint_n' if field=='joints' else 'imu_n'])
                assert bins==int(next(r[field] for r in select if r['window']=='prefix' and r['right_ms']=='2500'))
    for t in data('汇总'):
        sample=[r for r in rows if all(r[k]==t[k] for k in ('group','variant')) and r['window']=='prefix' and r['right_ms']==t['ms']]
        assert len(sample)==int(t['n'])
        for k in ('leg','wheel','yaw_deg','tilt_deg'):
            assert median(float(r[k]) for r in sample)==float(t[k])
    print('125 arms, 2250 windows, 18000 axis records MATCH')
if __name__=='__main__':check(Path(sys.argv[1]))
