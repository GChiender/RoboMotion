import csv,sys,numpy as np
from pathlib import Path
def read(p,name):
    with (p/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def by(rows,group='arm'):
    for k in sorted({r[group] for r in rows}):
        vals=[r for r in rows if r[group]==k]
        def numbers(c):return np.array([float(r[c]) for r in vals])
        a=numbers('span_mm')
        print(k,len(a),np.round([np.mean(a),np.min(a),np.max(a),np.mean(numbers('rms_mm')**2)**.5],3))
if __name__=='__main__':
    p=Path(sys.argv[1])
    for r in read(p,'姿态'):
        print(r['sample'],*[round(float(r[c]),3) for c in ['yaw_deg','rx_deg','ry_deg','kp_leg_min','accel_tilt_deg','q_span_max']])
    data=read(p,'高差')
    for label,vals in [('all',lambda r:r['kind']!='reference'),('open',lambda r:r['kind']=='open'),
                       ('cross',lambda r:r['session']!='C'),('turn',lambda r:r['kind']=='Cturn_aborted'),
                       ('sit',lambda r:r['kind']=='presit')]:
        print(label)
        by(list(filter(vals,data)))
    for name in ('转向','留组'):
        data=read(p,name)
        by([r for r in data if r.get('held')!='future'],'mode')
        if name=='留组':
            for test in ['open','left','right','future']:
                print(test)
                by([r for r in data if r['held']==test],'mode')
        else:
            for r in data:print(r['before'],r['mode'],*[round(float(r[c]),3) for c in ['turn_deg_wrapped','angle_deg','span_mm']])
