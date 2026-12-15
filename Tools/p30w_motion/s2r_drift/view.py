"""Build an offline view using the archived physical samples, without invoking a simulator."""
from pathlib import Path
import json
import sys
import numpy as np
from s2r_dispatch.collate import read,load
from .catalog import MOTION,require,relative,sha


def samples(root,row):
    group=row['part']
    folder=root/group
    if group!='联调':
        folder=folder/row['scenario']
    folder/=relative(row['source'])
    entry=load(folder/'result.json')
    path=folder/relative(entry['name'])/'trace.npz'
    require(sha(path)==row['trace'],'trace')
    with np.load(path) as z:
        body=np.vstack([z['warm'][-1,:2],z['plant'][:,:2]])
        obs=z['observations']
    onset=int(row['onset'])
    i=onset//20
    require(onset==i*20 and np.array_equal(obs[:,0],np.arange(len(obs))*20),'clock')
    def distances(a):
        return np.linalg.norm(a[i:]-a[i],axis=1)*1000
    actual=distances(body)
    observed=distances(obs[:,2:4])
    require(abs(actual.max()-float(row['peak_mm']))<1e-8 and observed.max()<1e-5,'displacements')
    def moment(k):
        return int(row[k])-onset if row[k] else None
    alarm=moment('imu_alarm')
    released=moment('restart')
    require((alarm is not None) != (released is not None),'event')
    tick=(alarm if alarm is not None else released)//20
    require(abs(actual[tick]-float(row['alarm_mm'] or row['restart_mm']))<1e-7,'event position')
    return dict(group=group,site=row['site'],model=row['model'],kind=row['scenario'],
        alarm=alarm,release=released,cross=int(row['first80_ms']),peak=round(actual.max(),3),
        x=actual.round(4).tolist(),y=observed.round(4).tolist())


def write(root,dest):
    rows=read(root/MOTION/'任务.csv')
    series=[samples(root/MOTION,r) for r in rows if r['variant']=='bounded' and r['peak_mm']
            and r['scenario'] in ('common','common_slow','bias')]
    require(len(series)==52 and len({(s['site'],s['model'],s['kind'],s['group']) for s in series})==52,'coverage')
    template=Path(__file__).with_suffix('.html').read_text()
    data=json.dumps(series,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    require('<' not in data and template.count('@@DATA@@')==1,'template')
    with dest.open('x',encoding='utf8') as f:
        f.write(template.replace('@@DATA@@',data))
    print('traces',len(series),'bytes',dest.stat().st_size,'sha256',sha(dest))


if __name__=='__main__':write(*map(Path,sys.argv[1:]))
