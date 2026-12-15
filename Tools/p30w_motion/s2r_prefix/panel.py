"""Frozen offline motion dashboard for the P30W prefix comparison."""
import csv,hashlib,io,json,math
from pathlib import Path

PINS={
'窗口':'90cc76b28f28351ef49bbbeb39ee9c1143f5a892e47772eb5c0f4aa8eece524e',
'逐轴':'fab654110848742691efc12dfa3e4ef9bf0c054b27ff95aefa41495a80469082',
'停车':'ac0a5f8a78d1cba17d907233395924bb6175bd5d17af6eebede4af1d4b3208c8',
'轨迹':'1d67ef296206ec39663772f82ed6175832338dda7777c04610b3de84f8ba5b51'}


def read(path,name):
    raw=(Path(path)/(name+'.csv')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:raise ValueError('source '+name)
    return csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))


def number(r,fields):
    def parse(s):
        if not s:return None
        if not math.isfinite(float(s)):raise ValueError('finite')
        return float(s)
    return {k:parse(r[k]) for k in fields.split()}


def insert(d,k,v):
    if k in d:raise ValueError('duplicate '+k)
    d[k]=v
    return v


def collect(path):
    data={}
    for r in read(path,'轨迹'):
        d=number(r,'joint_age_ms imu_age_ms mit_age_ms vx vy gap_max_mm between_changes')
        d.update({k:r[k] for k in ('digest','source','tick_ns')})
        insert(data.setdefault(r['series'],{}),r['branch'],dict(route=d,win={},events={}))
    for r in read(path,'窗口'):
        w=number(r,'begin_ms end_ms samples leg wheel gyro tilt peak yaw end_yaw paired excluded passed')
        insert(data[r['series']][r['branch']]['win'],r['window'],dict(w,axes={}))
    for r in read(path,'逐轴'):
        w=data[r['series']][r['branch']]['win'][r['window']]
        insert(w['axes'],r['axis'],number(r,'rmse bias peak mit_rmse passed'))
    for r in read(path,'停车'):
        s=number(r,'real_deg sim_deg yaw_error abs_yaw real_wz_quiet_ms sim_wz_quiet_ms leg wheel gyro n switch_error_ms')
        if (s['sim_deg'] is None)!=(r['status']!='ok'):raise ValueError('stop')
        insert(data[r['series']][r['branch']]['events'].setdefault(r['event'],{}),r['phase'],
               dict(s,status=r['status'],at_ns=r['at_ns']))
    if len(data)!=6 or any(len(group)!=11 for group in data.values()):raise ValueError('series')
    for key,group in data.items():
        for row in group.values():
            if len(row['win'])!=5 or any(len(k['axes'])!=19 for k in row['win'].values()):raise ValueError('axes')
            if len(row['events'])!=(2 if key.startswith('D') else 1) or any(
                    len(e)!=7 for e in row['events'].values()):raise ValueError('events')
    return data


def render(path):
    page=Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    if page.count('@@DATA@@')!=1:raise ValueError('template')
    payload=json.dumps(collect(path),separators=(',',':'),allow_nan=False,ensure_ascii=False)
    return page.replace('@@DATA@@',payload.replace('<',r'\u003c'))
