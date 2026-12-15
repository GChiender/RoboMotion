"""Independent arithmetic check on summary files. No MuJoCo or raw files required."""
import csv,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=HERE/'正式'
PARENT=HERE.parents[1]/'task_p30w_s2r_isolation'
METRICS=('abs_deg','leg','wheel','gyro','tilt')
AXES=[f'{q}_{j}_joint' for j in ('hip','thigh','calf','foot') for q in ('FL','FR','RL','RR')]


def load(n,folder=DATA):
    with (folder/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def eq(a,b):assert math.isclose(float(a),float(b),abs_tol=1.e-10,rel_tol=1.e-10),(a,b)
def avg(r,k):return mean(float(x[k]) for x in r)
def rmse(r,k):return math.sqrt(mean(float(x[k])**2 for x in r))
def group(rows):
    out=defaultdict(list)
    for x in rows:out[x['key'],int(x['lead'])].append(x)
    return out


def metrics(rows):
    a={k:avg(rows,k) for k in METRICS}
    return dict(**a,worst=max(float(x['abs_deg']) for x in rows),signs=sum(int(x['sign_match']) for x in rows),
                peak=max(float(x['peak_tilt']) for x in rows))


def select(subset,grid,report):
    summary={}
    for t in grid:
        part=[x for x in subset if int(x['lead'])==t]
        y=metrics(part)
        ref,=[x for x in report if int(x['lead'])==t]
        for k in y:eq(y[k],ref[k])
        summary[t]=y
    base=summary[120]
    order={}
    for t,v in summary.items():
        scores=[v[k]/base[k] for k in METRICS]
        ok=max(scores)<=1.1 and v['peak']<=15 and v['signs']>=base['signs']
        rec,=[x for x in report if int(x['lead'])==t]
        assert str(ok)==rec['admitted']
        eq(rec['score'],mean(scores))
        if t not in (0,120):order[t]=(not ok,mean(scores),max(scores),v['worst'],t)
    return min(order,key=order.get)


def check():
    assert __debug__
    lock=json.loads((DATA/'冻结.json').read_text())
    out=json.loads((DATA/'判定.json').read_text())
    assert not any(out[k] for k in ('device_control','independent','admitted','accept'))
    assert out['device']=='P30W-C0-HW0D3' and lock['previous']==sha(PARENT/'SHA256SUMS')
    for name,digest in lock['code'].items():
        folder=HERE if name=='plan.md' else ROOT/'Tools/p30w_motion/s2r_split'
        assert sha(folder/name)==digest,name
    assert lock['sha256']==sha(DATA/'选型.csv') and lock['ranking']==sha(DATA/'排序.csv')
    rows,fit,table,sens,axes,views,loads=map(load,['回放','选型','合计','敏感性','关节','转角','轮载'])
    assert list(map(len,[rows,fit,table,sens,axes,views,loads]))==[104,72,16,80,1664,8424,507]
    assert fit==rows[:72] and all(x['session']=='C' for x in fit) and all(x['session']=='D' for x in rows[72:])
    assert load('排序')==table[:8]
    grid=lock['grid']
    assert grid==[0,40,80,120,160,240,320,400]
    assert select(fit,grid,table[:8])==lock['choice']==out['choice']==80
    select(rows[72:],grid,table[8:])
    for omitted in sorted(set(x['omit'] for x in sens)):
        part=[r for r in fit if r['key'] not in omitted.split('/')]
        z=[r for r in sens if r['omit']==omitted]
        choice,=[int(r['lead']) for r in z if r['chosen']=='1']
        assert choice==select(part,grid,z)
    anchors={(x['key'],int(x['lead'])):x for x in load('回放',PARENT/'main/起点') if x['model']=='0'}
    assert len(anchors)==26
    detail,angle,normal=map(group,(axes,views,loads))
    prior={x['key']:x for x in load('分窗',PARENT/'coast/正式') if x['phase']=='mit_400'}
    assert set(detail)==set(group(rows))=={(k,t) for t in grid for k in [*lock['cohort'],'D7','D8','D9','D10']}
    for r in rows:
        key,t=r['key'],int(r['lead'])
        assert r['session']==key[0] and (r['status']=='aborted')==(key in ['C14','C15','C17','C18'])
        if t in [0,120]:
            assert all(r[k]==anchors[key,t][k] for k in ('trace','target','measured','err','leg','wheel','gyro','tilt'))
        feedback,seed,hold,lo,hi=(int(r[k]) for k in ('feedback','seed','hold','start_ns','end_ns'))
        assert 0<=seed-feedback<=4000000 and 0<=hold-t*1000000-seed<=10000000
        assert 0<=lo-hold<=10000000 and 0<=hi-hold-400000000<=10000000
        assert int(r['grid_lag_ns'])<500000 and int(r['feedback_count'])==200
        eq(r['measured'],prior[key]['along'])
        assert str(lo)==prior[key]['begin'] and str(hi)==prior[key]['last']
        eq(float(r['sim'])-float(r['measured']),r['err'])
        eq(abs(float(r['err'])),r['abs_deg'])
        eq(math.sqrt(mean(float(r[k])**2 for k in ('gx','gy','gz'))),r['gyro'])
        a=detail[key,t]
        assert [x['axis'] for x in a]==AXES and [x['unit'] for x in a]==['rad']*12+['rad/s']*4
        eq(r['leg'],rmse(a[:12],'rmse'))
        eq(r['wheel'],rmse(a[12:],'rmse'))
        y=angle[key,t]
        assert len(y)==81 and int(y[0]['stamp'])==lo and int(y[-1]['stamp'])==hi
        eq(rmse(y,'tilt'),r['tilt'])
        for k in ('sim','measured'):
            eq(y[-1][k],r[k]);eq(y[0][k],0.)
        f=normal[key,t]
        assert [int(x['lo_ms']) for x in f]==([-40] if t else [])+[0,100,200,300]
        assert float(r['force_residual_N'])<1e-7
        for x in f:
            eq(float(x['RL'])+float(x['RR']),x['rear_N'])
            assert float(x['other_peak_N'])==0 and float(x['four_ms'])+float(x['rear_low_ms'])<=float(x['n'])/2
        eq(f[-4]['four_ms'],r['early_four_ms']);eq(f[-1]['four_ms'],r['late_four_ms'])
    assert len(load('分轴均值'))==256 and len(load('最差'))==16
    for t in grid:
        by=[x for x in rows if x['session']=='D' and int(x['lead'])==t]
        meta=out['D'][str(t)]
        for k,x in metrics(by).items():eq(meta[k],x)
        eq(meta['early_four_ms'],avg(by,'early_four_ms'))
        assert meta['worst_key']==max(by,key=lambda x:float(x['abs_deg']))['key']
    print('PASS settle 104 replays, 26 anchors, 1664 axes, 8424 IMU scores, 507 contact windows')


if __name__=='__main__':check()
