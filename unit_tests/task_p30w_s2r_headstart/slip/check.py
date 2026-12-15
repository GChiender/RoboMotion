"""Independent arithmetic and kinematic audit. No raw signal files needed."""
import csv,json,hashlib,math
from pathlib import Path
from statistics import mean,median
from collections import defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=HERE/'正式'
PARENT=HERE.parents[1]/'task_p30w_s2r_split'
LEGACY=HERE.parents[1]/'task_p30w_s2r_isolation/main/起点'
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
    for x in rows:out[x['key'],x['mode']].append(x)
    return out


def kinematics(seed,r):
    mode=seed['mode']
    h=[float(seed[k]) for k in ('hx','hy')]
    eq(math.hypot(*h),1.)
    l=[-h[1],h[0]]
    xyz=[float(seed[k]) for k in ('vx','vy','vz')]
    def dot(a,b):return sum(x*y for x,y in zip(a,b))
    def points(prefix):
        return [[float(x[prefix+'_'+k]) for k in 'xyz'] for x in r]
    a,b=points('mid'),points('raw')
    t=[[float(x[k]) for k in ('roll_x','roll_y')] for x in r]
    def predictions(v):return [-dot(q,j)/dot(q,h) for q,j in zip(t,v)]
    blend=predictions(b)
    eq(max(blend)-min(blend),seed['spread'])
    eq(max(math.dist(i[:2],j[:2]) for i in b for j in b)/2,seed['bound'])
    one=sum(p[0]*p[0] for p in t)
    two=sum(p[1]*p[1] for p in t)
    cross=sum(p[0]*p[1] for p in t)
    delta=math.hypot(one-two,2*cross)
    eq((one+two+delta)/2,float(seed['s1'])**2)
    eq((one+two-delta)/2,float(seed['s2'])**2)
    assert int(seed['weak'])==(float(seed['ratio'])<.1)
    eq(float(seed['s2'])/float(seed['s1']),seed['ratio'])
    eq(dot(xyz,h),seed['front']);eq(dot(xyz,l),seed['left'])
    if mode=='flat':
        eq(seed['front'],-median(dot(q,h) for q in b))
        eq(seed['left'],-median(dot(q,l) for q in b));eq(xyz[2],0.)
    elif mode=='legacy':
        for k,s in enumerate(xyz):eq(s,-median(q[k] for q in a))
    elif mode=='zero':eq(math.hypot(*xyz),0.)
    else:
        ix=sorted(range(4),key=lambda k:float(r[k]['gap_mm']))[:2]
        assert seed['pair']=='/'.join(r[k]['axis'][:2] for k in ix)
        z={'mid':median(predictions(a)),'edge':median(blend),'low2':mean(blend[k] for k in ix)}
        eq(seed['front'],z[mode]);eq(seed['left'],0.);eq(xyz[2],0.)
    errors=[]
    for x,y,p,tan in zip(r,b,blend,t):
        eq(x['predicted'],p)
        v=[a+b for a,b in zip(y,xyz)]
        eq(dot(tan,v),x['roll']);eq(dot([-tan[1],tan[0]],v),x['side'])
        eq(x['vertical'],v[2])
        errors.append(math.hypot(*v[:2]))
    eq(max(errors),seed['max_residual'])
    assert max(errors)+1.e-12>=float(seed['bound'])


def ranked(rows,grid,table):
    summary={}
    for mode in grid:
        part=[x for x in rows if x['mode']==mode]
        summary[mode]=dict(worst=max(float(x['abs_deg']) for x in part),peak=max(float(x['peak_tilt']) for x in part),
                        signs=sum(int(x['sign_match']) for x in part),**{k:avg(part,k) for k in METRICS})
    candidates={}
    base=summary['zero']
    for m,v in summary.items():
        z,=[x for x in table if x['mode']==m]
        for k in v:eq(z[k],v[k])
        ratios=[v[k]/base[k] for k in METRICS]
        admitted=max(ratios)<=1.1 and v['peak']<=15. and v['signs']>=base['signs']
        eq(z['score'],mean(ratios))
        eq(z['worst_ratio'],max(ratios))
        assert str(admitted)==z['admitted']
        if m in grid[2:]:candidates[m]=(not admitted,mean(ratios),max(ratios),v['worst'],grid.index(m))
    return min(candidates,key=candidates.get)


def contact(windows,row):
    assert {(x['axis'],int(x['lo_ms'])) for x in windows}=={(a,t) for a in AXES[-4:] for t in (0,100,200,300)}
    weight=sum(float(x['mean_N']) for x in windows)
    eq(weight/4,row['force_N'])
    for x in windows:
        assert 0<=float(x['loaded_ms'])<=100 and float(x['mean_N'])>=0
        if not float(x['mean_N']):
            assert not x['roll'] and not x['side'] and not x['tangent']
        else:eq(math.hypot(float(x['roll']),float(x['side'])),x['tangent'])
    for k in ('roll','side','tangent'):
        score=sum(float(x['mean_N'])*float(x[k])**2 for x in windows if float(x['mean_N']))
        eq(math.sqrt(score/weight),row[k])


def check():
    assert __debug__
    fit,rows,initial,w,s,c,ag,v,slip=map(load,['选型','回放','初速度','轮端','关节','接触','合计','转角','滑速汇总'])
    assert list(map(len,[fit,rows,initial,w,s,c,ag,v,slip]))==[54,78,78,312,1248,1248,12,6318,78]
    lock=json.loads((DATA/'冻结.json').read_text())
    out=json.loads((DATA/'判定.json').read_text())
    assert lock['parent']==sha(PARENT/'SHA256SUMS') and lock['settle']==sha(PARENT/'settle/SHA256SUMS')
    assert lock['lead']==out['lead']==120 and out['device']=='P30W-C0-HW0D3'
    assert not out['accept'] and not out['independent'] and not out['device_control']
    for name,h in lock['code'].items():
        folder=HERE if name=='plan.md' else ROOT/'Tools/p30w_motion/s2r_headstart'
        assert sha(folder/name)==h
    assert lock['sha256']==sha(DATA/'选型.csv') and lock['ranking']==sha(DATA/'排序.csv')
    assert fit==rows[:54] and all(x['session']=='C' for x in fit) and all(x['session']=='D' for x in rows[54:])
    assert load('排序')==ag[:6]
    grid=lock['grid']
    assert grid==['zero','legacy','mid','edge','low2','flat']
    assert ranked(fit,grid,ag[:6])==lock['choice']==out['choice']=='low2'
    ranked(rows[54:],grid,ag[6:])
    sensitivity=load('敏感性')
    assert len(sensitivity)==60
    for omit in set(o['omit'] for o in sensitivity):
        z=[x for x in sensitivity if x['omit']==omit]
        part=[x for x in fit if x['key'] not in omit.split('/')]
        sel,=[x['mode'] for x in z if int(x['chosen'])]
        assert ranked(part,grid,z)==sel
    anchors={(x['key'],'zero'):x for x in load('回放',PARENT/'settle/正式') if x['lead']=='120'}
    anchors.update({(x['key'],'legacy'):x for x in load('回放',LEGACY) if x['model']=='1' and x['lead']=='120'})
    assert len(anchors)==out['anchors']==26
    seed,wheels,axis,events,view,tangent=map(group,[initial,w,s,c,v,slip])
    assert set(group(rows))=={(k,m) for k in [*lock['cohort'],'D7','D8','D9','D10'] for m in grid}
    for r in rows:
        k,m=r['key'],r['mode']
        assert r['session']==k[0] and (r['status']=='aborted')==(k in ['C14','C15','C17','C18'])
        o=anchors[k,'zero']
        assert all(o[name]==r[name] for name in ('target','source','seed','feedback','start_ns','end_ns','hold','measured','true_yaw'))
        if m in ('zero','legacy'):
            assert all(anchors[k,m][name]==r[name] for name in ('trace','target','gyro','tilt','leg','wheel','sim','err'))
        tf,ti,h,left,right=(int(r[field]) for field in ('feedback','seed','hold','start_ns','end_ns'))
        assert 0<=ti-tf<=4000000 and 0<=h-120000000-ti<=10000000
        assert 0<=left-h<=10000000 and 0<=right-h-400000000<=10000000
        assert int(r['feedback_count'])==200 and int(r['grid_lag_ns'])<500000
        y,=seed[k,m]
        assert y['snapshot']==seed[k,'zero'][0]['snapshot'] and y['seed']==r['seed'] and y['feedback']==r['feedback']
        kinematics(y,wheels[k,m])
        assert float(r['velocity_residual'])<1e-8 and float(r['force_residual_N'])<1e-7
        contact(events[k,m],tangent[k,m][0])
        eq(float(r['sim'])-float(r['measured']),r['err'])
        eq(abs(float(r['err'])),r['abs_deg'])
        eq(math.sqrt(mean(float(r[k])**2 for k in ('gx','gy','gz'))),r['gyro'])
        a=axis[k,m]
        assert [x['axis'] for x in a]==AXES and [x['unit'] for x in a]==['rad']*12+['rad/s']*4
        eq(r['leg'],rmse(a[:12],'rmse'));eq(r['wheel'],rmse(a[12:],'rmse'))
        z=view[k,m]
        assert len(z)==81 and int(z[0]['stamp'])==left and int(z[-1]['stamp'])==right
        eq(rmse(z,'tilt'),r['tilt'])
        for key in ('sim','measured'):
            eq(z[-1][key],r[key]);eq(z[0][key],0.)
    per_axis=load('分轴均值')
    assert len(per_axis)==192 and len(load('最差'))==12
    for p in per_axis:
        a=[r for r in s if r['axis']==p['axis'] and p['session']==r['session']]
        ref=avg([r for r in a if r['mode']=='zero'],'rmse')
        part=[r for r in a if r['mode']==p['mode']]
        eq(avg(part,'rmse'),p['mean_rmse'])
        eq(avg(part,'rmse')/ref,p['ratio'])
        eq(max(float(x['rmse']) for x in part),p['worst'])
    print('PASS slip 78 runs, 26 reference traces, 312 wheel estimates, 1248 force windows, 1248 axis rows, 6318 IMU frames')


if __name__=='__main__':check()
