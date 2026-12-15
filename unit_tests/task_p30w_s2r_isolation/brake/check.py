"""Independent arithmetic audit of locked prefix, held-out tail, and paired forks."""
import csv, math, hashlib, json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
DATA=HERE/'正式'
PREV=HERE.parents[1]/'task_p30w_s2r_interleave'
ROOT=HERE.parents[2]
MOD=ROOT/'Tools/p30w_motion/s2r_isolation'
METRICS=('leg','wheel','gyro','yaw_deg','tilt_deg')
CLIPS=('D7','D8','D9','D10')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(n,folder=DATA):
    with (folder/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def same(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10),(a,b)
def target(n):return json.loads((DATA/(n+'.json')).read_text())
def selected(xx,**tags):return [x for x in xx if all(x[k]==v for k,v in tags.items())]

def check():
    assert __debug__
    lock=target('冻结')
    meta=target('来源')
    result=target('判定')
    assert result['device']=='P30W-C0-HW0D3' and not any(result[k] for k in ('device_control','independent','accept'))
    assert sha(PREV/'switch/SHA256SUMS')==lock['source']
    for k,v in lock['code'].items():assert sha((HERE if k=='plan.md' else MOD)/k)==v
    assert sha(DATA/'标定.csv')==lock['selection']
    assert meta['initial']==lock['prefix']['initial'] and meta['seed_ns']<meta['start_ns']
    assert meta['end_ns']-meta['start_ns']==52220000000
    assert lock['prefix']['end_ns']-meta['start_ns']==24540000000
    assert meta['imu_max_ns']<10000000 and max(meta['joint_max_ns'],meta['mit_max_ns'])<4000000
    assert (meta['joint'],meta['imu'],meta['mit'])==(26110,10444,26110)
    table=rows('标定')
    arms={f'J{j:02}_g{g:03}' for j in [0,3,10] for g in [55,70,85,100]}
    assert len(table)==12 and {r['arm'] for r in table}==set(lock['groups'])==arms
    assert not ({'d9','d10'} & table[0].keys())
    base,best=result['base'],lock['chosen']
    baseline,=selected(table,arm=base)
    for r in table:
        x,y=abs(float(r['d7'])),abs(float(r['d8']))
        same(r['mae'],mean([x,y]))
        same(r['worst'],max(x,y))
        same(r['rotor'],int(r['arm'][1:3])/1000)
        same(r['gain'],int(r['arm'][-3:])/100)
        assert r['admit']==str(float(r['peak'])<=15 and all(float(r[k])<=float(baseline[k])*1.1 for k in METRICS))
    def rank(r):
        return (r['admit']!='True',float(r['mae']),float(r['worst']),float(r['rotor']),-float(r['gain']))
    assert min([x for x in table if x['arm']!=base],key=rank)['arm']==best==result['choice']
    continuous,reset,axes,bins,forks=[rows(k) for k in ['连续','回零','逐轴','百毫秒','同指令']]
    assert list(map(len,[continuous,reset,axes,bins,forks]))==[2,8,96,1046,16]
    orig=next(x for x in rows('连续',PREV/'plane/正式') if x['clip']=='D12' and x['change']=='base')
    old=selected(rows('回零',PREV/'switch/正式'),change='base')
    assert all(orig[k]==continuous[0][k] for k in ('state_sha','mit_sha'))
    e=[]
    for i,arm in enumerate([base,best]):
        v=continuous[i]
        assert arm==v['arm'] and all(v[k]==h for k,h in lock['groups'][arm].items())
        rr=selected(reset,arm=arm)
        prefix,=selected(table,arm=arm)
        for r,z in zip(rr,old,strict=True):
            assert r['clip']==z['clip'] and r['off']==z['off'] and r['common']==z['common_imu_ns'] and r['until']==z['until']
            assert int(r['off'])<int(r['common'])<int(r['last'])<int(r['until'])
            same(r['truth'],z['truth'])
            same(r['bias'],float(r['prediction'])-float(r['truth']))
            same(r['total_reset'],float(r['approach'])+float(r['bias']))
            if i==0:same(r['bias'],z['bias'])
        err=[abs(float(x['bias'])) for x in rr]
        e.append(err)
        for j,group in enumerate([err[:2],err[2:]]):same(result['mae'][i][j],mean(group))
        for j,k in enumerate(['bias','total_reset']):same(result['totals'][i][j],sum(float(x[k]) for x in rr))
        for r in rr[:2]:same(prefix[r['clip'].lower()],r['bias'])
        for clip in ('D12','D7+D8','D9+D10'):
            sub=selected(axes,arm=arm,clip=clip)
            assert len(sub)==len(set(x['axis'] for x in sub))==16
            for k,part in [('leg',sub[:12]),('wheel',sub[12:])]:
                assert {x['unit'] for x in part}=={'rad' if k=='leg' else 'rad/s'}
                if clip!='D9+D10':same((v if clip=='D12' else prefix)[k],math.sqrt(mean(float(x['rmse'])**2 for x in part)))
        bb=selected(bins,arm=arm)
        assert len(bb)==523 and all(float(x['ms'])==100*j and float(x['until_ms'])==min(100*(j+1),52220)
                                   for j,x in enumerate(bb))
        for k in METRICS:
            weight='joints' if k in ('leg','wheel') else 'imu'
            n=sum(int(x[weight]) for x in bb)
            assert n==meta['joint' if weight=='joints' else 'imu']
            same(v[k],math.sqrt(sum(float(x[k])**2*int(x[weight]) for x in bb)/n))
        same(bb[-1]['yaw_end'],v['end_deg'])
        for r in bb:same(float(r['sim_end'])-float(r['real_end']),r['yaw_end'])
    assert all(x>y for x,y in zip(e[1][2:],e[0][2:]))
    assert all(x<y for x,y in zip(e[1][:2],e[0][:2]))
    counts=0
    for mode in ('policy','recorded'):
        for j,clip in enumerate(CLIPS):
            r,q=selected(forks,mode=mode,clip=clip)
            assert r['arm']==base and q['arm']==best
            assert all(r[k]==q[k] for k in ('controls','initial','start_ns'))
            assert r['states']!=q['states'] and not r['bad_ms'] and not q['bad_ms']
            assert 390<float(r['duration400_ms'])<=400
            if mode=='policy':same(abs(float(r['bias'])),e[0][j])
            counts+=abs(float(q['bias']))>abs(float(r['bias']))
    assert counts==8
    print('PASS brake 12 alternatives, 2 rollouts, 16 fixed forks, 96 axis rows, 1046 windows')
if __name__=='__main__':check()
