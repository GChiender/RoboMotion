"""Independent check with SciPy Euler conversion, interpolation and quadrature."""
import csv,sys,hashlib,json
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation
from scipy.interpolate import interp1d
from collections import Counter

out=Path(sys.argv[1])
base=out.parents[3]
def rows(name):
    with (out/(name+'.csv')).open() as fp:return list(csv.DictReader(fp))
def digest(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def yaw(xyzw):
    return np.degrees(np.unwrap(Rotation.from_quat(xyzw).as_euler('ZYX')[:,0]))
def fn(t,a):
    itp=interp1d((t-t[0])*1e-9,a,bounds_error=True)
    return lambda x:float(itp((int(x)-int(t[0]))*1e-9))
def close(a,b):
    assert abs(float(a)-float(b))<1e-7,(a,b)
assert digest(out/'视觉锁定.json')=='e5b97e945b141e5440feb32542c62f4d3d5ec33ca5fc61cd217a9f90acf2ef79'
for name,d in json.loads((out/'视觉锁定.json').read_text())['files'].items():assert digest(out/name)==d
fs=json.loads((out/'计分来源.json').read_text())
for path,h in fs.items():assert digest(base/path)==h
clock={}
for c in ('video0','video2'):
    r=rows(c)
    assert len(r)==5301 and [i for i,v in enumerate(r) if v['fault']]==[1]
    assert all(i==int(v['sequence']) for i,v in enumerate(r))
    clock[c]=np.array([int(v['board_ns']) for v in r])
clock['avg']=(clock['video0']+clock['video2'])//2
refs={}
for name in fs:
    with np.load(base/name) as z:
        if 'imu_fields' in z:
            t=z['imu_board_ns']
            refs['imu']=fn(t,yaw(z['imu'][:,6:10]))
            refs['wz']=fn(t,np.degrees(cumulative_trapezoid(z['imu'][:,5],(t-t[0])*1e-9,initial=0)))
            for c in ['video0','video2']:assert np.array_equal(clock[c][z[c+'_sequence']],z[c+'_board_ns'])
            assert len(t)==11553 and np.diff(t).max()<6e6
        else:
            refs[Path(name).stem]=fn(z['board'],yaw(np.roll(z['sim'][:,3:7],-1,axis=1)))
cand=rows('回环候选')
raw=rows('跨圈复核')
long=rows('长转对照')
pix=rows('纯视觉长转')
sensitivity=rows('停转敏感度')
assert len(raw)==96 and len(long)==4
N=0
for v in raw+long:
    t=int(v['start_ns'])
    u=int(v.get('return_ns',v.get('end_ns')))
    if 'return_ns' in v:
        i=int(v['i'])
        assert t==clock['avg'][i]
        tt=[]
        for c in ['video0','video2']:
            j=int(v['j'+c[-1]])
            rr,=[w for w in cand if w['camera']==c and int(w['i'])==i and int(w['j'])==j]
            assert rr['agree']=='1'
            q=[]
            for method in ['patch','sift']:
                a,b=[float(rr[method+str(ix)]) for ix in [0,1]]
                assert int(v['sign'])*a<=0<int(v['sign'])*b
                q.append(a/(a-b))
            assert abs(q[0]-q[1])<=.25
            tt.append(int(clock[c][j])+round((clock[c][j+1]-clock[c][j])*np.mean(q)))
        assert u==sum(tt)//2
        assert int(v['left_ns'])<=u<=int(v['right_ns'])
        assert int(v['degree'])==360*int(v['turns'])*int(v['sign'])
        theta=float(v['degree'])
    else:
        deg=[]
        for p in [q for q in pix if q['event']==v['event']]:
            a,b=int(p['first']),int(p['last'])
            assert clock['avg'][a]==t and clock['avg'][b]==u
            source=rows(p['camera'])[a+1:b+1]
            assert all(int(w['n'])>=6 and not w['fault'] for w in source)
            deg.append(np.sum([float(w['dx']) for w in source])*360/float(p['px_per_turn']))
        theta=np.mean(deg)
        close(theta,v['vision_deg'])
        one,=[x for x in sensitivity if x['event']==v['event'] and x['threshold_px']=='1.0']
        for k in ['imu','wz','sr9','selected','both']:
            assert (v[('vision' if k=='both' else k)+'_rest_after_ms']==one[k])
    close(v['vision_dps'],theta*1e9/(u-t))
    for k in ['imu','wz','sr9','selected']:
        f=refs[k if k in ('imu','wz') else v['group']+'_'+k]
        close(v[k+'_deg'],f(u)-f(t))
        close(v[k+'_error_deg'],f(u)-f(t)-theta)
        close(v[k+'_dps'],(f(u)-f(t))*1e9/(u-t))
        N+=1
for agg in rows('回环汇总'):
    r=[x for x in raw if x['event']==agg['event'] and x['turns']==agg['turns']]
    assert len(r)==int(agg['n'])
    for k in ['imu','wz','sr9','selected']:
        d=np.asarray([float(v[k+'_error_deg']) for v in r])
        close(np.median(d),agg[k+'_bias'])
        close(np.mean(abs(d)),agg[k+'_mae'])
        assert sum(int(v[k+'_bracket_contains']) for v in r)==int(agg[k+'_bracket_hits'])
print('OK',N,'angle and rate comparisons','visual candidates',len(cand),'passed',sum(int(x['agree']) for x in cand))
print('paired',Counter((x['event'],x['turns']) for x in raw))
print('bracket widths ms',np.percentile([(int(x['right_ns'])-int(x['left_ns']))/1e6 for x in raw],[0,50,100]))
print('cross-track period diff ms',np.percentile([abs(float(x['period_diff_ms'])) for x in raw],[0,50,100]))
print('cross camera timestamp difference ms',np.percentile(np.abs(clock['video0']-clock['video2'])/1e6,[0,50,100]))
print('heldout-sr9 one-turn mean abs',np.mean([abs(float(x['sr9_error_deg'])) for x in raw if x['group']=='D2' and x['turns']=='1']))
