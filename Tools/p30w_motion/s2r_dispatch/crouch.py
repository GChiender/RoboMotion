"""Offline P30W reference-position diagnostics. No transport or deployable controller."""
from pathlib import Path
from functools import lru_cache
import json,csv,sys
import numpy as np
from s2r_settle.park import MAP, ROOT, TEST, SOURCE, need, sha, offline
from s2r_transfer import sessions as src, stand
from policy_input import yaml

EXP=src.BASE
BASE=EXP/'P30W_仿真训练/手动双向三圈_20261212T100859Z'
HIST=BASE/'原厂策略闭环/时钟与执行响应01/跨场原片'
PARK=BASE/'视觉/失联长停01'
REAL=EXP/'P30W_运动采集'
OLD=REAL/src.SOURCES['C'][0]/'离线仿真/跨场同指令验证_01'
CONF=EXP/'P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_config/robot/P30W/C0/HW0D3/executer/motion_control'
PLAN=TEST/'task_p30w_s2r_dispatch/crouch/plan.md'
MS=1_000_000
STEP=500_000
P=2*MS
LEG=src.LEGS
FOOT=~LEG
SELECT=('P01','P08','P10','P19','P29','P46')
REAL_IDS=('B6','C184','D27','A2A3')


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def cfg(name):
    return yaml.safe_load((CONF/'config'/(name+'.yaml')).read_text())['stand_config']


def physical_files():
    return [CONF/'config/sit_down.yaml',CONF/'config/stand.yaml',CONF/'main/main.yaml',
            OLD/'输入/A.npz', OLD/'输入/A.json',OLD/'连续坐站核验/cycles.json',
            HIST/'sessions.json', *[HIST/(k+'.npz') for k in REAL_IDS[:-1]],src.URDF,
            *[REAL/v[0]/'session.json' for v in src.SOURCES.values()],PARK/'SHA256SUMS']


@lru_cache(None)
def records():
    need(sha(src.URDF)==src.SHA,'URDF')
    for name,(folder,_,hashes) in src.SOURCES.items():
        path=REAL/folder/'session.json'
        need(sha(path)==hashes[0] and src.match(name,json.loads(path.read_bytes())),'hardware')
    result={}
    for k in REAL_IDS[:-1]:
        w,phases,urdf=stand.read_case(HIST,k)
        need(urdf==src.SHA and phases[0][1:]==tuple(src.CASES[k][:2]),'case')
        result[k]=(w,phases)
    item=json.loads((OLD/'输入/A.json').read_bytes())
    cycles=json.loads((OLD/'连续坐站核验/cycles.json').read_bytes())
    path=OLD/'输入/A.npz'
    need(item==cycles['input'] and item['native_sha256']==sha(path) and
         item['capture_id']==src.SOURCES['A'][1] and item['urdf_sha256']==src.SHA,'archive A')
    with np.load(path) as a:w=dict(a)
    x,y=cycles['results']['A2'],cycles['results']['A3']
    b,c=x['phase_board_ns'][2:4]
    d,e,f=y['phase_board_ns'][:3]
    result['A2A3']=w,[('sit',b,c),('passive',c,d),('rise',d,e),('hold',e,f)]
    for k,(w,spans) in result.items():
        need(list(w['joint_names'])==src.NAMES and list(w['target_fields'])==src.FIELDS['target'].split(),'axis labels')
        need(not stand.audit(w,spans[0][1]-40*MS,spans[-1][2]-1)['issues'],'state or stream gap '+k)
        t=w['raw_target_send_ns']
        i,j=t.searchsorted([spans[0][1],spans[-1][2]])
        stand.check_heart(w['raw_target'][i:j,:,6])
        v=w['raw_imu_send_ns']
        l,h=v.searchsorted([spans[0][1],spans[-1][2]])
        stand.check_imu(v[l:h],w['raw_imu'][l:h])
    return result


def curve(q,target):
    """In-memory analytic trajectory, only the bounded unsaturated symmetric case."""
    delta=np.asarray(target)-np.asarray(q)
    L=np.abs(delta)
    need(np.isfinite(delta).all() and np.max(L)<=2.,'outside assumed no constant acceleration profile')
    T=max(1.,4*(np.max(L)/2.)**(1./3))
    lo,hi=np.zeros_like(L),np.full_like(L,T/4.)
    for _ in range(60):
        h=(lo+hi)/2.
        below=h*h*(T-2*h)<L
        lo=np.where(below,h,lo)
        hi=np.where(below,hi,h)
    t=np.minimum(.002*np.arange(1,int(np.ceil(T/.002))+1),T)[:,None]
    u=np.minimum(t,T-t)
    start=(u**3-2*np.maximum(u-h,0.)**3+np.maximum(u-2*h,0.)**3)/6.
    partial=np.where(t<=T/2,start,L-start)
    return np.asarray(q)+np.sign(delta)*partial


@lru_cache(None)
def config():
    main=yaml.safe_load((CONF/'main/main.yaml').read_text())
    switch={r['name']:r['allow_switch_to'] for r in main['group_rules']}
    need('sit_down' in switch['locomotion'] and 'stand' in switch['sit_down'],'mode rules')
    poses={}
    for key in ('sit_down','stand'):
        c=cfg(key)
        order=[c['name_list'].index(n) for n in src.NAMES]
        need(all(c[k]==1 for k in ('max_velocity','max_acceleration','max_jerk'))
             and all(t==1 for t in c['step_minimum_time']),'shape limits')
        poses[key]=[np.array(r['point'])[order][LEG] for r in c['position']]
    return poses


def shape(seed,mode):
    curves=[]
    for point in config()[mode]:
        curves.append(curve(seed,point))
        seed=point
    return np.concatenate(curves)


def audit_reference():
    checks=[]
    for name,(w,phases) in records().items():
        for stage,left,right in phases:
            if stage not in ('rise','sit'):continue
            i,j=w['raw_target_send_ns'].searchsorted([left,right])
            cmd=w['raw_target']
            k=w['send_ns'].searchsorted(left)-1
            q=w['q'][k,LEG]
            measured=cmd[i:j,LEG,0]
            baseline=cmd[i-1,LEG,3]
            mode='sit_down' if stage=='sit' else 'stand'
            generated=shape(q,mode)
            n=min(len(measured),len(generated))
            e=generated[:n]-measured[:n]
            need(np.all(cmd[i:j,LEG,3]==500) and np.all(cmd[i:j,FOOT,3]==0) and
                 np.all(cmd[i:j,:,4]==5) and not np.any(cmd[i:j,:,1:3]),'PD differs')
            checks.append(dict(record=name,part=stage,board_ns=left,prior_kp=float(baseline[0]),
              feedback_age_ms=(left-int(w['send_ns'][k]))/MS,
              first_difference=float(abs(q-measured[0]).max()),observed=len(measured),
              offline=len(generated),ms_delta=2*(len(generated)-len(measured)),
              common=n,peak_rad=float(abs(e).max()),rmse_rad=float(np.sqrt(np.mean(e*e))),
              worst=src.NAMES[np.flatnonzero(LEG)[np.argmax(abs(e).max(axis=0))]]))
    return checks


if __name__=='__main__':
    offline()
    for r in audit_reference():print(r)
