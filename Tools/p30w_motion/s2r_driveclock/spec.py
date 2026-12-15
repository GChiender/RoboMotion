"""Read-only P30W wire audit. Inputs are pinned again via replay digest comparison."""
import csv
import gzip
import json
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from s2r_transfer import sessions as src

BOARD = src.URDF.parents[6]
SDK = BOARD/'robots/P30W_C0_HW0D3/latentos_motor_sdk'
CONFIG = BOARD/'share/latentos_config/robot/P30W/C0/HW0D3'
NAMES = [leg+'_foot_joint' for leg in ('FL','RL','FR','RR')]
FILES = {}


def pin(p):
    FILES[str(p.relative_to(src.BASE) if p.is_relative_to(src.BASE)
              else p.relative_to(Path(__file__).resolve().parents[3]))] = src.sha(p)
    return p


def yaml(p):
    return json.loads(subprocess.check_output(['/usr/bin/python3','-c',
        'import sys,json,yaml;print(json.dumps(yaml.safe_load(sys.stdin)))'],input=pin(p).read_bytes()))


def write(root,name,rows):
    with (root/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


@lru_cache(maxsize=32)
def mapping(data):
    names=[]
    off=0
    while off<len(data):
        n,=struct.unpack_from('<I',data,off)
        off+=4
        names.append(data[off:off+n].decode('ascii'))
        off+=n
    src.require(off==len(data) and sorted(names)==sorted(src.NAMES),'joint names')
    return [names.index(n) for n in NAMES]


def wheels(raw,kind):
    tag,t,count=struct.unpack_from('<17sqB',raw)
    src.require(tag==struct.pack('<4sBBHQb',b'LOCD',1,0,0,src.SCHEMA[kind],1)
                and count==16 and t>0,'wire')
    names_end=26+4*count+sum(map(len,src.NAMES))
    indices=mapping(raw[26:names_end])
    n,m=(6,1) if kind=='target' else (3,5)
    x=np.frombuffer(raw,'<d',16*n,names_end).reshape(n,16)
    y=np.frombuffer(raw,'<h',offset=names_end+128*n).reshape(m,16)
    return t,np.concatenate((x,y)).T[indices]


def prior(times,t):
    src.require(np.all(np.diff(times)>0) and np.all(np.diff(t)>0),'clock order')
    idx=np.searchsorted(times,t,side='right')-1
    return np.where((idx>=0)&(t-times[idx]<=4000000),idx,-1)


def drive(u,x):
    return u[...,2]+u[...,3]*(u[...,0]-x[...,0])+u[...,4]*(u[...,1]-x[...,1])


def lattice(x):
    u=x*65536/[25,130,100]
    return int(np.count_nonzero(np.any(u!=np.rint(u),axis=-1)))


def check_config(root):
    src.require(src.sha(pin(src.URDF))==src.SHA,'URDF')
    robot=ET.parse(src.URDF)
    joints=yaml(CONFIG/'robot/joint_info.yaml')['config']
    sdk=SDK/'share/latentos-motor-sdk'
    model=json.loads(pin(sdk/'config/zs_motor_models.json').read_text())['p65']
    example=pin(sdk/'examples/wheel_motors_example.cc').read_text()
    headers=SDK/'include/latentos/motor_sdk'
    src.require('kEnabled = 0x1000' in pin(headers/'state_codes.h').read_text(),'state')
    driver=pin(headers/'motor_driver.h').read_text()
    for field,key,unit in zip(src.FIELDS['target'].split(),['position','velocity','torque','kp','kd','tmax'],
                              ['rad','rad/s','Nm','Nm/rad','Nm*s/rad','Nm']):
        src.require(f'c.{field} = opt.{key};' in example and f'opt.{key} << " {unit}' in example,field)
    for field,unit in zip(['pcur','vcur','tcur'],['rad','rad/s','Nm']):
        src.require(re.search(field+r'.*// '+unit+r'\s*$',driver,re.M),field)
    for kind,name in [('target','joint_command_mit'),('state','joint_state')]:
        text=pin(BOARD/f'include/latentos/codec/{name}_data.h').read_text()
        src.require('CLOCK_REALTIME Unix epoch nanoseconds' in text and
                    f'0x{src.SCHEMA[kind]:016x}' in text,kind)
        fields=re.findall(r'Decode\w+Array\(.*?&this->(\w+)',text)
        src.require(fields==['schema_version','send_time_ns','joint_num','joint_name']+
                    src.FIELDS[kind].split(),str(fields))
    for area,bridge in [('hardware_interface','motor_bridge'),('motion_control','control_bridge')]:
        workers=yaml(CONFIG/f'executer/{area}/main/main.yaml')['worker_thread_list']['always_on_worker_threads']
        src.require([x['timer_setting']['period'] for x in workers if x['name']==bridge]==[.002],area)
    rows=[]
    for n in NAMES:
        j,=[j for j in joints if j['name']==n]
        lim=j['physical_limits']
        r=robot.find(f"joint[@name='{n}']")
        src.require(j['protocol_supplier']=='zs-p65' and j['exclude_position_check']
                    and j['zero_logical_offset']==0 and j['can_frame_mode']=='canfd','config')
        rows.append(dict(name=n,id=j['id'],bus=j['can_channel'],can_id=j['can_id'],scale=j['scale'],
                         axis=r.find('axis').get('xyz'),v=lim['velocity'],effort=lim['effort'],
                         **{'urdf_'+k:v for k,v in r.find('limit').attrib.items()},**model))
    write(root,'映射',rows)
    return model


def chunk(p,key,clocks):
    data={'state':[], 'target':[]}
    with gzip.open(pin(p)) as stream:
        for line in stream:
            wall,host,topic,payload=json.loads(line)
            k=src.TOPICS.get(topic)
            if k in data:
                raw=bytes.fromhex(payload)
                t,x=wheels(raw,k)
                t2,x2=src.decode(k,raw)
                src.require(t==t2 and np.array_equal(x,x2[3::4]) and np.isfinite(x).all(),'decoder mismatch')
                data[k].append((t,host,x))
    for k,items in data.items():
        t,h,x=zip(*items)
        data[k]=(np.array(t),np.stack(x))
        dt=np.diff(t)
        clocks.append(dict(block=key,stream=k,n=len(t),first=t[0],last=t[-1],
                           median_ns=np.median(dt),p99_ns=np.percentile(dt,99),max_ns=max(dt),
                           over4ms=sum(dt>4000000),host_over20ms=sum(np.diff(h)>20000000)))
    t,x=data['state']
    cmd,u=data['target']
    ix=prior(cmd,t)
    ok=ix>=0
    for row in clocks[-2:]:
        row.update(pair_count=int(sum(ok)),age_p50_ns=np.median(t[ok]-cmd[ix[ok]]))
    # Report wrap jumps only for adjacent packets within 4 ms.
    clocks[-2]["wraps"]=int(np.count_nonzero((abs(np.diff(x[:,:,0],axis=0))>12.5)
                            & (np.diff(t)[:,None]<=4000000)))
    clocks[-1]["wraps"]=""
    for row in clocks[-2:]:
        moving=abs(x[:,:,1])>0.1
        rail=abs(x[:,:,0])>=12.5-25/65536
        unchanged=np.diff(x[:,:,0],axis=0)==0
        okdt=np.diff(t)[:,None]<=4000000
        row.update(moving=int(moving.sum()),rail=int((rail&moving).sum()),
                   rail_hold=int((rail[1:]&moving[1:]&unchanged&okdt).sum()),
                   other_hold=int((~rail[1:]&moving[1:]&unchanged&okdt).sum()))
    return x,u,x[ok],u[ix[ok]],t[ok]-cmd[ix[ok]]


def main(root):
    root.mkdir(exist_ok=True)
    model=check_config(root)
    write(root,'仿真单步',simulation())
    rows=[]
    clocks=[]
    for label,blocks in [('C',[160,161,162,167,168,184,185]),('D',[24,25,26,27])]:
        name,_,locked=src.SOURCES[label]
        folder=src.BASE/'P30W_运动采集'/name
        meta=pin(folder/'session.json')
        src.require(src.sha(meta)==locked[0] and src.match(label,json.loads(meta.read_bytes())),'session')
        chunks=[chunk(folder/f'raw/{n:06}.jsonl.gz',f'{label}{n}',clocks) for n in blocks]
        X,U,x,u,age=map(np.concatenate,zip(*chunks))
        for i,n in enumerate(NAMES):
            z=X[:,i]
            v=U[:,i]
            tau=drive(u[:,i],x[:,i])
            vel=x[:,i,1]
            target=u[:,i,1]
            rmse=lambda a:np.sqrt(np.mean(a*a))
            peak=lambda a:np.max(abs(a))
            rows.append(dict(label=label,name=n,n_state=len(z),n_mit=len(v),pairs=len(tau),
                age_p50_ns=np.median(age),age_p99_ns=np.percentile(age,99),off_grid=lattice(z[:,:3]),
                disabled=sum(z[:,5]!=4096),error=sum(z[:,6]!=0),q_peak=peak(z[:,0]),dq_peak=peak(z[:,1]),
                effort_peak=peak(z[:,2]),target_peak=peak(v[:,1]),kp_peak=peak(v[:,3]),ff_peak=peak(v[:,2]),
                kd=' '.join(map(str,np.unique(v[:,4]))),max_effort=' '.join(map(str,np.unique(v[:,5]))),
                at_kd_max=sum(v[:,4]==model['kd_max']),over_15=sum(abs(v[:,1])>15),
                tau_peak=peak(tau),over_50=sum(abs(tau)>model['t_max']),over_60=sum(abs(tau)>60),
                rmse=rmse(target-vel),flip_rmse=rmse(target+vel),
                effort_residual=rmse(tau-x[:,i,2])))
    write(root,'时钟',clocks)
    write(root,'实录',rows)
    write(root,'来源',[dict(path=p,sha256=h) for p,h in sorted(FILES.items())])


def simulation():
    """Check actual MuJoCo actuator order and application of an asymmetric artificial MIT."""
    import inspect
    from s2r_cycle.reclock import World
    from s2r_wheelhold import mitplant_run as run
    for unit in (run.replay,run.axis_order,World,src.decode):
        pin(Path(inspect.getfile(unit)))
    world=World()
    names=world.actor.names
    ix=run.axis_order(src.NAMES,names)
    m=world.model
    w=world.data
    w.qvel[world.vi[-4:]]=[-1,1,0.5,0]
    u=np.zeros((16,6))
    u[:,5]=60
    u[3::4,1]=[15,2,-15,-1]
    u[3::4,2]=[0,-0.5,0,0.5]
    u[3::4,4]=5
    tape=u[ix][None]
    x=np.stack([w.qpos[world.qi],w.qvel[world.vi]],axis=1)
    expected=drive(tape[0],x)
    output=[]
    _,tau=run.replay(world,w,tape,lambda i,d:output.append(d.actuator_force[world.ai].copy()))
    np.testing.assert_allclose(np.clip(expected,-60,60),tau[0])
    np.testing.assert_allclose(output[0],tau[0])
    rows=[]
    for j in range(12,16):
        a=world.ai[j]
        rows.append(dict(name=names[j],board_id=ix[j]+1,sim_index=j,actuator=a,
                         gear=m.actuator_gear[a,0],limit=world.limit[j],ctrlrange=m.actuator_ctrlrange[a,1],
                         delay_steps=world.delay[j],step_s=m.opt.timestep,velocity=tape[0,j,1],
                         feedback=x[j,1],ff=tape[0,j,2],kd=tape[0,j,4],raw_Nm=expected[j],tau_Nm=output[0][j]))
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]))
