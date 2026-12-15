"""Full 837-shard search without rebuilding erased action segments. No raw export."""
from pathlib import Path
from multiprocessing import Pool
from binascii import unhexlify
import sys,json,gzip,hashlib
import numpy as np
from s2r_unified.periodic_input import source,HEAD,LOC,RAW,require,sha,SHA,URDF
from s2r_transfer.sessions import order,NAMES,decode
from s2r_gapstudy.clock_raw import read as old
from s2r_hipphase.source import put,dump
from .clock_math import changes,alone,MS
ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'unit_tests/task_p30w_s2r_floorframe/clock'
PRIOR=ROOT/'unit_tests/task_p30w_s2r_contactbias/SHA256SUMS'
PIN='3b5bcfa7f91c0ee5fddcd83eb475b1bbbca06b1d849880a23e36db058b6ef5e9'

def scan(job):
    k,i,path=job
    data=path.read_bytes()
    rows=[];cmd=[];host=[]
    for line in gzip.decompress(data).splitlines():
        if b'"latentos/joint_command_mit"' in line:
            _,h,topic,z=line.split(b',',3)
            if len(z)!=2199 or not z.startswith(HEAD['target']):raise ValueError('wire')
            rows.append(unhexlify(z[1:-2]))
            host.append(int(h))
        elif b'"latentos/mc/se2_velocity_command"' in line:
            _,h,topic,z=json.loads(line)
            t,v=decode('cmd',bytes.fromhex(z))
            cmd.append((t,h,int(any(v))))
    batch=np.frombuffer(b''.join(rows),dtype=[('id','V17'),('t','<i8'),('label','V273'),('u','<f8',(6,16)),('heart','<i2',(16,))])
    require(len(batch)>0 and (batch['label']==batch['label'][0]).all(),'label')
    idx=order(batch['label'][0].tobytes()[1:])
    u=batch['u'].transpose(0,2,1)[:,idx]
    h=batch['heart']
    require((h==h[:,:1]).all() and (h>=0).all() and (h<200).all(),'heart')
    return (hashlib.sha256(data).hexdigest(),np.column_stack([batch['t'],host,h[:,0],np.r_[0,changes(u)]]),
            np.array(cmd,dtype='i8').reshape(-1,3),u[0],u[-1])

def stats(k,m,c):
    t,_,h,mask=m.T
    mask[0]=0
    one,weak,full=alone(t,h,mask)
    bins=[np.bincount(mask[z],minlength=65536) for z in (one,weak,full)]
    axes=[dict(span=k,axis=name,one=vals[0],solo=vals[1],isolated=vals[2])
        for j,name in enumerate(NAMES) for vals in [[v[1<<j] for v in bins]]]
    tt,_,x=c.T
    gaps=np.diff(tt)>50*MS
    require((np.diff(tt)>0).all(),'cmd clock')
    bursts=np.sum((x>0)&np.r_[True,(x[:-1]==0)|gaps])
    row=dict(span=k,target=len(t),changes=np.count_nonzero(mask),single=len(one),solo=len(weak),
             isolated=len(full),board_gap=np.sum(np.diff(t)>4*MS),miss=np.sum(np.diff(h)%200!=1),
             cmd=len(c),cmd_gaps=gaps.sum(),nonzero=x.sum(),active_runs=bursts)
    return row,axes

def run(dest):
    require(sha(PRIOR)==PIN and sha(URDF)==SHA,'pin')
    require(set(LOC.values())=={p.parent.name for p in RAW.glob('*/session.json')},'new recording')
    prior={r['span']:r for r in old('各段') if r['lane']=='target'}
    rows=[];axes=[];partial=[]
    with Pool(4) as pool:
        for origin in old('来源'):
            k=origin['session']
            jobs,spans,pins=source(k)
            partial.extend(str(p.relative_to(RAW)) for p in jobs[0][2].parent.glob('*.partial'))
            parts=[];commands=[];root=hashlib.sha256()
            last=None
            for i,(pin,x,c,a,b) in enumerate(pool.imap(scan,jobs),1):
                root.update(f'{i:06d}.jsonl.gz {pin}\n'.encode())
                if last is not None:x[0,3]=changes(np.stack([last,a]))[0]
                last=b
                parts.append(x);commands.append(c)
            pins.update(count=str(len(jobs)),raw=root.hexdigest())
            require(pins==origin,'source change')
            all_m=np.concatenate(parts)
            all_c=np.concatenate(commands)
            n=m=0
            for id,(lo,hi) in enumerate(spans,1):
                scope=k+str(id)
                def portion(z):
                    a,b=np.searchsorted(z[:,1],[lo,hi+1])
                    return z[a:b]
                u=portion(all_m);v=portion(all_c)
                if not len(u):continue
                require(len(u)==int(prior.pop(scope)['samples']),'coverage')
                row,axis=stats(scope,u,v)
                print(row,flush=True)
                rows.append(row);axes.extend(axis)
                n+=len(u);m+=len(v)
            require(n==len(all_m) and m==len(all_c),'epoch')
    require(not prior,'missing')
    dest.mkdir()
    dump(dest/'整场.csv',rows)
    dump(dest/'单轴.csv',axes)
    put(dest/'整场来源.json',dict(parent=PIN,urdf=SHA,prior=old('来源'),unsealed=partial,
         code=sha(Path(__file__)),plan=sha(HERE/'plan.md')))
if __name__=='__main__':run(Path(sys.argv[1]))
