"""Common historical inputs. A segment and its adjacent samples stay together."""
from pathlib import Path
import json,sys
import numpy as np
from s2r_recheck.support import st,sha,write,MS,require,gravity
from s2r_cycle.transfer import URDF,validate
from .selection import W,c,streams,SHA


def walk(t,a):
    x=a[:,W,4]
    events=np.flatnonzero(np.diff(x[:,0]))+1
    require(np.all(x==x[:,:1]) and len(events)==2 and np.array_equal(x[[0,*events],0],[5,3,5]),'walk not unique')
    return tuple(map(int,t[events]))


def epochs(t,a,b,n):
    i=t.searchsorted(a)
    j=t.searchsorted(b,'right')-1
    require(j>i+n and n>0 and np.diff(t[i:j+1]).min()>0 and np.diff(t[i:j+1]).max()<=4*MS,'gap')
    return np.arange(i,j-n+1,n)


def classify(gap,u,v):
    return np.where((gap<=.0005)&(u>=85)&(v>=85),1,np.where((gap>=.015)&(u<85)&(v<85),-1,0))


def convert(path):
    meta=json.loads(path.with_suffix('.json').read_text())
    r=meta['trial']
    require(r['device']=='P30W-C0-HW0D3' and r['urdf_sha256']==URDF and r['capture_id']==meta['capture_id']
            and meta['session']=='C' and meta['native_sha256']==sha(path) and r['execution_status']=='aborted','identity')
    with np.load(path) as z:w=dict(z)
    validate(w,list(st.dyn.JOINTS))
    a,b=walk(w['raw_target_send_ns'],w['raw_target'])
    require(r['result']['first_imu_board_ns']<a<b<r['result']['last_imu_board_ns'],'timing')
    cols=('q','dq','tau',*st.STATUS[3:])
    d=dict(state=np.stack([w[k] for k in cols],axis=2),state_fields=np.array(st.STATUS),
           turn_command_board_ns=np.array([[a,b]]))
    for k,prefix in [('state',''),('imu','raw_imu_'),('target','raw_target_')]:
        d[k+'_board_ns']=w[prefix+'send_ns']
        d[k+'_host_mono_ns']=w[prefix+'mono_ns']
        if k!='state':d[k]=w['raw_'+k]
    for col in ('imu_fields','joint_names','target_fields'):d[col]=w[col]
    return d,r['result']['first_imu_board_ns']


def extract(path,g,R,m):
    if g<0:
        raw,start=convert(path)
        g=0
    else:
        require(sha(path)==SHA,'raw')
        with np.load(path) as z:raw=dict(z)
    d,proof=streams(raw,R,m,g)
    a,b=raw['turn_command_board_ns'][g]
    t=d['t'];lim=t[0]-30*MS,t[-1]+10*MS
    def read(k):
        ix=raw[k+'_board_ns']
        sel=(ix>=lim[0])&(ix<=lim[1])
        return ix[sel],raw[k][sel],raw[k+'_host_mono_ns'][sel]
    tc,u,hc=read('target')
    tu,im,hu=read('imu')
    sel=(raw['state_board_ns']>=t[0])&(raw['state_board_ns']<=t[-1])
    hs=raw['state_host_mono_ns'][sel]
    st.check_heart(u[:,:,6])
    st.check_imu(tu,im)
    tag=classify(d['gap'],d['balance'],d['command'])
    return dict(t=t,state=raw['state'][sel],tc=tc,u=u[:,:,:6],tu=tu,imu=im,hs=hs,hc=hc,hu=hu,
       label=tag,gates=np.array([a,b]),gap=d['gap'],balance=d['balance'],command=d['command'],R=R),proof


def run(raw,meta,prev,out):
    out.mkdir()
    m=st._load(st.SOURCE)[1]['ref_j'].model
    mat=json.loads(meta.read_text())
    require(mat['source']==SHA,'rotation')
    R=np.asarray(mat['R'])
    src=[(raw,g,'D'+str(g//2+1)+('L' if g%2==0 else 'R')) for g in range(4)]
    src.extend((p,-1,'C'+('L' if '左' in p.stem else 'R')+p.stem[-1]) for p in sorted(prev.glob('原地*60度_*.npz')))
    require(len(src)==8,'expected four old references')
    notes={}
    for path,g,key in src:
        # Keep the D calibration fixed for all inputs. C-specific gravity is unknown.
        x,proof=extract(path,g,R,m)
        file=out/(key+'.npz')
        with file.open('xb') as f:np.savez_compressed(f,**x)
        ns=len(epochs(x['t'],x['t'][0],x['t'][-1],100))
        count=lambda v:(x['label']==v).sum(0).tolist()
        notes[key]=dict(source=path.name,index=g,source_sha256=sha(path),file=file.name,sha256=sha(file),n=len(x['t']),
            proof=proof,windows=ns,low=count(-1),loaded=count(1),unknown=count(0),aborted=g<0)
        print(key,ns,count(-1),count(1))
    write(out/'inputs.json',dict(code=sha(Path(__file__)),data=notes,rotation=sha(meta),urdf=URDF))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
