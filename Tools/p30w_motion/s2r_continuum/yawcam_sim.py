"""Rebuild frozen 120 ms seed and preserve all joint measurements around hold."""
from pathlib import Path
import json,sys
import numpy as np
import mujoco as mj
from s2r_headstart import slip_run as previous
from s2r_split.settle_run import (read,sha,require,world,COAST,coast_source,base,NAMES,AXES,
         MS,STEP,LAG,real,held,initialize,replay)
PIN='b35868cd1d48e4681804060beeefa7c1e82929c53074fd6b0b9a06f0c5781bdd'

def run(temp):
    parent=previous.HERE
    require(sha(parent.parent/'SHA256SUMS')==PIN,'parent')
    for line in (parent/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        require(sha(real.ROOT/p)==h,'previous '+p)
    proof=previous.verify()
    anchors={a['key']:a for a in read(parent/'正式/回放.csv') if a['mode']=='zero'}
    require(len(anchors)==13,'all trials')
    rows={r['key']:r for r in read(COAST/'动作.csv') if r['grade']=='全段'}
    locks=json.loads((COAST/'补充来源.json').read_text())
    before=locks.copy()
    w,ids=world()
    provenance=[]
    for key,r in anchors.items():
        pulse=rows[key]
        hold=int(r['hold'])
        data,mirror=coast_source.read(dict(session=key[0],on=int(pulse['on'])),int(pulse['limit']),locks)
        require(not any(a['unequal'] for a in mirror),'ambiguous streams')
        jt,j,_=data['state']
        it,imu,_=data['imu']
        mt,u,_=data['target']
        order=base.order(NAMES,AXES)
        j=j[:,order]
        u=u[:,order]
        ii=it.searchsorted(int(r['seed']))
        jj=jt.searchsorted(int(r['feedback']))
        at=it[ii]
        require(at==int(r['seed']) and jt[jj]<=at<=hold-120*MS,'seed')
        l=it.searchsorted(int(r['end_ns']))
        end=jt.searchsorted(hold+400*MS)
        source=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:end],j[jj:end])
        require(source==r['source'] and it[l]==int(r['end_ns']),'raw fingerprint')
        q=mt.searchsorted(hold)
        require(mt[q]==hold and not (u[q-1,12:,4]==5).all() and (u[q:,12:,4]==5).all()
            and (u[q:,12:,1]==0).all() and (u[q:,12:,3]==0).all(),'hold')
        for t,g in [(mt,4),(it,10),(jt,4)]:
            delta=np.diff(t[t.searchsorted(at-4*MS)-1:t.searchsorted(it[l])+1])
            require(0<delta.min() and delta.max()<=g*MS,'time gap')
        d,_=initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],0)
        mj.mj_forward(w.model,d)
        d.qacc_warmstart[:]=0
        grid=np.arange(at,max(it[l],jt[end-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        x,tau=replay(w,d,tape)
        require(real.fingerprint(grid,tape)==r['target'] and real.fingerprint(x,tau)==r['trace'],'sim '+key)
        proof_row={k:r[k] for k in ['key','status','trial','sign','seed','feedback','hold','target','source','trace','start_ns','end_ns','measured','sim']}
        provenance.append(proof_row)
        np.savez(temp/(key+'.npz'),jt=jt[jj:end],j=j[jj:end,12:,1],it=it[ii:l+1],imu=imu[ii:l+1],
                 grid=grid,x=x)
        print('MATCH',key,len(grid),flush=True)
    require(locks==before,'new packet')
    with (temp/'sim.json').open('x') as f:
        json.dump(dict(parent=PIN,urdf=proof['prior']['urdf'],mujoco=mj.__version__,numpy=np.__version__,trials=provenance,
                  axes=list(AXES[12:]),raw_index=sha(COAST/'补充来源.json')),f,ensure_ascii=False,indent=2)
if __name__=='__main__':run(Path(sys.argv[1]))
