"""Post hoc mechanism test. Skip initial crossing hold to isolate a later arrival."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from s2r_recheck.grade_check import assess,export,EXTRA
from . import grade as g
from .grade_audit import read,sha,write,require,window


class LaterHold(g.Hold):
    def __init__(self,kd):
        super().__init__(kd)
        self.was_moving=False
        self.returns=0

    def apply(self,cmd,target):
        moving=max(abs(v) for v in cmd)>1.e-10
        self.returns+=int(self.was_moving and not moving)
        self.was_moving=moving
        output=super().apply(cmd,target)
        return output if self.returns>=2 else target


def local(args):
    root,scene,e,kd=args
    stage,sid,key,terrain=e['stage'],e['id'],e['case'],e['terrain']
    base=root/stage/key/sid
    folder=root/'隔离'/stage
    path=folder/sid
    with patch.object(g,'Hold',LaterHold):
        native=g.simulate(scene,terrain,e['cap'],kd,folder,e['mark'])
    with np.load(path.with_suffix('.npz')) as z,np.load(base.with_suffix('.npz')) as old:
        move=np.max(np.abs(z['command']),axis=1)>1e-10
        count=np.cumsum(np.r_[False,move[:-1]]&~move)
        hold=(count>=2)&~move
        target=native.copy()
        target[hold,-4:,4]=kd
        np.testing.assert_array_equal(target,z['mit'])
        j=int(np.flatnonzero(hold)[0])
        for k in ('plant','command','requested','mit'):
            np.testing.assert_array_equal(z[k][:j],old[k][:j])
        np.testing.assert_array_equal(native[j],old['mit'][j])
        p,q=z['plant'],old['plant']
        def rates(f):
            a=f['plant']
            return np.vstack([f['warm_rates'],np.column_stack([np.hypot(*a[:,7:9].T),abs(a[:,12])])])
        v1,v2=rates(old),rates(z)
        orig,new=old['command'],z['command']
    with np.load(path.with_suffix('.contact.npz')) as taps,np.load(base.with_suffix('.contact.npz')) as before:
        for k in ('load','mu','zone_x','centers'):
            np.testing.assert_array_equal(taps[k][:j+160],before[k][:j+160])
    with path.with_suffix('.control.npz').open('xb') as f:
        np.savez_compressed(f,hold=hold,native=native)
    rec=dict(case=stage,id=sid,files={f.name:sha(f) for f in folder.glob(sid+'.*')})
    with patch.dict(EXTRA,{stage:EXTRA[terrain]}):
        row,replies,wheels=assess(root,root/'隔离',rec,scene,160)
    first=read(base.with_suffix('.json'))
    second=read(path.with_suffix('.json'))
    require(first['tasks']==second['tasks'] and first['events'][:j//10]==second['events'][:j//10],
            'prefix mismatch')
    require(first['result']['min_person_gap_m']==second['result']['min_person_gap_m'] and
            first['result']['trigger_ms']==second['result']['trigger_ms']==600,'crossing mismatch')
    step0=first['feedback'][0]['ms']
    step1=second['feedback'][0]['ms']
    end=min(step0,step1)+200
    require(not orig[j:end//20].any() and not new[j:end//20].any(),'non-zero before matched window')
    key=dict(layout=sid,stage=stage,kd=kd,cap=e['cap'],same_until_ms=j*20,
            base_first_ms=step0,new_first_ms=step1,same_zero_end_ms=end)
    item=dict(**key,base_reason=first['result']['reason'],new_reason=row['reason'],
              base_peak_mm_s=window(v1,end)[0],new_peak_mm_s=window(v2,end)[0],
              base_stop=int(window(v1,end)[2]),new_stop=int(window(v2,end)[2]),
              strict=row['grade_pass'],speed_mm_s=1000*np.linalg.norm(q[29,7:9]),
              accepted=row['accepted'],actions=row['actions'],false_accept=row['false_accept'],
              false_reject=row['false_reject'],trace=row['trace'])
    require(item['speed_mm_s']>135,'no stimulus')
    frames=[]
    for i in range(j,end//20):
        x=dict(**key,ms=20*(i+1))
        for a,r,label in [(q,v1,'base_'),(p,v2,'new_')]:
            speed,spin,ok=window(r,20*(i+1))
            x.update({label+'peak':speed,label+'omega':spin,label+'stop':int(ok),
                      label+'mm_s':np.linalg.norm(a[i,7:9])*1000,
                      label+'rim_spread':np.ptp(a[i,-4:])*108})
        frames.append(x)
    print(item,flush=True)
    return item,frames,replies,rec


def run(root):
    target=root/'隔离'
    target.mkdir()
    fit=read(root/'frozen.json')
    jobs=[]
    scenes={v['id']:v for v in g.gc.unseen()}
    for filename,stage in [('check.json','check'),('extra.json','slow')]:
        (target/stage).mkdir()
        for entry in read(root/filename)['trials']:
            if (entry['stage']==stage and entry['terrain']=='down_band' and entry['kd']==5
                    and entry['id'] in ('P39','P42')):
                jobs.append((root,scenes[entry['id']],entry,fit['selected']))
    require(len(jobs)==4,'regression set')
    write(target/'plan.json',dict(protocol='post-hoc second zero onward, no selection',code=sha(Path(__file__)),
        fit=sha(root/'frozen.json'),jobs=[(e['stage'],e['id'],e['case']) for _,_,e,_ in jobs]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        trials=list(pool.map(local,jobs))
    export(target/'同态对照.csv',[v[0] for v in trials])
    export(target/'逐帧.csv',[x for v in trials for x in v[1]])
    export(target/'回执.csv',[x for v in trials for x in v[2]])
    write(target/'files.json',[v[3] for v in trials])


if __name__=='__main__':run(Path(sys.argv[1]))
