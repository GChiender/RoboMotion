"""Keep the no-provider, not-stopped branch visible after the first REVIEW."""
from contextlib import nullcontext
from pathlib import Path
import json,sys
from unittest.mock import patch
import numpy as np
from s2r_dispatch import proof
from . import ground as g, ground_stress
from .cold import Refusal
from s2r_dispatch.collate import csv_out,require,sha,load


class Startup(Refusal):
    def tick(self,t,stopped,**kw):
        ctx=self.run
        m,cam=ctx.monitor,ctx.camera
        if self.last is not None or m.fault or stopped:
            return super().tick(t,stopped,**kw)
        require(t==0 and not self._active and not kw['done'] and not m.stop,'initial')
        now=bool(cam.clear and not cam.visual['block'] and not m.blocked)
        obs=proof.local(proof.example(self.site,t) if now else None,self.site,t)
        obs.update(robot='P30W',event_id='t0',kind='corridor' if now else 'obstacle',t_ms=t,
                   fresh=True,pose_ok=True,depth_ok=True,connected=m.connected,estop=False,
                   stopped=False,person=kw['person'],healthy=True)
        fallback='local_timeout' if self.mode=='hybrid' else 'normal'
        models=proof.dc.providers(self.mode,fallback,self.g.key,self.steps)
        with proof.dc.dispatch.tracing_context(enabled=False):
            z=self._graph.step(dict(obs=obs,models=models))
        self.state=json.loads(self.g.db.execute('select state from sessions where mission=?',(self.g.key,)).fetchone()[0])
        require(z['status']=='REVIEW' and z['reason']=='not_stopped' and 'model' not in z
            and 'STOP' in z['effects'] and 'ALERT' in z['effects'] and self.state['cursor']==0
            and not self.state['active'],'bad startup')
        self.last=t
        ctx.attempts=[]
        m.trip(z['reason'])
        return dict(status=z['status'],reason=z['reason'],index=0,permit=False,complete=False,
                    action_id=None,action=self.steps[0].copy(),effects=z['effects'],proof='not_stopped',
                    current_clear=now,range_ms=cam.extra.stamp,observation=list(cam.observed),
                    observed_peak=m.peak,observed_spin=m.spin,observation_gz=cam.gz,old_action=None)


def repeat(job):
    src,dest,surface,site,rule=job
    (dest/surface/rule).mkdir(parents=True,exist_ok=True)
    stress=surface=='SDW'
    before=src/('横穿压力' if stress else '启动复核')/surface/rule/(site+'_sr9_hybrid_normal')
    reference=load(before/'启动.json')
    with (ground_stress.experiment() if stress else nullcontext()),patch.object(proof,'Graph',Startup):
        data=g.verify(src/'横穿压力' if stress else src)
        g.one((dest,data[site],site,surface,'sr9',rule))
    folder=dest/surface/rule/before.name
    record=load(folder/'case.json')
    base=folder/record['name']
    log=load(base/'review.json')
    require(not record['attempts'] and not log['replies'] and not log['restarts'] and
        log['events'][0]['reason']==reference['reason'] and
        all(r['status']=='REVIEW' and not r['permit'] and 'STOP' in r['effects'] for r in log['events']),'review')
    with np.load(base/'trace.npz') as z,np.load(before/'启动.npz') as old:
        require(sha(before/'启动.npz')==reference['observations'],'old trace')
        np.testing.assert_array_equal(z['warm'],old['full'][39::40])
        require(not z['requested'].any() and not z['command'].any(),'post-veto')
        q=z['plant']
        mm=np.linalg.norm(q[:,:2]-z['warm'][-1,:2],axis=1)*1000
        return dict(site=site,surface=surface,rule=rule,initial=log['events'][0]['reason'],end=log['reason'],attempts=len(record['attempts']),
            nonzero=int(np.count_nonzero(z['command'])),duration_ms=len(q)*20,peak_mm=max(mm),
            terminal_mm=mm[-1],max_v_mm_s=max(np.hypot(q[:,7],q[:,8]))*1000,
            terminal_stop=int(log['events'][-1]['stop']),trace=record['npz'])


def main(src,dest):
    g.d.offline()
    dest.mkdir()
    jobs=[(src,dest,surface,s,rule) for surface in ('DW','SDW') for s in g.rooms()
          if surface=='DW' or s in ('P81','P84') for rule in ('base','xyz')]
    with g.ProcessPoolExecutor(4) as pool:rows=list(pool.map(repeat,jobs))
    csv_out(dest/'启动跟踪.csv',rows)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
