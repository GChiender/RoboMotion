"""Handle a real offline task graph denial before the first proposal is requested."""
from pathlib import Path
from unittest.mock import patch
import sys,json
from s2r_dispatch import proof
from . import route
from .route import require,sha


class Refusal(proof.Graph):
    def tick(self,t,stopped,**kw):
        s=self.run
        m,cam=s.monitor,s.camera
        if self.last is not None or not m.fault:
            return super().tick(t,stopped,**kw)
        require(t==0 and not self._active and not kw['done'],'initial fault')
        obs=proof.local(None,self.site,t)
        obs.update(robot='P30W',event_id='t0',kind='obstacle',t_ms=t,
                   fresh=False,pose_ok=False,depth_ok=False,connected=m.connected,estop=False,
                   stopped=bool(stopped),person=kw['person'],healthy=False)
        with proof.dc.dispatch.tracing_context(enabled=False):
            z=self._graph.step(dict(obs=obs,models=[]))
        self.state=json.loads(self.g.db.execute('select state from sessions where mission=?',(self.g.key,)).fetchone()[0])
        require(z['status']=='REVIEW' and 'STOP' in z['effects'] and 'model' not in z and
                self.state['cursor']==0 and not self.state['active'],'unexpected task')
        self.last=t
        s.attempts=[]
        return dict(status=z['status'],reason=z['reason'],index=0,permit=False,complete=False,
                    action_id=None,action=self.steps[0].copy(),effects=z['effects'],proof='no_start',
                    current_clear=False,range_ms=cam.extra.stamp,observation=list(cam.observed),
                    observed_peak=m.peak,observed_spin=m.spin,observation_gz=cam.gz,old_action=None)


def one(job):
    with patch.object(proof,'Graph',Refusal):
        return route.run(job)


def main(cam,maps,dest,workers,part):
    route.mission.offline()
    require(sha(maps)==route.mission.MAPS and part in ('speed','fault'),'plan')
    configs=([(p,'normal') for p in route.PROFILES if p!='goal'] if part=='speed'
             else [('goal',f) for f in route.FAULTS])
    dest.mkdir()
    for p,_ in configs:(dest/p).mkdir(exist_ok=True)
    jobs=[(dest/p,cam,maps,s,d,p,e) for p,e in configs for s in route.IDS for d in route.mission.DYNAMICS]
    script=Path(__file__)
    route.write(dest/'inputs.json',dict(part=part,plan=sha(route.PLAN),maps=sha(maps),data=route.MANIFEST,
          files={p.name:sha(p) for p in [script,Path(route.__file__),script.with_name('lease.py'),
                 script.with_name('schedule.py'),route.mission.HERE]},jobs=[job[3:] for job in jobs]))
    with route.ProcessPoolExecutor(workers) as pool:results=list(pool.map(one,jobs))
    route.write(dest/'results.json',results)


if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]),sys.argv[5])
