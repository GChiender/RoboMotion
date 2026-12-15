"""P30W sandbox adapter. The caller advances virtual time and supplies arrival evidence."""
from contextlib import closing
import os
import sqlite3
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

# The complete checkout includes the independent clearance interlock (v3).
_AGENT = Path(__file__).resolve().parents[2] / 'patrol_agent'
_ENV = _AGENT / '.venv/lib/python3.11/site-packages'
# The simulation interpreter and the original LangGraph venv share Python 3.11.
sys.path.insert(0,str(_AGENT))
if str(_ENV) not in sys.path:
    sys.path.append(str(_ENV))
try:
    import engine
    for module in ('engine','interlocks','router','protocol'):
        if Path(sys.modules[module].__file__).resolve() != _AGENT/(module+'.py'):
            raise ImportError('unexpected patrol dependency: '+module)
    if getattr(sys.modules['interlocks'],'CHECKPOINT_VERSION',None)!=3:
        raise ImportError('expected clearance interlock v3')
    from langsmith import tracing_context
finally:
    sys.path.remove(str(_AGENT))

_TARGETS = ('checkpoint','blue_corner','front_desk','elevator')


def _route(counts):
    if (not isinstance(counts,(list,tuple)) or len(counts)!=4 or
            any(type(n) is not int or n<1 for n in counts) or sum(counts)+3>48):
        raise ValueError('expected four positive segment counts and at most 48 actions')
    result=[]
    for i,(target,count) in enumerate(zip(_TARGETS,counts)):
        for _ in range(count - int(i==3)):
            result.append(dict(skill='navigate',target=target))
        result.append(dict(skill='inspect',target=target) if i<3 else dict(skill='return_home'))
    return result


class Dispatch:
    """Use one Engine per simulation. Indices are zero-based. No implicit arrivals."""
    def __init__(self,job_id:str,db_path:str,counts=None):
        self.steps=_route((1,1,1,1) if counts is None else counts)
        self._graph=engine.Engine(dict(version='1.0',mission_id=job_id,robot='P30W',
                                       revision=1,route=self.steps),db_path)
        self._index=0
        self._active=None

    def tick(self,t_ms:int,stopped:bool,person=False,occupied=False,healthy=True,done=False,
             *,error_m=None,error_deg=None,connected=True,visible=True,pose_ok=True,clearance_confirmed=False):
        """Give absolute arrival errors on done and independent range clearance at this tick."""
        event=f't{t_ms}'
        obs=dict(robot='P30W',event_id=event,kind='person' if person else 'obstacle' if occupied else 'corridor',
                 t_ms=t_ms,fresh=healthy,pose_ok=pose_ok,depth_ok=healthy,visible=visible,person=person,
                 occupied=occupied,healthy=healthy,connected=connected,estop=False,stopped=stopped)
        if type(clearance_confirmed) is not bool:
            raise ValueError('expected independent range confirmation or false')
        if clearance_confirmed:
            obs.update(clearance_confirmed=True,clearance_observed_ms=t_ms,
                       clearance_source='corridor_range',clearance_clock='observation')
        proposal=dict(version='1.0',robot='P30W',request_id=f'{self._graph.key}:0:0:{event}',
                      decision='EXECUTE',steps=self.steps)
        tick=dict(obs=obs,models=[dict(name='local_rules',reply=proposal)])
        if type(done) is not bool:
            raise ValueError('boolean arrival pulse required')
        if done:
            if error_m is None or error_deg is None:
                raise ValueError('missing measured arrival errors')
            tick['feedback']=dict(robot='P30W',action_id=self._active or 'unassigned',
                                  success=True,stopped=stopped,error_m=error_m,error_deg=error_deg)
        with tracing_context(enabled=False):
            result=self._graph.step(tick)
        status=result['status']
        if status=='ACCEPTED':
            self._active=result['action_id']
        index=min(result.get('cursor',self._index),len(self.steps)-1)
        self._index=index
        return dict(status=status,reason=result['reason'],index=index,
                    permit=status in ('ACCEPTED','RUNNING'),complete=status=='COMPLETED',
                    action_id=self._active,action=self.steps[index].copy(),effects=result['effects'])

    def snapshot(self,path):
        """Export this local simulation ledger atomically. Never replace an existing file."""
        path=Path(path)
        with TemporaryDirectory(dir=path.parent) as folder:
            tmp=Path(folder)/'events.db'
            with closing(sqlite3.connect(tmp)) as out:
                self._graph.db.backup(out)
                if out.execute('PRAGMA integrity_check').fetchall()!=[('ok',)]:
                    raise ValueError('invalid simulation ledger')
            os.chmod(tmp,0o600)
            os.link(tmp,path)

    def close(self):
        self._graph.close()
