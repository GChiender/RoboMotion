"""Offline extra clear-time credit. Never substitutes any motion or relocalization grant."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import newworld,relay
from s2r_recovery import recheck
from .trial import HERE,sha,require,load

def clear(t,confirmed,suspended,blocked,since):
    return bool(confirmed and (not (suspended and blocked) or (since is not None and t-since>=500)))

original=recheck.observe
def extra_observation(**event):
    return original(**event) and clear(event['t'],True,event['active'],event['blocked'],event['since'])

class Extra(relay.Relay):
    def adapter(self):
        class Additional(super().adapter()):
            def tick(self,t,stopped,**kw):
                m=self.run.monitor
                b=bool(m.blocked)
                s=bool(self.state.get('suspended'))
                u=m.since
                signal=kw['clearance_confirmed']
                kw['clearance_confirmed']=clear(t,signal,s,b,u)
                r=super().tick(t,stopped,**kw)
                r.update(credit=[s,b,u,kw['clearance_confirmed']])
                return r
        return Additional

def pins():
    return {p.name:sha(p) for p in (Path(__file__),Path(recheck.__file__),HERE/'净空计划.md',HERE/'新图/回执.json')}

def design():
    spec=newworld.design()
    require(spec==load(HERE/'新图/设计.json'),'new world data')
    return dict(spec,group='净空',jobs=[x for x in spec['jobs'] if x[3]=='forecast'],delay=pins())

def invoke(root,n,spec):
    with patch.object(relay,'Relay',Extra),patch.object(recheck,'observe',extra_observation):newworld.invoke(root,n,spec)
    require(spec['delay']==pins(),'changed delay')

if __name__=='__main__':invoke(Path(sys.argv[1]),int(sys.argv[2]),design())
