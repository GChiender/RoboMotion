from pathlib import Path
from unittest.mock import patch
import sys
from s2r_detour import experiment as exp
from s2r_dispatch import proof
from s2r_watch.evaluate import load

def reproduce(out,site='N412',name='avoid_later12'):
    cfg,model=exp.design()
    root=out/'case'
    exp.e.previous.sim.tx.prepare(root/name/'lookout/mask/alert',cfg['maps'])
    old=proof.Graph.tick
    rows=[]
    def observe(self,t,stop,**kw):
        m=self.run.monitor
        rec=dict(t=t,stop=stop,blocked=m.blocked,pending=m.block_at,since=m.since,local_ok=m.releasable(t),
                 held=self.state.get('suspended'),graph_since=self.state['guard'].get('clear_since'),
                 clearance=kw['clearance_confirmed'],failure=m.fault,site=site,name=name)
        rows.append(rec)
        try:
            result=old(self,t,stop,**kw)
            rec.update(action=result['status'],permit=result['permit'],effects=result['effects'],proof=result['proof'])
            return result
        except ValueError as err:
            rec.update(action='ABORT',error=str(err))
            raise
    with patch.object(proof.Graph,'tick',observe):
        try:exp.job((root,model,cfg,site,name,'lookout'))
        except ValueError as err:
            if str(err)!='unverified resume':raise
        else:raise ValueError('failure did not reproduce')
    exp.missions.write(out/'复现.json',rows)
    for x in rows[-20:]:print(*[x[k] for k in ['t','blocked','since','local_ok','held','graph_since','clearance','action']])
if __name__=='__main__':reproduce(Path(sys.argv[1]),*sys.argv[2:])
