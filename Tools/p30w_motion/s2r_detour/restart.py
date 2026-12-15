"""Offline veto only. A controller-edge clearance reset supersedes older graph credit."""
from s2r_async import preflight
from s2r_rgb.inputs import require


def stale(active,blocked,received,local_since,graph_since):
    return bool(active and blocked and received and graph_since is not None and
                (local_since is None or local_since>graph_since))


class Reconfirm(preflight.Startup):
    def tick(self,t,stopped,**kw):
        monitor=self.run.monitor
        start=monitor.since
        old=self.state['guard'].get('clear_since')
        reset=stale(self.state.get('suspended'),monitor.blocked,kw['clearance_confirmed'],start,old)
        if reset:kw['clearance_confirmed']=False
        result=super().tick(t,stopped,**kw)
        if reset:
            require(not result['permit'] and 'RESUME' not in result['effects'] and
                    self.state['guard'].get('clear_since') is None,'unconsumed clearance')
            result['stale_credit']=[old,start]
        return result
