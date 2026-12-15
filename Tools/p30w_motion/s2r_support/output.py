"""Project the simulated observations and no real values onto the clock grid."""
import numpy as np
from s2r_response.drive_math import RATIO,LEG,MS,index,components,require
from .torque import feature_set,replay
from .torque_audit import stream


def latch(t,v,step):
    require(t.dtype.kind=='i' and v.dtype.kind=='i' and len(t) and len(v) and step>0 and
            np.all(np.diff(t)>0) and np.all(np.diff(v)>0),'timestamp order')
    k=t.searchsorted(v,'right')-1
    require(k[0]>=0 and np.max(v-t[k])<step,'no recent sample')
    return k



def render(state,t,mit,x,model):
    require(state.shape==(len(t),16,2) and mit.shape==(len(x),16,6),'only simulated values')
    k=index(x,t[64:],5*MS)
    q,v=np.moveaxis(state[64:],-1,0)
    old=state[63:-1,:,1]
    p,z=components(mit[k],q,v,old)
    w=components(mit[k-1],q,v,old)[0]-p
    data=dict(state=state,t=t[64:],t0=t,x=x,u=mit,p=p,z=z,w=w)
    data['features'],data['active'],data['age']=feature_set(data)
    output=replay(data,model['prior'],model['history'])
    np.testing.assert_allclose(output['history'],stream(t,state,x,mit,model['history']),rtol=0,atol=1e-11)
    return dict(five=p*RATIO,prior=output['prior'],history=output['history'])
