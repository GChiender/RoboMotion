"""Replay SR9/full with frozen C184 SE2. Export both trajectories at 20 ms."""
import json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from s2r_still import real,real_extra
from s2r_still.real import require,sha,fingerprint,free

def main(path):
    real.pins()
    folder=real.HERE/'正式'
    require(sha(real.HERE/'SHA256SUMS')=='e45cfdd0f5de80943d90b82237a82fe077417739ec8873b355c3854fe13f533c','prior')
    for line in (real.HERE/'SHA256SUMS').read_text().splitlines():
        sig,rel=line.split('  ',1);require(sha(real.ROOT/rel)==sig,'source')
    capture=[]
    integrate=real_extra.sim.integrate
    def tap(args,*a,**kw):
        z=integrate(args,*a,**kw)
        capture.append((args['t'],z['history'][::40][:,[4,5,6,3]]))
        return z
    with TemporaryDirectory(dir=path.parent) as p,patch.object(real_extra.sim,'integrate',tap):
        _,info=real_extra.run(Path(p),Path(p))
        require(sha(Path(p)/'补段逐轴.csv')==sha(folder/'补段逐轴.csv'),'simulation mismatch')
        baseline=json.loads((folder/'补段.json').read_text())
        for k in ['state_sha','sensor_sha','mit_sha','se2_sha','start_ns','end_ns','raw_sha','prior']:
            require(info[k]==baseline[k],k)
    c=real_extra.archive()
    (ct,cq),=capture
    key,d,args,_=next(free.source(free.CHECK))
    require(key=='D12','D12')
    z=free.original(key,'full')
    np.testing.assert_array_equal(z['t'],args['t'])
    ref,=[x for x in real.load_rows(folder/'时钟.csv') if x['sequence']=='D12']
    for k,col in [('sim_sha','x'),('mit_sha','mit'),('se2_sha','shaped')]:
        require(fingerprint(z[col])==ref[k],'D12 '+k)
    require(not path.exists(),'scratch collision')
    np.savez(path,C184_t=ct,C184_q=cq,C184_it=c['raw_imu_send_ns'],C184_iq=c['raw_imu'][:,6:10],
             D12_t=z['t'],D12_q=z['x'][:,[4,5,6,3]],D12_it=d['raw_imu_send_ns'],D12_iq=d['raw_imu'][:,6:10])
    print('Verified SR9/full, C184 and D12',len(ct),len(z['t']))

if __name__=='__main__':main(Path(sys.argv[1]))
