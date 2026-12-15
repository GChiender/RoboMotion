"""Independent local audit of edge tables and time support."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np


def run(path):
    def rows(name):
        with (path/(name+'.csv')).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
    manifest=json.loads((path/'回执.json').read_text())
    assert len(manifest['outputs'])==21
    for p,h in manifest['outputs'].items():assert hashlib.sha256((path/p).read_bytes()).hexdigest()==h
    compare=rows('逐轴')
    stamps=rows('切换')
    impulses=rows('干预')
    assert len(compare)==128 and len(rows('边沿'))==256 and len(stamps)==8 and len(impulses)==136
    assert all(r['real_status']==r['sim_status']=='ambiguous_command' and r['timing_pair']=='0' for r in compare)
    for item in stamps:
        event=item['event']
        with np.load(path/(event+'_real.npz')) as x,np.load(path/(event+'.npz')) as y:
            assert x['imu_ns'][0]<x['zero']<x['release']<x['imu_ns'][-1]-300_000_000
            assert x['zero']==int(item['se2_ns']) and x['release']==int(item['mit_ns'])
            assert np.all(np.diff(x['heart'],axis=0)%200==1)
            assert not x['se2'][x['se2_ns']>=x['zero']].any()
            z=x['se2_ns'].searchsorted(x['zero'])
            assert x['se2'][z-1,2]!=0
            block=[r for r in compare if r['event']==event]
            for sign,clock,tape,at in [('real',x['mit_ns'],x['mit'],x['release']),('sr9',y['tick'],y['mit'],y['edge'])]:
                k=clock.searchsorted(at)
                assert (tape[k-1,-4:,4]==3).all() and (tape[k,-4:,4]==5).all() and not tape[k,-4:,1].any()
                d=tape[k]-tape[k-1]
                a=np.r_[d[:12,0],d[12:,1]]
                np.testing.assert_array_equal(a,[float(r[sign]) for r in block])
                assert int(item[sign+'_trigger'])==int(max(abs(a[:4]))>=.2)
                changed=np.any(np.diff(tape[:k],axis=0)!=0,axis=2)
                assert changed[clock[1:k]>=at-30_000_000].any(axis=0).all()
            sim=y['branch']
            np.testing.assert_array_equal(sim[0],y['x'][200:801])
            for j,lag in enumerate(y['delay']):
                np.testing.assert_array_equal(sim[j+1,:lag+1],sim[0,:lag+1])
            np.testing.assert_array_equal(sim[17,:9],sim[0,:9])
    print('verified eight raw and SR9 switches, 128 pairs, 136 simulated changes')


if __name__=='__main__':run(Path(sys.argv[1]))
