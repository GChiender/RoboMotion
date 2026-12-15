"""Read-only checks after simulation. CSV and in-memory SQLite only."""
import csv,sys
import json
from pathlib import Path
import sqlite3
import numpy as np
from s2r_impact.archive_local import b
from s2r_frontier.bundle import table

root=Path(__file__).resolve().parent
folder=root/'正式'
for p in sorted(folder.iterdir()):
    b.inspect_sim(p)
    if p.suffix in ('.csv','.json'):
        assert p.read_bytes()==((Path(sys.argv[1]) if len(sys.argv)>1 else root/'重算')/p.name).read_bytes()
data={}
cx=sqlite3.connect(':memory:')
for i,(k,n) in enumerate(json.loads((folder/'摘要.json').read_text())['rows'].items()):
    p=folder/(k+'.csv')
    with p.open(encoding='utf-8-sig') as f:
        data[k]=list(csv.DictReader(f))
    assert table(cx,p,'gait'+str(i))[0]==len(data[k])==n
    print(k,n)
assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
for source in data['输入']:
    clip=source['clip']
    def subset(k):
        return [r for r in data[k] if r['clip']==clip]
    raw=subset('原始')
    for field in ('q','u'):
        by_axis,by_mode=[np.array([float(r['rmse']) for r in raw if r['signal']==field and r['kind']==kind]) for kind in ('axis','mode')]
        assert len(by_axis)==len(by_mode)==4
        np.testing.assert_allclose(np.linalg.norm(by_axis),np.linalg.norm(by_mode)*2)
    signal=subset('同刻')
    t=np.arange(len(signal))*5
    np.testing.assert_array_equal(t,[int(r['elapsed_ms']) for r in signal])
    np.testing.assert_array_equal(t*1000000+int(source['on_ns']),[int(r['board_ns']) for r in signal])
    assert int(signal[-1]['board_ns']) < int(source['off_ns']) <= int(signal[-1]['board_ns'])+5000000
    for line in subset('相位诊断'):
        if line['channel']!='all4':continue
        edges=[r for r in subset('逐周期') if r['reference']==line['reference'] and r['lag_ms']]
        left,right=np.array([(int(r['real_ms']),int(r['sim_ms'])) for r in edges]).T
        fit=(t>=left[0])&(t<=left[-1])
        assert fit.sum()==int(line['n'])
        ref,sim=[np.array([[float(r['_'.join((s,line['signal'],mode))]) for mode in ('common','front','left','diag')] for r in signal]) for s in ('real','sim')]
        for mode,look in [('raw',t[fit]),('initial',t[fit]+right[0]-left[0]),('posthoc',np.interp(t[fit],left,right))]:
            assert look[0]>=0 and look[-1]<=t[-1]
            h=(look//5).astype(int)
            y=sim[h]
            if line['signal']=='q':
                y=y+(look-5*h)[:,None]/5*(sim[h+1]-y)
            aggregate=np.sqrt(np.mean(np.sum((ref[fit]-y)**2,axis=1)))
            np.testing.assert_allclose(aggregate,float(line[mode+'_rmse']),rtol=1e-10)
print('inspection, repeat, SQLite, timestamps, axis energy and aggregate scores OK')
