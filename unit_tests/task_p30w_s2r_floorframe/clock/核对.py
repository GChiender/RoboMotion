"""Read-only verification of both recomputations and original stream correspondences."""
import sys,json,sqlite3,math
from pathlib import Path
import numpy as np
from s2r_frontier.bundle import table
from s2r_impact.archive_local import b
from s2r_hipphase.source import read,sha
from s2r_floorframe.clock_scan import PRIOR,PIN,ROOT
from s2r_floorframe.clock_events import LONG,g,light
from s2r_floorframe.clock_b import lateral,NAMES,BASE,SHA,URDF
root=Path(__file__).resolve().parent
folder=root/'正式';replica=Path(sys.argv[1]) if len(sys.argv)>1 else root/'重算'
cx=sqlite3.connect(':memory:')
data={}
assert __debug__ and sha(URDF)==SHA and sha(PRIOR)==PIN
for i,p in enumerate(sorted(folder.iterdir())):
    assert p.suffix in ('.json','.csv','.md')
    b.inspect_sim(p)
    if p.suffix!='.md':assert p.read_bytes()==(replica/p.name).read_bytes()
    if p.suffix=='.csv':
        n=table(cx,p,'clock'+str(i))[0]
        data[p.stem]=read(p)
        assert len(data[p.stem])==n
        print(p.stem,n)
info,chain,twin=[json.loads((folder/(f+'来源.json')).read_text()) for f in ['整场','事件','双订阅']]
assert info['parent']==PIN and info['plan']==sha(root/'plan.md') and info['urdf']==SHA
assert {f:len(data[f]) for f in chain['tables']}==chain['tables']
for files in (chain['inputs'],twin['inputs']):
    for f,h in files.items():assert sha(BASE/f)==h
for f,h in chain['legacy'].items():assert sha(ROOT/f)==h
assert sum(map(len,data.values()))==1189 and cx.execute('pragma integrity_check').fetchall()==[('ok',)]
assert len(set(x['sha256'] for x in data['早期文件']))==50
for row in data['早期文件']:assert sha(BASE/row['raw'])==row['sha256']
assert all(int(r['target_fields'])==1 and r['cmd_nonzero']==r['pad_nonzero']=='0' for r in data['早期采集'])
for r in data['分发']:
    assert int(r['exact'])+int(r['ambiguous'])+int(r['unmatched'])==int(r['included'])
    assert int(r['distinct'])+int(r['reuse'])==int(r['exact'])
for q in data['整场']:
    axes=[r for r in data['单轴'] if r['span']==q['span']]
    assert len(axes)==16 and sum(int(r['one']) for r in axes)==int(q['single'])
    assert q['solo']==q['isolated']=='0' and all(r['isolated']==r['solo']=='0' for r in axes)
assert sum(int(x['target']) for x in data['整场'])==8330439
assert sum(int(x['cmd']) for x in data['整场'])==529205
obs={x['event']:x for x in data['动作链']}
assert len(obs)==22
r,segments=lateral()
assert list(map(list,segments))==chain['b_spans']
for key,on,off in segments:
    x=obs[key];assert int(x['on'])==on and int(x['off'])==off
    mt=r['raw_target_send_ns']
    low,high=mt.searchsorted([on,off])
    active=r['raw_target'][low:high,3::4,4]==3
    assert active.all(1).sum()==int(x['kd3'])
    idx=low+np.flatnonzero(active.all(1))
    assert len(idx)>0 and (np.diff(idx)==1).all() and mt[idx[0]]==int(x['enter'])
    assert mt[idx[-1]+1]<off and (mt[idx[-1]+1]-mt[idx[0]])/1e6==float(x['kd3_in_cmd_ms'])
    for y in data['轴窗']:
        if y['event']!=key or not y['first_ns']:continue
        j=NAMES.index(y['axis']);jt=r['send_ns']
        assert j%4==3 and y['channel']=='dq'
        i=jt.searchsorted(int(y['first_ns']))
        assert jt[i+2]==int(y['confirm_ns']) and (jt[i-1]-int(x['enter']))/1e6==float(y['lo_ms'])
        v=(r['dq'][i:i+3,j]-float(y['base']))*np.sign(float(y['step_nm']))
        assert np.all(v>=float(y['threshold']))
    assert chain['b_frame_first']>off
assert all(float(x['sample_lo_ms'])<0<float(x['sample_hi_ms']) for x in data['手柄'])
with np.load(light.SOURCE) as z:
    pad=list(map(json.loads,light.PAD.read_text().splitlines()))
    pt=np.array([x['board'] for x in pad])
    p=np.array([[x['x'],x['y'],x['yaw']] for x in pad])
    t=z['raw_cmd_send_ns'];x=z['raw_cmd']
    use=(t>=pt[0])&(t<=pt[-1])
    for delay in (0,1,8_000_000,17_652_834,17_652_835):
        u=p[pt.searchsorted(t[use]-delay,'right')-1]
        assert np.any(u!=x[use],axis=1).sum()==int(delay>17_652_834)
for v in data['双订阅']:
    opposite=next(r for r in data['双订阅'] if r['event']==v['event'] and r['lane']==v['lane'] and r['subscriber']!=v['subscriber'])
    assert opposite['wire_hash']==v['wire_hash'] and opposite['matched']==v['matched']
    assert int(v['behind'])+int(opposite['behind'])+int(v['same'])==int(v['matched'])
    if int(v['max_packets'])>0:assert int(v['later'])>int(v['at']) and int(v['later_arrival'])<int(v['before_ns'])
for x in data['双订阅轴窗']:
    assert math.isclose(float(x['main_ms'])-float(x['direct_ms']),float(x['feedback_skew_ms'])-float(x['cmd_skew_ms']),abs_tol=1.e-9)
frames=data['可见时刻']
for event in (*LONG,*g.FILES):
    for cam in ('video0','video2'):
        for offset in ('0','11'):
            times={r['point']:r for r in frames if r['event']==event and r['cam']==cam and r['shift']==offset}
            assert 'MIT' in times
            if event!='D1L':assert times['MIT']['seq']==times['edge']['seq']
print('13 CSV, 1189 rows, 3 JSON, byte replay, SQLite integrity, telemetry SHA, clocks and B confirmations OK')
