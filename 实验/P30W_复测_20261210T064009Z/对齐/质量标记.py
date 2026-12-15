"""Mask offline timestamps around documented gaps. No replacement or interpolation."""
import json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
result={}
for name,folder in [('复采',out.parent),('既有150秒',out.parent/'既有150秒')]:
    f=np.load(out/(name+'.npz'),allow_pickle=False)
    t=f['send_ns']
    flags={key:np.zeros(t.shape,dtype=bool) for key in ['near_odd_id','near_can_gap','near_sensor_gap','near_callback_gap']}
    margin=5000000
    def mark(key,start,end):
        flags[key][np.searchsorted(t,start-margin):np.searchsorted(t,end+margin,side='right')]=True
    events=json.loads((folder/'通信/异常帧明细.json').read_text())
    for e in events['events']:
        mark('near_odd_id',e['t_us']*1000,e['t_us']*1000)
    if name=='复采':
        gaps=json.loads((folder/'联采核验.json').read_text())['bus_gaps_start_us_and_width_us']
    else:
        gaps={k:[(start,dur) for start,end,dur in row['gaps_over_3000us'] if dur>5000] for k,row in events['long_gaps'].items() if k[-3:] in ['407','408','400','000']}
    for rows in gaps.values():
        for start,duration in rows:mark('near_can_gap',start*1000,(start+duration)*1000)
    for prefix,limit in [('',4000000),('raw_imu_',10000000),('raw_target_',4000000)]:
        tx=f[prefix+'send_ns']
        for i in np.flatnonzero(np.diff(tx)>limit):mark('near_sensor_gap',tx[i],tx[i+1])
        for i in np.flatnonzero(np.diff(f[prefix+'mono_ns'])>20000000):mark('near_callback_gap',tx[i],tx[i+1])
    ok=f['all_valid'] & (f['err_num']==0).all(axis=1) & (f['state_num']==4096).all(axis=1) & ~np.any(list(flags.values()),axis=0)
    start=ok & (f['sequence_start'] | np.r_[True,~ok[:-1]])
    np.savez_compressed(out/(name+'_mask.npz'),send_ns=t,**flags,keep=ok,start=start)
    with np.load(out/(name+'_mask.npz'),allow_pickle=False) as m:
        assert np.array_equal(m['send_ns'],t) and not (m['keep'] & ~f['all_valid']).any()
        assert start.sum()>0 and ok.sum()>0 and not np.any(ok & np.r_[True,~ok[:-1]] & ~start)
        for e in events['events']:
            assert not np.any(ok & (np.abs(t-e['t_us']*1000)<=margin))
    result[name]=dict(rows=len(t),keep=int(ok.sum()),starts=int(start.sum()),**{k:int(v.sum()) for k,v in flags.items()})
print(json.dumps(result,ensure_ascii=False,indent=2))
