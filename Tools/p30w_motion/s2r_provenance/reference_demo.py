"""Synthetic external clock, stationary position and exposure assumptions. Never measured."""
import json,sys
from pathlib import Path
from .reference_import import frames,save,digest,dump,process

def demo(session,manifest,index,dest):
    _,_,mapped=frames(session,manifest,index)
    keys=['device','capture_id','board_boot_id','host_boot_id','manifest_sha256','index_sha256']
    src=json.loads((dest/'原场/summary.json').read_text())
    meta={k:src[k] for k in keys}
    meta.update(kind='synthetic',source_epoch='demo-only',source_ppm=50,board_ppm=50,
                imu_error_ns=100000,source_error_ns=100000)
    origin=min(r['board_unix_ns'] for r in mapped.values())
    host=min(r['host_rx_mono_ns'] for r in mapped.values())-1_800_000_000
    b=dest/'示例'
    b.mkdir()
    sync=[dict(clock=c,clock_ns=base+i*10**9,host_earliest_ns=host+i*10**9-20000,
               host_latest_ns=host+i*10**9+20000,known_ns=host+i*10**9+50000)
          for c,base in [('source',10**12),('board',origin)] for i in range(-3,540)]
    events=[dict(seq=i,sample_ns=10**12+j,generated_ns=10**12+j+1_000_000,
                 send_ns=10**12+j+2_000_000,host_rx_mono_ns=host+j+3_000_000,
                 x_m=0,y_m=0,yaw_deg=0,valid=1)
            for i,j in enumerate(range(-100_000_000,535_000_000_000,10_000_000))]
    exposures=[dict(camera=c,epoch=e,sequence=s,board_unix_ns=k['board_unix_ns'],
                    exposure_board_ns=k['board_unix_ns'],error_ns=100000)
               for (c,e,s),k in mapped.items()]
    for name,rows in [('sync',sync),('updates',events),('exposure',exposures)]:
        save(b/(name+'.csv'),rows)
    (b/'calibration.txt').write_text('合成演练，无实测位姿和曝光数据。')
    meta['sha256']={k:digest(b/k) for k in ['updates.csv','sync.csv','exposure.csv','calibration.txt']}
    dump(b/'evidence.json',meta)
    print(process(session,manifest,index,dest/'合成',b))

if __name__=='__main__':
    demo(*map(Path,sys.argv[1:]))
