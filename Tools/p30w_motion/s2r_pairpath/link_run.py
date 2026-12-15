"""Offline reproduction. Only metadata and numeric packet timestamps enter the outputs."""
import sys,json,csv
from pathlib import Path
from collections import defaultdict
from .link_source import SETS,PINS,BOARD,HOST,HOST_C,imu,camera,same_epoch
from .link_stream import analyse,record
from .link_replay import replay,FILES
from .link import M,require
import numpy as np


def inspect(provider):
    tables=defaultdict(list)
    sources={}
    for label in 'DSPC':
        streams=camera(label)
        sources[label]=dict(folder=SETS[label][0],meta=SETS[label][1],imu_events_session=PINS[label],
                            recorder=HOST_C if label=='C' else HOST,board=BOARD)
        for name,data,tr,masks,event,raw in same_epoch(label,streams,provider(label)):
            print(name,len(data),flush=True)
            p=analyse(data,tr)
            record(name,p,data,raw,masks,tables)
            if name=='D1':
                replay(data,p,masks,event,tables)
            front,rear=raw
            tables['打点'].append(dict(stream=name,front_frames=len(front),rear_frames=len(rear),
                pairs=len(data),front_without_rear=len(front)-len(data),rear_without_front=len(rear)-len(data),
                imu_packets=len(tr[2]),max_imu_rx_gap_ms=np.diff(tr[2][:,1]).max()/M,
                driver='board_uvc.py 45-49',dequeue='board_uvc.py 50',copy='board_uvc.py 53',
                transmit='board_uvc.py 56-58',received='record_uvc.py 43-44',write='record_uvc.py 58-61'))
    return tables,sources


def emit(out,provider=imu):
    out.mkdir(parents=True,exist_ok=True)
    require(not any(out.iterdir()),'refuse reuse')
    tables,sources=inspect(provider)
    for name,rows in tables.items():
        with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    result=dict(offline=True,new_inference=False,host_board_clock_synced=False,independent_physical_validation=False,
                sources=sources,prior=FILES,path=tables['到达下界'],replay=tables['D预算'],prior_check=tables['D映射检查'],clock_check=tables['时钟冲突'])
    with (out/'汇总.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    emit(Path(sys.argv[1]))
