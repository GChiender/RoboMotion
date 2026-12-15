"""Derive all exposure and delivery ticks independently from B/D and the full fresh timing log."""
import json,numpy as np
from s2r_rate.grade import RAW,SETS,PINS,read,source,route,CAM,MS,require

def independent(block):
    require(len(block)==13456 and all(int(r['seq'])==(4473+i)%5301 for i,r in enumerate(block)),'timing block')
    raw=read(RAW/SETS['B'][0]/'同步影像/video2/0000001.jsonl',pin=PINS['video2/0000001.jsonl'])
    data=[json.loads(s) for s in raw.splitlines()][6:]
    t=np.array([r['v4l2_mono_ns'] for r in data])
    dt=np.array([r['board_dequeue_mono_ns'] for r in data])-t
    tr=np.asarray(source()[7:])
    table=route.original(CAM)[7:]
    seen=[]
    last=-20*MS
    for i in range(len(block)):
        cycle,j=divmod(i*2,len(data)-1)
        k=i%len(tr)
        front=int(t[j]-t[0]+cycle*(t[-1]-t[0])+tr[0,0]-tr[0,1])
        rear=front+int(tr[k,1]-tr[k,0])
        q=max(front+int(dt[j]),rear+int(dt[j+1]))
        x=table[k]
        network=x['age_ns']-(x['ready_ns']-x['received_ns'])-int(max(tr[k,2:])-tr[k,0])
        arrival=q+network
        if i==0:origin=arrival
        b=block[i]
        require(arrival-origin==int(b['due_ns']),'measurement arrival')
        last=max(last+20*MS,arrival+int(b['due_latency_ns']))
        seen.append((i+7,front,rear,q,last,x['conversion_ns']))
    require(seen[-2][2]<=900000*MS<seen[-1][2],'duration')
    return seen
