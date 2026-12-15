"""Reproduce D7 contact evidence from frozen local input. No device access."""
from pathlib import Path
import json,sys
from s2r_gapstudy.isolate_run import output,raw
from .contact_trace import source,profile,CASES,PIN,STEP,MS,require,real,mj,np
from .contact_score import spans,summary,trace,measure
from .contact_proxy import proxy,offsets

def run(dest):
    data=source()
    grid=data[3]
    summary_rows,events,details,cut=[],[],[],[]
    prox=proxy(data,'observed',None)
    static=offsets(data)
    print('static',static)
    for case in CASES:
        z=profile(data,case)
        events.extend(spans(case,z,grid[0]))
        row=summary(case,z,data[-2],grid[0],events)
        summary_rows.append(row)
        if case in ('native','both','legs','wheels'):prox+=proxy(data,case,z)
        details.extend(trace(case,z))
        cut.extend(measure(case,z,a,b) for a,b in [(200,600),(600,1000),(1000,1400),(1400,1800),(1800,2200),(200,2200),(2000,2200),(2200,2400)])
        print(case,row['tilt15_ms'],row['other_ms'],row['one_or_less_load10'],flush=True)
    config=dict(device=raw.DEVICE,urdf=raw.SHA,previous=PIN,grid_ns=int(STEP),start_ns=int(grid[0]),
                se2_ns=int(data[-1]),mujoco=mj.__version__,numpy=np.__version__,
                source_steps=len(data[1]['t'])*40,replay_steps=sum(q['steps'] for q in summary_rows),
                independent=False,hardware=False)
    dest.mkdir(parents=True,exist_ok=False)
    for label,items in [('摘要',summary_rows),('低载与离地',events),('百毫秒',details),('分窗',cut),('几何代理',prox),('初态偏置',static)]:
        output(dest,label,items)
    (dest/'来源.json').write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
    from .contact_report import report
    report(dest,summary_rows,events,details,cut,prox,config,static)

if __name__=='__main__':run(Path(sys.argv[1]))
