"""Optional one-thread elapsed cost. Run after a successful verify; times vary."""
from collections import defaultdict
from time import perf_counter_ns,thread_time_ns
import sys
import numpy as np
from .tiles import cells,change,score,detect
from .tiles_source import setup,sources,image,HERE,MODES
from s2r_interleave.repeat_real import resize
from s2r_interleave.repeat_sim import rows,check,digest
from .tiles_run import THRESHOLD

def measure():
    setup()
    folder=HERE/'正式'
    check(digest(folder/'阈值.csv')==THRESHOLD,'B thresholds')
    limits={r['mode']:tuple(float(r[c]) for c in ['median_limit','local_limit']) for r in rows(folder/'阈值.csv')}
    expected={(r['stream'],r['mode'],int(r['last'])):(float(r['median']),float(r['local']),int(r['reason']))
              for r in rows(folder/'连续三帧.csv')}
    times=defaultdict(list)
    for group,section,table in sources():
        prev={};edge={}
        for j,meta in enumerate(table):
            _,im=image(group,meta)
            for mode in (MODES if j%2==0 else MODES[::-1]):
                start=perf_counter_ns()
                c=thread_time_ns()
                current=cells(im if mode=='raw' else resize(im),mode)
                if j:
                    delta=change(prev[mode],current)
                    if j>1:
                        scores=score(edge[mode],delta)
                        flag=detect(scores,limits[mode])
                    edge[mode]=delta
                prev[mode]=current
                cpu=thread_time_ns()-c
                wall=perf_counter_ns()-start
                if j>1:
                    check(expected.pop((group,mode,meta['seq']))==(*scores,flag),'online score')
                    times[group[0],mode].append([cpu/1e6,wall/1e6])
    check(not expected,'incomplete replay')
    print('session mode count cpu_p50 cpu_p95 elapsed_p50 elapsed_p95 elapsed_p99 elapsed_max')
    for (g,m),t in times.items():
        a=np.array(t)
        print(g,m,len(t),*np.percentile(a[:,0],[50,95]),*np.percentile(a[:,1],[50,95,99,100]))
if __name__=='__main__':
    measure()
