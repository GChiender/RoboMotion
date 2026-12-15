"""Cross-check the whole duration of applied differential commands."""
from pathlib import Path
import sys
import numpy as np
from .proof import read,sha,save,require

def review(source,out):
    runs=read(out/'积分.csv')
    results=[]
    for mode,phase in [('pulse','逐拍'),('predict','预测')]:
        rows={(r['site'],r['kind'],r['trace']):r for r in runs if r['strategy']==mode}
        events=read(out.parent/phase/'补偿.csv')
        for item in events:
            row=rows[item['site'],item['kind'],item['trace']]
            path=source/row['source']
            require(sha(path)==item['trace'],'trace')
            i,j=int(item['actuated']),int(item['last'])+1
            require(0<=i<j<=int(item['clipped_end']),'window')
            with np.load(path) as z:
                ob=z['observations'][i:j]
                require(len(ob)==j-i and not z['command'][i:j].any() and not ob[:,7].any(),'zero or block')
                steps=ob[:,1].astype(int)+1
                step=int(item['step'])
                require(steps[0]==step and np.all((steps==step)|(steps==step+1)),'step order')
                results.append(dict(mode=mode,site=item['site'],plan=row['plan'],kind=item['kind'],
                    trace=item['trace'],trigger_step=step,last_step=int(steps[-1]),
                    start_ms=i*20,until_ms=j*20,next_ms=int((steps!=step).sum())*20))
    save(out,'跨步',results)
    for mode in ('pulse','predict'):
        vals=[r['next_ms'] for r in results if r['mode']==mode]
        print(mode,len(vals),sum(v>0 for v in vals),sum(vals),max(vals))
if __name__=='__main__':review(*map(Path,sys.argv[1:3]))
