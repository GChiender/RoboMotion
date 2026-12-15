import csv
import json
import sys
from pathlib import Path
from s2r_transfer.sessions import MS,BASE,require,sha,URDF,SHA
from .coast_source import trials
from .coast_analyze import analyze

def run(catalog,out):
    cat=json.loads(catalog.read_bytes())
    require(sha(URDF)==SHA and all(sha(BASE/p)==h for p,h in cat['sha256'].items()),'catalog lock')
    counters={'D':4,'C':0}
    lock={}
    trial=trials(lock)
    rows={'自动':list(trial.values()),'动作':[],'16轴':[],'时钟':[],'分窗':[],'副本':[]}
    for rec in cat['pulses']:
        s=rec['session']
        counters[s]+=1
        key=s+str(counters[s])
        print(key,rec['on'])
        if rec['off']-rec['on']<1000*MS or rec['bound']-rec['off']<700*MS:
            rows['动作'].append(dict(key=key,grade='短脉冲',**rec))
            continue
        analyze(key,rec,trial.get(rec['on'],{}),rows,lock)
        print(rows['动作'][-1])
    for k,data in rows.items():
        with (out/(k+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,list(dict.fromkeys(name for item in data for name in item)))
            writer.writeheader()
            writer.writerows(data)
    (out/'补充来源.json').write_text(json.dumps(lock,ensure_ascii=False,sort_keys=True,indent=2))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
