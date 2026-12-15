"""Index retained evidence and unit logs from the original run."""
from .motion_run import HERE,save,write,read,sha,check,mj,np,json,sys
from pathlib import Path
from itertools import chain
import re

def index():
    row='key lead arm'
    cohort='phase group lead arm'
    keys={'C组':row,'沉降C组':row,'D9':'phase lead arm','前窗扫描':'key lead mm',
        '回放':row,'沉降回放':row,'垂直动量':row,'支撑估计':row,'已知支撑':row+' window',
        '起点前':'key lead n axis','轮地':row+' leg','逐轴':row+' axis','沉降逐轴':row+' axis',
        '支撑汇总':cohort,'自检汇总':'group lead arm','汇总':cohort,'逐轴汇总':cohort+' axis',
        '范围':'key lead','范围汇总':'group lead arm','范围逐轴':'group lead arm axis'}
    results=[]
    for p in sorted((HERE/'正式').iterdir()):
        pk=''
        n=1
        if p.suffix=='.csv':
            pk=keys[p.stem]
            rows=read(p)
            n=len(rows)
            check(n==len({tuple(r[field] for field in pk.split()) for r in rows}),'duplicate index')
        results.append(dict(relative=str(p.relative_to(HERE)),rows=n,primary=pk,bytes=p.stat().st_size,sha256=sha(p)))
    save(HERE/'索引.csv',results)
    write(HERE/'环境.json',dict(python=sys.version.split()[0],mujoco=mj.__version__,numpy=np.__version__,
          cpu='24-27',cuda=False,max_workers=4,threads_per_worker=1,offline=True))

def summary():
    batches=[]
    for name in chain(*(('red'+str(k),'green'+str(k)) for k in range(1,9)),
        ('regression_own','regression_all','regression_dynamics','regression_brake')):
        p=Path((HERE/(name+'.log')).read_text().strip())
        run=json.loads((p/'run.json').read_text())
        stderr=(p/'stderr.log').read_text()
        count=int(re.search(r'Ran (\d+) tests?',stderr).group(1))
        passed=len(re.findall(r'^test.* \.\.\. ok$',stderr,re.M))
        totals={k:int(v) for k,v in re.findall(r'(failures|errors|skipped)=(\d+)',stderr)}
        if run['phase']!='red':check(count==passed and not totals and not run['returncode'],name)
        else:check(run['returncode']!=0,name)
        batches.append(dict(name=name,phase=run['phase'],ran=count,passed=passed,
              failures=totals.get('failures',0),errors=totals.get('errors',0),skipped=totals.get('skipped',0),
              loader_error='_FailedTest' in stderr,evidence=str(p.relative_to(HERE))))
    write(HERE/'summary.json',dict(batches=batches,latest=['regression_all','regression_dynamics','regression_brake']))

if __name__=='__main__':
    summary()
    index()
