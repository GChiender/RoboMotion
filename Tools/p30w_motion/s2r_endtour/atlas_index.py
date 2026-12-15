"""Record output keys, regression summaries and the active environment."""
from .atlas_sources import HERE,save,write,read,digest
from .atlas import check
from pathlib import Path
from importlib.metadata import version
from itertools import chain
import re,json,sys

def index():
    keys={'场景':'site','候选':'site mode order','逐图':'site','事件':'site mode n','路径':'site mode action_id part',
          '站点':'site mode station','任务':'site mode','分组':'mode','逐类':'family','复查':'site mode'}
    records=[]
    for p in sorted((HERE/'正式').iterdir()):
        pk=''
        n=1
        if p.suffix=='.csv':
            pk=keys[p.stem]
            rows=read(p.parent,p.stem)
            n=len(rows)
            check(n==len({tuple(r[field] for field in pk.split()) for r in rows}),'key')
        elif p.suffix=='.md':
            for link in re.findall(r'\]\((.*?)\)',p.read_text()):
                check((p.parent/link).is_file(),'broken link '+link)
        records.append(dict(path=str(p.relative_to(HERE)),rows=n,primary=pk,bytes=p.stat().st_size,sha256=digest(p)))
    save(HERE,'索引',records)
    write(HERE/'环境.json',dict(python=sys.version.split()[0],libraries={k:version(k) for k in
          ('langgraph','langsmith','pydantic','numpy')},cpu=24,offline=True,workers=1,cuda=False))
    batches=[]
    for name in chain(*(('red'+str(k),'green'+str(k)) for k in range(1,8)),['regression_all']):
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
    write(HERE/'summary.json',dict(batches=batches,final='regression_all'))

if __name__=='__main__':index()
