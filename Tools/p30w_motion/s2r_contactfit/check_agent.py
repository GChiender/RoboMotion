"""Re-execute the archived hybrid baseline with the offline GPTAgent proposal path."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,subprocess,tempfile,shutil
from s2r_horizon import patrol as a
from s2r_horizon.tail import csv_out,read,require,m


def run(job):
    site,d=job
    script=Path(a.__file__).with_name('patrol.sh')
    with tempfile.TemporaryDirectory(prefix='dispatch-'+site+'-') as scratch:
        proc=subprocess.run([str(script),site,'GPTAgent','原策略'],env={**os.environ,'TMPDIR':scratch},
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if proc.returncode not in (0,3):raise RuntimeError(site+' '+proc.stdout[-1000:])
        case,=Path(scratch).glob('p30w-offline-*/验收.json')
        result=m.load(case)
        require(proc.returncode==(0 if result['status']=='完成' else 3),'status')
        q=result['summary']
        tr,=case.parent.rglob('trace.npz')
        require(q['trace']==m.sha(tr),'trace')
        target=d/site
        target.mkdir()
        # A matching physical trace already has one copy in the hybrid archive.
        for name in ['验收.json','actions.npz','result.json','panel.jsonl']:
            item,=case.parent.rglob(name)
            shutil.copyfile(item,target/name)
        if not result['matching']:shutil.copyfile(tr,target/tr.name)
        print(site,q['reason'],result['matching'],flush=True)


def main(out,workers):
    require(1<=workers<=24,'workers')
    out.mkdir()
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(run,[(s,out) for s in a.SITES]))

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
