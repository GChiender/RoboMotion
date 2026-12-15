"""Single workstation, frozen V10. No media or feature maps are written."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import sys,os,time,subprocess,json,threading
from .factor import PREVIOUS,PIN,design,intervals,save,sha,require
from .engine import build,ref,trial

def observe(stop,rows):
    while not stop.is_set():
        stamp=time.monotonic_ns()
        cpu=Path('/proc/stat').read_text().splitlines()
        v=list(map(int,cpu[0].split()[1:9]))
        nv=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,clocks.sm,power.draw,temperature.gpu,memory.used','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=5,check=True)
        use,clock,power,temp,mem=map(float,nv.stdout.strip().split(','))
        rows.append(dict(time_ns=stamp,cpu=sum(v),idle=sum(v[3:5]),gpu=use,mhz=clock,watts=power,temp=temp,mib=mem))
        stop.wait(.95)

@contextmanager
def stress(dest):
    cmd=[str(Path.home()/'miniconda3/envs/p30-sim2sim/bin/python'),'-Bum','s2r_isolation.pressure',str(dest/'负载.json')]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stdin=subprocess.PIPE,text=True) as job:
        try:
            require(job.stdout.readline().strip()=='RUNNING','load missing')
            print('load ready',flush=True)
            time.sleep(2)
            yield
        finally:
            job.communicate(input='finish\n',timeout=120)
            require(job.returncode==0,'load failed')

def run(dest):
    ref.camera.offline()
    require(sha(PREVIOUS.parent/'SHA256SUMS')==PIN and list(sorted(os.sched_getaffinity(0)))==[8,9,10,11],'scope')
    targets=json.loads((PREVIOUS/'长测/arrival.json').read_text())
    ids,dues=intervals(targets[8:])
    pairs,hashes=ref.camera.batches()
    data=[ref.packed(p) for p in pairs]
    require(len(data)==5301 and all(all(m['sequence']==i for _,m in pair) for i,pair in enumerate(data)),'images')
    print('D sources checked',len(hashes),flush=True)
    units=[build() for _ in range(2)]
    nets=[t[0] for t in units]
    meta=dict(manifest=ref.camera.f.MANIFEST,models=[t[1] for t in units],
        code={p:sha(Path(__file__).with_name(p+'.py')) for p in ['measure','factor','engine','pressure']})
    with (dest/'环境.json').open('x') as f:json.dump(meta,f,indent=2)
    samples=[];stop=threading.Event()
    monitor=threading.Thread(target=observe,args=(stop,samples),daemon=True)
    monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            def one(arm,level,name,ids,dues):
                with ThreadPoolExecutor(max_workers=1 if arm=='serial' else 2) as workers:
                    rows,origin=trial(arm,dues,[data[j] for j in ids],nets,pool,workers,ids)
                for i,r in enumerate(rows):r.update(index=i-8,origin=origin,load=level)
                save(dest/(name+'.csv'),rows)
                print('saved',name,time.monotonic_ns(),flush=True)
            def block(i,j):
                for k in range(i,j):
                    arm,level=design()[k]
                    one(arm,level,'实验'+str(k+1),ids,dues)
            block(0,2)
            with stress(dest):block(2,6)
            block(6,8)
            print('awaiting assessment',flush=True)
            for _ in range(720):
                if (dest/'选择.json').exists():break
                time.sleep(1)
            pick=json.loads((dest/'选择.json').read_text())['arm']
            require(pick in ('serial','overlap'),'not selected')
            one(pick,0,'整场',[(4465+i)%5301 for i in range(len(targets))],targets)
    finally:
        stop.set()
        monitor.join()
        if samples:save(dest/'资源.csv',samples)

if __name__=='__main__':run(Path(sys.argv[1]))
