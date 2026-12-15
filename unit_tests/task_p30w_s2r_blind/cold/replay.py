"""Run exactly one fresh 32-batch rehearsal. Retain no extra copy after checking."""
import os,sys,tempfile,subprocess,shutil
from pathlib import Path

def main():
    path=Path(__file__).resolve().parent
    cpus=sorted(os.sched_getaffinity(0))[:3]
    os.sched_setaffinity(0,cpus)
    if shutil.disk_usage(path).free<55_000_000_000:
        raise RuntimeError('requires 55 GB of scratch space')
    env={k:os.environ[k] for k in ('PATH','HOME','PYTHONPATH','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','PYTHONDONTWRITEBYTECODE')}
    def run(module,*args):
        py=Path.home()/'.local/share/robodog-store/venv/bin/python' if module=='cold_postgres' else sys.executable
        subprocess.run([py,'-Bu','-m','s2r_blind.'+module,*args],env=env,check=True)
    with tempfile.TemporaryDirectory(dir=path) as td:
        scratch=Path(td)
        source=scratch/'mirror'
        source.mkdir()
        tree=scratch/'restore'
        run('cold_stage',source/'objects',path.parents[1]/'task_p30w_s2r_impact/main/备份目录.sqlite3')
        run('cold_restore',source,tree)
        run('cold_check','census',source,tree)
        run('cold_postgres',tree)
        run('cold_record',tree)
        shutil.copyfile(source/'anchors.json',tree/'anchors.json')
        run('cold_check','evidence',tree,path/'正式')

if __name__=='__main__':
    main()
