"""Index relative input dependencies and compare a regenerated audit against the archived tables."""
import csv,sys
from pathlib import Path
import numpy as np
import mujoco as mj
from .grade import ROOT,PLAN,require,sha,write
from .grade_audit import table,read


def safe_name(root,path):
    rel=path.relative_to(root)
    require('..' not in rel.parts and not rel.is_absolute(),'not an input under root')
    return rel.as_posix()


def dependencies(src,more=()):
    from replay_group import model_card
    from policy_live import SOURCE,World
    from policy_input import DEFAULT,HASHES,ort
    full=Path.home()/'Workspace/RoboDog'
    files={DEFAULT/k for k in HASHES}
    def capture(event,args):
        if event=='open' and isinstance(args[0],str):
            p=Path(args[0])
            if p.is_relative_to(full/'实验'):files.add(p)
    sys.addaudithook(capture)
    w=World()
    card=model_card(SOURCE)
    files.update([src/'地形复核01/SHA256SUMS',src/'同刻横穿01/SHA256SUMS',src/'坡面调速01/frozen.json'])
    pkg=Path(__file__).resolve().parent
    modules={Path(m.__file__).resolve() for m in list(sys.modules.values())
             if getattr(m,'__file__',None) and Path(m.__file__).is_relative_to(ROOT)
             and Path(m.__file__).suffix=='.py'}
    modules.update([p for p in pkg.glob('grade*.py') if p.stem in ('grade','grade_audit','grade_proof','grade_slice')])
    modules.update([PLAN,PLAN.with_name('test_grade.py'),pkg.parent/'s2r_recheck/grade_report.py',*more])
    require(card['urdf_sha256']==sha(next(v for v in files if v.suffix=='.urdf')),'model URDF')
    require(np.all(w.model.dof_damping[w.vi[-4:]]==1.) and np.all(w.limit[-4:]==60.),'stock wheels')
    return dict(software=dict(python=sys.version.split()[0],numpy=np.__version__,mujoco=mj.__version__,
                    onnxruntime=ort.__version__),urdf_sha256=card['urdf_sha256'],
        ref_j=card['profiles']['ref_j']['fingerprint'],mass=float(w.model.body_mass.sum()),
        worktree={safe_name(ROOT,p):sha(p) for p in sorted(modules)},
        full={safe_name(full,p):sha(p) for p in sorted(files)})


def check(src,root):
    tables,meta=table(src,root)
    require(read(root/'汇总.json')==meta,'summary changed')
    for name,rows in tables.items():
        with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
            require(list(csv.DictReader(f))==[{k:str(v) if v is not None else '' for k,v in x.items()}
                 for x in rows],'inconsistent tabulation')
    for rec in read(root/'隔离/files.json'):
        for k,h in rec['files'].items():
            require(sha(root/'隔离'/rec['case']/k)==h,'ablation changed')
    manifest=dependencies(src)
    write(root/'恢复清单.json',manifest)
    print('REPLAYED',len(tables['逐圈']),len(tables['逐对']),len(tables['逐回执']),
           'inputs',len(manifest['worktree']),len(manifest['full']))


if __name__=='__main__':check(*map(Path,sys.argv[1:]))
