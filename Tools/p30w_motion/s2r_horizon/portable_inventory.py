"""Construct a path-allowlisted offline supplement after a traced, ordinary P101 source run.

Run only in a checked project workspace. The replay tool does not import this module.
"""
from pathlib import Path
import codecs, collections, importlib.util, re, sys, tarfile
from .portable import ROOT, SCENE, LIMIT, require, relative, safe_text, record, write, read, sha

BOARD=Path('实验/P30W_can3_相机_20261210T055907Z/主板文件/share')
HISTORY=Path('实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01')
PLANS=('task_p30w_s2r_mission/main/holdout.md','task_p30w_s2r_mission/main/plan.md','task_p30w_s2r_precision/main/plan.md')
ENGINE=('engine.py','protocol.py','interlocks.py','router.py')
MOTHERS=Path('备份/全场母源.npz')


def touched(logs):
    found=set()
    for trace in sorted(logs.glob('trace.*')):
        with trace.open(encoding='utf-8') as f:
            for line in f:
                if 'O_RDONLY' not in line or 'O_DIRECTORY' in line or ' = -1' in line:continue
                key=re.search(r'"([^"]+)"',line)
                if not key:continue
                path=Path(codecs.escape_decode(key[1].encode())[0].decode())
                if not path.is_absolute():continue
                if path.suffix=='.pyc' and path.is_relative_to(Path.cwd()):
                    path=Path(importlib.util.source_from_cache(path))
                if path.is_relative_to(ROOT/'Tools/patrol_agent/.venv'):continue
                if not (path.is_relative_to(ROOT) or path.is_relative_to(Path.cwd())):continue
                require(path.resolve()==path and path.is_file(),'unstable or aliased input')
                found.add(path)
    return sorted(found)


def classify(f):
    if f.is_relative_to(Path.cwd()):
        target=f.relative_to(Path.cwd())
        if target.suffix=='.py' and target.parts[:2] in [
                ('Tools','p30w_motion'),('unit_tests','task_p30w_auto_actions'),('unit_tests','task_p30w_sim_real')]:
            return 'local_code',target
        if any(target==Path('unit_tests')/p for p in PLANS):return 'plan',target
    else:
        target=f.relative_to(ROOT)
        if target.is_relative_to(SCENE):
            rel=target.relative_to(SCENE)
            if rel==MOTHERS:return 'master',target
            if rel.parts[0]=='视觉':return 'simulation',target
        if target.is_relative_to(HISTORY) and f.suffix=='.json':return 'calibration',target
        if target.is_relative_to(BOARD) and 'HW0D3' in target.parts and f.name in (
                'p30w_c0_hw0d3.urdf','p30w_c0_hw0d3.xml','scene.xml','joint_info.yaml',
                'locomotion.yaml','policy.yaml','stand.yaml','policy.onnx','stand.onnx'):
            return 'board',target
        if target.parent==Path('Tools/patrol_agent') and target.name in ENGINE:return 'dispatcher',target
    raise ValueError('input not approved for this snapshot')


def inventory(logs,out):
    """Return a deterministic, small supplement, keeping data in the backup."""
    inp=[]
    for f in touched(logs):
        tag,target=classify(f)
        info=dict(**record(f,relative(str(target))),kind=tag)
        if tag not in ('simulation','master'):
            require(info['bytes']<LIMIT and safe_text(f.read_bytes()),'unsafe content '+str(target))
        inp.append((f,info))
    counts=collections.Counter(i['kind'] for f,i in inp)
    require(counts==dict(simulation=33,master=1,local_code=197,plan=3,calibration=11,board=9,dispatcher=4),
            f'unexpected input coverage {counts}')
    require(len(inp)==len({i['path'] for f,i in inp}),'overlapping files')
    out.mkdir()
    with tarfile.open(out/'supplement.tar','x',format=tarfile.PAX_FORMAT) as ar:
        for path,item in inp:
            if item['kind'] in ('simulation','master'):continue
            entry=tarfile.TarInfo(item['path'])
            entry.size=item['bytes']
            entry.mode=0o400
            with path.open('rb') as src:ar.addfile(entry,src)
    inventory=dict(supplement_sha256=sha(out/'supplement.tar'),rows=[i for f,i in inp],by_kind=dict(counts))
    write(out/'inputs.json',inventory)
    print(counts,sha(out/'inputs.json'),inventory['supplement_sha256'])


if __name__=='__main__':inventory(*map(Path,sys.argv[1:]))
