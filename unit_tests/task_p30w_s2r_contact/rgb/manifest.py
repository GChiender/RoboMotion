"""Hash local experiment evidence, resolving only project and vision relative paths."""
import hashlib,json,sys
from pathlib import Path

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(vision,out,mode):
    source=Path('Tools/p30w_motion')
    tests=Path('unit_tests/task_p30w_s2r_contact/rgb')
    target=out/'hashes.json'
    roots=dict(workspace=Path.cwd(),vision=vision)
    if mode=='build':
        artifacts=[p for p in out.iterdir() if p!=target]
        prior=[vision/p for p in ('实录巡检01/本场检测/frames.jsonl','交付复核01/current.jsonl',
            '交付复核01/current_clocks.jsonl','交付复核01/current_source.json','交付复核01/old.jsonl',
            '实速回放01/async.jsonl','实速回放01/空档.csv')]
        code=[*source.glob('s2r_contact/rgb*.py'), *source.glob('s2r_recheck/rgb*.py'),
              *tests.glob('*.py'),*tests.glob('*.md'),*tests.glob('*.log')]
        code.extend(source/'s2r_rgb'/name for name in ('inputs.py','budget.py','fresh.py'))
        data=dict(workspace={str(p):digest(p) for p in sorted(code)},
                  vision={str(p.relative_to(vision)):digest(p) for p in sorted(artifacts+prior)})
        with target.open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False)
    elif mode!='verify':raise ValueError(mode)
    saved=json.loads(target.read_bytes())
    for key,items in saved.items():
        for filename,expected in items.items():
            p=(roots[key]/filename).resolve()
            if not p.is_relative_to(roots[key].resolve()) or digest(p)!=expected:raise ValueError(filename)
        print(key,len(items),'verified')
    print('manifest sha256',digest(target))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
