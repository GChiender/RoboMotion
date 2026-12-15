"""Local queue of two scripted missions. This module never opens a device."""
import argparse,csv,json,re,subprocess
from pathlib import Path

CONTROLS={'V701','V707','V719','V721'}
def decide(row,reserve):
    if type(reserve)!=int or not 0<=reserve<=900:raise ValueError('invalid time budget')
    return bool(re.fullmatch(r'V7(0[1-9]|[12][0-9]|3[0-2])',row['site']) and row['site'] not in CONTROLS and
        row['arm']=='normal' and row['control']=='0' and row['complete']=='2' and row['stations']=='6' and
        row['reason']=='complete' and row['fault_ms']=='' and re.fullmatch('[a-f0-9]{64}',row['trace']) and
        0<int(row['end_ms'])<=900000-reserve*1000)

def choose(rows,reserve):
    return min((r for r in rows if decide(r,reserve)),default=None,key=lambda v:(int(v['end_ms']),v['site']))

def approved(main):
    from .run import require,sha
    frozen=json.loads((main/'排班依据.json').read_text())
    for name,digest in frozen.items():
        require(sha(main/name)==digest,'changed inputs for planning')
    with (main/'评估/场景.csv').open() as f:rows=list(csv.DictReader(f))
    require(len(rows)==36 and len({r['site'] for r in rows if r['arm']=='normal'})==32,'coverage')
    return rows

def run(site,reserve,destination):
    from .audit import model,HERE,require
    rows=approved(HERE)
    row=choose([r for r in rows if site=='auto' or site==r['site']],reserve)
    if row is None:
        print(json.dumps(dict(status='REVIEW',reserve_s=reserve,simulation=True,device=False),ensure_ascii=False))
        return 3
    label=row['site'];meta=dict(site=label,simulation=True,device=False,online_model=False,
        script=[row['mode'],row['next_mode']],reserve_s=reserve,expected_ms=int(row['end_ms']))
    print(json.dumps(dict(**meta,status='CANDIDATE'),ensure_ascii=False),flush=True)
    if destination is None:return 0
    target=Path(destination)
    require(target.is_absolute() and not target.exists() and not target.is_symlink() and
        target.parent.is_dir() and target.resolve()==target,'use fresh local absolute output')
    target.mkdir(mode=0o700)
    with (target/'申请.json').open('x') as f:json.dump(meta,f)
    subprocess.run(['bash',str(HERE/'continuous.sh'),str(target),'normal/'+label],check=True)
    tested=model(target/'normal'/label,HERE/'物理')
    matched=all(str(tested[k])==row[k] for k in ('trace','end_ms','stations','complete','reason','route','first_ms','move_ms'))
    result=dict(**meta,proof=tested,status='COMPLETED' if matched else 'REVIEW')
    with (target/'派单结果.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))
    return 0 if matched else 3

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('site',nargs='?',default='auto')
    cli.add_argument('--reserve',type=int,default=10)
    cli.add_argument('--out')
    args=cli.parse_args()
    raise SystemExit(run(args.site,args.reserve,args.out))
