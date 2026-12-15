#!/home/operator/miniconda3/envs/p30-sim2sim/bin/python -B
"""Offline P30W group screening and frozen-model comparison. No blind scoring."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from screen import inspect_groups, iter_epochs, slice_group, NS, QUIET, HOLD, PADDING
from replay_group import score_group, model_card, write
from imu_joint_tables import export_tables, MODES

HERE=Path(__file__).resolve().parent
CAPTURES=Path.home()/'Workspace/RoboDog/实验/P30W_运动采集'
SOURCE=CAPTURES/'步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01'
SE2='latentos/mc/se2_velocity_command'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify_pair(a,b):
    from authorization import verify_pair as verify
    return verify(a,b)


def decode(session,out):
    subprocess.run(['/usr/bin/python3','-B',str(HERE/'raw_input.py'),str(session),str(out)],check=True)


def load_native(folder,mode,auth):
    blob=(folder/'source.json').read_bytes()
    meta=json.loads(blob)
    reference=json.loads((SOURCE/'输入/A.json').read_bytes())
    kind='synthetic' if mode=='exercise' else 'real'
    if (meta['source_kind']!=kind or meta['device']!='P30W-C0-HW0D3'
            or meta['urdf_sha256']!=reference['urdf_sha256']):
        raise ValueError('wrong source, device or URDF')
    if mode=='historical':
        if meta['capture_id']!=reference['capture_id']:
            raise ValueError('unrecognized historical session')
        for path,h in reference['sha256'].items():
            key=str(Path(path).relative_to(meta['session']))
            if key.endswith('/sealed_input/source.json') and digest(Path(path))==h:
                continue
            if meta['sha256'].get(key)!=h:
                raise ValueError('old A archive changed')
    elif mode=='calibration' and any(meta[k]!=auth[k] for k in ('session','capture_id','sha256')):
        raise ValueError('calibration input differs from sealed bytes')
    path=folder/'native.npz'
    if digest(path)!=meta['native_sha256']:
        raise ValueError('decoded data changed')
    with np.load(path,allow_pickle=False) as file:
        w=dict(file)
    if digest(path)!=meta['native_sha256']:
        raise ValueError('decoded data changed during load')
    return meta,w,hashlib.sha256(blob).hexdigest()


def table(path, headings, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(headings.split())
        writer.writerows(rows)


def tables(out,r):
    def seconds(x):
        return None if x is None else x/NS
    table(out/'动作筛查.csv','类别 试次 时钟段 起身板时_ns 指令静立_s 连续低速_s 筛查 原因 回放',(
        [MODES[r['mode']],g['number'],g['epoch'],g['anchor_ns'],seconds(g.get('hold_ns')),
         seconds(g.get('quiet_ns')),'保留' if g['eligible'] else '排除',','.join(g['issues']),
         g.get('result',g.get('replay_error','未执行'))] for g in r['groups']))
    gaps=[[k,g['stream'],g['left_ns'],g['right_ns'],g['board_ms'],g['left_mono_ns'],
           g['right_mono_ns'],g['host_ms']] for k in ['gaps','resets'] for g in r[k]]
    for e in r['events']:
        a,b=e['start_mono_ns'],e['end_mono_ns']
        gaps.append([e['kind'],e['topic'],None,None,None,a,b,None if b is None else (b-a)/1e6])
    table(out/'断流.csv','类别 数据流 板时前_ns 板时后_ns 板时差_ms 主机前_ns 主机后_ns 主机差_ms',gaps)


def evaluate(out,mode,decoded,auth,pair):
    meta,w,metadata_digest=load_native(decoded,mode,auth)
    card=model_card(SOURCE)
    if card['urdf_sha256']!=meta['urdf_sha256']:
        raise ValueError('model mismatch')
    results=[]
    r=inspect_groups(w,meta)
    if mode!='calibration':
        out.mkdir(mode=0o700,parents=True)
    r.update(mode=mode,decoded=str(decoded),capture_id=meta['capture_id'],auth=auth,
             source_sha256=metadata_digest,native_sha256=meta['native_sha256'],
             physical_transfer=False,independent_validation=False,model_card=card,
             rules=dict(hold_ns=HOLD,pad_ns=PADDING,quiet_rad_s=QUIET,ignored_event_topic=SE2),
             scripts={p.name:digest(p) for p in HERE.glob('*.py') if not p.name.startswith('test_')})
    for epoch,part in enumerate(iter_epochs(w,r['resets']),1):
        for g in r['groups']:
            if g['epoch']!=epoch or not g['eligible']:
                continue
            number=g['number']
            folder=out/f'组{number:03d}'
            try:
                result=score_group(SOURCE,slice_group(part,g),g['marks'],folder)
                if result['model_card']!=card:
                    raise ValueError('model changed during replay')
            except (ValueError,RuntimeError,AssertionError) as exc:
                g['replay_error']=f'{type(exc).__name__}: {exc}'
                continue
            g['result']=str((folder/'result.json').relative_to(out))
            g['result_sha256']=digest(folder/'result.json')
            results.append((number,result))
    r.update(scored=len(results),real_quota=mode=='calibration' and len(results)>=5)
    if digest(decoded/'source.json')!=metadata_digest:
        raise ValueError('source metadata changed while scoring')
    if auth is not None and verify_pair(*pair)!=auth:
        raise ValueError('pair changed while scoring')
    tables(out,r)
    export_tables(out,results,mode)
    r['tables_sha256']={p.name:digest(p) for p in out.glob('*.csv')}
    write(out/'groups.json',r)
    print(f"{MODES[mode]}，候选 {len(r['groups'])}，保留 {r['eligible']}，完成两模型对照 {r['scored']}，实机标定场数量达标 {r['real_quota']}。")
    print(out/'groups.json')
    return 2 if (len(results)!=r['eligible'] or (mode=='calibration' and not r['real_quota'])) else 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='mode',required=True)
    for name in MODES:
        p=commands.add_parser(name,help=MODES[name])
        p.add_argument('--out',type=Path,required=True)
        if name=='calibration':
            for role in ('calibration','blind'):
                p.add_argument('--'+role,required=True,nargs=3,metavar=('SESSION','MANIFEST','SHA256'))
        else:
            p.add_argument('--decoded',type=Path,required=True)
    args=parser.parse_args(argv)
    out=args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    auth=pair=None
    archive=CAPTURES.resolve()
    if archive in out.parents and (args.mode=='calibration' or SOURCE.resolve() not in out.parents):
        raise ValueError('keep analysis outside sealed recording directories')
    if args.mode=='calibration':
        pair=(args.calibration,args.blind)
        auth=verify_pair(*pair)
        out.mkdir(mode=0o700,parents=True)
        decoded=out/'标定解码'
        decode(auth['session'],decoded)
        if verify_pair(args.calibration,args.blind)!=auth:
            raise ValueError('pair changed during decode')
    else:
        decoded=args.decoded.resolve()
        if decoded in out.parents:
            raise ValueError('keep analysis outside the input directory')
    return evaluate(out,args.mode,decoded,auth,pair)


if __name__=='__main__':
    raise SystemExit(main())
