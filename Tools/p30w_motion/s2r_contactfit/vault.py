"""Standalone, no source-tree import. Rebuild a tested subset under an isolated namespace."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,importlib.util,shutil,subprocess,sys

VERSION='e5396864de73408f39b1f93bd38c9213b738c9ba472bfcf8c3dfb38d9c71c311'
INDEX='e274bd9fe8f7cc860624eaf8e17a46795acbcf525272a72d53fc3754c8ac0803'
KIT='a5802e81955a16825091abafa2a5de67bfdda6eccce1bb4865b32430e279e9b7'
HELPER='499b1e3df539c41396538863d2223b740fd6a6aff5c62a1f13c6ae7a796d249a'
CASES=[
 ('P129','gpt','base','c2614d9fa1752546dfdbdf9480f278b0fa7f68a5eb25db47ae305226c14b79a8'),
 ('P121','hybrid','base','949469fba743280143d1bfeaedfb7274b0f782fd4e12fa5aeed6c3c5b3c1a209'),
 ('P33','hybrid','screen','e026c48b68bb2d015bfe531c0017cb302a99f6d0f8e4a26c2ec3d44fa72e06ab'),
 ('P144','gpt','screen','e210ac5775bea3ea5f39f46a509fb09648c5997d364e5a72a9609581d647186e')]
FIELDS=('site','model','strict','trace','reason','steps','tasks','signed')
MODE=dict(gpt='GPTAgent',hybrid='混合架构')
ARM=dict(base='原策略',screen='保守修正')
RESULTS='视觉/跨步复核01/核验/任务.csv'


def verified(receipt,summary,masked):
    q=receipt['summary']
    return (receipt['offline'] is True and receipt['matching'] is (not masked)
            and all(str(q[k])==str(summary[k]) for k in FIELDS)
            and receipt['site']==summary['site'] and q['model']=='sr9'
            and len(receipt['acks'])==q['steps'] and sum(r['signed'] for r in receipt['photos'])==q['signed']
            and receipt['status']==('完成' if not masked and q['strict'] else '待复核'))


def loader(kit):
    helper=kit/'portable.py'
    if helper.resolve()!=helper or hashlib.sha256(helper.read_bytes()).hexdigest()!=HELPER:
        raise ValueError('bootstrap')
    spec=importlib.util.spec_from_file_location('portable',helper)
    p=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    p.VERSION,p.INDEX=VERSION,INDEX
    return p


def materialize(p,backup,kit,dest):
    sim,primary=p.indexes(backup)
    manifest=p.pinned(kit,Path('inputs.json'),KIT)
    incoming=[dict(kind='simulation',path=str(p.SCENE/k),sha256=sim[k]['sha256'],bytes=sim[k]['bytes'])
              for k in manifest['archive']]
    master=primary['全场母源.npz']
    incoming.append(dict(master,kind='master',path=str(p.SCENE/'备份/全场母源.npz')))
    p.require(len(incoming)==61 and not any(r['path'].endswith(('trace.npz','验收.json','result.json')) for r in incoming),'coverage')
    manifest['rows']+=incoming
    dest.mkdir()
    p.from_backup(backup,dest,incoming,sim,primary)
    p.supplement(kit,manifest,dest)
    return manifest


def blind(p,src,dst,rows):
    # Omit all true task rows before the subprocess exists. Only identifiers are populated.
    path=p.SCENE/RESULTS
    for r in rows:
        rel=p.relative(r['path'])
        if rel==path:continue
        (dst/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src/rel,dst/rel)
    (dst/path).parent.mkdir(parents=True,exist_ok=True)
    with (dst/path).open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow(('site','model','method','trace','reason','tasks','strict','steps','signed'))
        for s,_,arm,_ in CASES:out.writerow([s,'sr9',arm]+['HIDDEN']*6)
    modified=[r if r['path']!=str(path) else p.record(dst/path,path) for r in rows]
    p.verify_tree(dst,modified)
    return modified


def execute(p,root,out,args):
    out.mkdir()
    cmd=p.sandbox(root,out)
    p.require(cmd[-2:]==['s2r_mission.operator','P101'],'launcher')
    return subprocess.run([*cmd[:-2],'s2r_horizon.patrol',*args],capture_output=True,
                          env={'PATH':'/usr/bin:/bin'},timeout=400)


def task(p,root,out,case,masked,original):
    site,mode,arm,digest=case
    proc=execute(p,root,out,[site,MODE[mode],ARM[arm]])
    p.require(proc.returncode in (0,3),'child '+proc.stderr.decode()[-1200:])
    receipt,=out.rglob('验收.json')
    trace,=out.rglob('trace.npz')
    q=p.read(receipt)
    # Read the held-out answer after process termination, never from the masked input.
    with original.open(encoding='utf-8-sig') as f:
        ref,=[r for r in csv.DictReader(f) if (r['site'],r['model'],r['method'])==(site,'sr9',arm)]
    p.require(verified(q,ref,masked) and q['mode']==mode and q['arm']==arm,'result')
    p.require(proc.returncode==(0 if q['status']=='完成' else 3),'return code')
    p.require(p.sha(trace)==ref['trace'],'physics')
    if not masked:p.require(p.sha(receipt)==digest,'receipt')
    p.require(masked or p.sha(receipt)==digest,'seal')
    # Do not change the check result on the masked job.
    reduced={k:v for k,v in q.items() if k not in ('matching','status')}
    monitor=p.read(trace.parent.parent/'monitor.json')
    event=p.read(trace.parent/'review.json')
    graph=p.read(trace.parent.parent/'result.json')
    p.require(graph['npz']==p.sha(trace) and graph['end']==ref['reason'] and graph['acks']==int(ref['steps']),'graph')
    p.require(event['reason']==ref['reason'],'outcome')
    print(site,mode,arm,'masked',masked,q['status'],q['summary']['reason'],q['summary']['steps'],p.sha(trace),flush=True)
    return dict(site=site,mode=mode,arm=arm,masked=masked,exit=proc.returncode,
        code=q['status'],same_as_original_table=not masked,physical_sha256=p.sha(trace),
        receipt_sha256=p.sha(receipt),first_alarm_ms=monitor['first_alarm'],payload=reduced)


def main(backup,kit,out):
    p=loader(kit)
    p.require(not out.exists() and not out.is_symlink(),'output')
    with TemporaryDirectory() as temp:
        d=Path(temp)
        plain=d/'plain'
        hidden=d/'hidden'
        meta=materialize(p,backup,kit,plain)
        altered=blind(p,plain,hidden,meta['rows'])
        listing=execute(p,hidden,d/'list',['--list'])
        p.require(listing.returncode==0,listing.stderr.decode()[-1100:])
        listed=listing.stdout.decode().strip().splitlines()
        names=[r.split()[0] for r in listed]
        maps=p.read(hidden/p.SCENE/'视觉/跨步复核01/任务/地图.json')
        p.require(len(listed)==len(set(names))==124 and set(names)==set(maps),'layouts')
        print('layouts',len(names),'total files',len(meta['rows']),flush=True)
        raw=plain/p.SCENE/RESULTS
        jobs=[(root,d/(case[0]+str(masked)),case,masked) for case in CASES for root,masked in [(hidden,True),(plain,False)]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending=[pool.submit(task,p,*j,raw) for j in jobs]
            data=[item.result() for item in pending]
        for x,y in zip(data[::2],data[1::2],strict=True):
            p.require(x['physical_sha256']==y['physical_sha256'] and x['payload']==y['payload'],'blind mismatch')
        p.verify_tree(hidden,altered)
        p.verify_tree(plain,meta['rows'])
        p.write(out,dict(archive=VERSION,kit=KIT,runtime=p.check_runtime(),layouts=len(set(names)),rerun=4,
            simulation_only=True,network=False,remote=False,file_count=len(meta['rows']),
            archive_files=len(meta['archive'])+1,supplement_files=230,cases=data))


if __name__=='__main__':main(*(Path(a).absolute() for a in sys.argv[1:]))
