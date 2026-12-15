"""Immutable, hash-verified P30W recording archive on a user-supplied filesystem."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import uuid


CACHE=Path.home()/'.local/share/robodog-lab/archive'
TOPICS={'latentos/imu','latentos/joint_state','latentos/joint_command_mit'}
CREDENTIAL=re.compile(rb'(?i)(?:bearer\s+\S+|-----BEGIN [A-Z ]*PRIVATE KEY|://[^/\s]+:[^/\s]+@|(?:api[_-]?key|password|passwd|authentication|authorization|token|secret|private[_-]?key|credential)["\x27]?\s*[:=]\s*\S+|sk-[a-zA-Z0-9_-]{20,})')
BLOCK=1024*1024


def checked(path):
    path=Path(os.path.abspath(path))
    if path.resolve()!=path or path.is_symlink():
        raise ValueError(f'不允许链接路径 {path}')
    return path


def guard(*paths):
    for index,p in enumerate(paths):
        for other in paths[:index]:
            if p.is_relative_to(other) or other.is_relative_to(p):
                raise ValueError('源、归档和本地缓存必须彼此独立')


def regular(path):
    checked(path)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f'不允许特殊文件 {path.name}')
    return path


def digest(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(BLOCK), b''):
        h.update(block)
    return h.hexdigest()


def checksum(path):
    with regular(path).open('rb') as f:
        return digest(f)


def sensitive(data):
    lower=data.lower()
    signatures=(b'bearer',b'-----begin',b'://',b'api',b'pass',b'auth',b'token',b'secret',b'private',b'credential',b'sk-')
    return any(k in lower for k in signatures) and CREDENTIAL.search(data)


def scan(path):
    name=path.name.lower()
    if (name.startswith('.') or re.search(r'auth|credential|password|secret|token|private|id_rsa|id_ed25519|\.env|\.key|\.pem',name)
            or not name.endswith(('.log','.json','.jsonl','.txt','.jsonl.gz','.log.gz','.mjpg','.jpg','.jpeg','.png','.mp4','.npz','.csv','.parquet'))):
        raise ValueError(f'未认可或敏感文件 {path.name}')
    if name=='telemetry.jsonl.gz':
        return  # Preview parsing also checks the decoded payload bytes before any upload.
    if name.endswith(('.log','.json','.jsonl','.txt','.csv','.gz')):
        opener=gzip.open if name.endswith('.gz') else open
        with opener(path,'rb') as f:
            for line in f:
                if sensitive(line):
                    raise ValueError(f'文件疑似含凭据 {path.name}')


def snapshot(root):
    result={}
    for file in sorted(root.rglob('*')):
        checked(file)
        if file.is_dir():
            if file.name.startswith('.'):
                raise ValueError(f'拒绝隐藏目录 {file.name}')
            continue
        regular(file)
        scan(file)
        result[file.relative_to(root).as_posix()]={'size':file.stat().st_size,'sha256':checksum(file)}
    return result


def metadata(root):
    tele=root/'telemetry'
    info=tele/'summary.json'
    if not info.is_file():
        raise ValueError('遥测尚未收尾')
    count=json.loads(regular(info).read_bytes())['segments']
    folders=sorted(tele.glob('[0-9]'*6))
    if not folders or [p.name for p in folders]!=[f'{i:06d}' for i in range(1,count+1)]:
        raise ValueError('遥测段数不符')
    for name in ('video','can'):
        if (root/name).exists():
            summary=json.loads(regular(root/name/'summary.json').read_bytes())
            if name=='can' and summary['segments']!=len(list((root/name).glob('can-*.log.gz'))):
                raise ValueError('CAN 未收齐')
            if name=='video':
                for dev in ('video0','video2'):
                    frames={v.stem:v.stat().st_size for v in (root/name/dev).glob('*.mjpg')}
                    idx=sorted((root/name/dev).glob('*.jsonl'))
                    if set(frames)!={f.stem for f in idx} or len(idx)!=summary[dev]['segments']:
                        raise ValueError('视频段不完整')
                    num=0
                    for part in idx:
                        offset=0
                        with part.open() as f:
                            for row in f:
                                _,_,pos,n=json.loads(row)
                                if n<=0 or pos!=offset:
                                    raise ValueError('帧索引错误')
                                num+=1
                                offset+=n
                        if offset!=frames[part.stem]:
                            raise ValueError('帧长度不符')
                    if num!=summary[dev]['frames']:
                        raise ValueError('帧数不符')
    start=json.loads(regular(folders[0]/'channels.json').read_bytes())['start_ns']
    if type(start)!=int or not 0<start<2**63:
        raise ValueError('采集起始时间无效')
    return f'p30w-{start}',folders


def previews(folders,full,low):
    prior={}
    with gzip.open(full,'wb',compresslevel=1) as current, gzip.open(low,'wb') as old:
        for folder in folders:
            manifest=json.loads(regular(folder/'channels.json').read_bytes())
            counts=Counter()
            first=last=None
            with gzip.open(regular(folder/'telemetry.jsonl.gz'),'rb') as f:
                for line in f:
                    rx,mono,topic,payload=json.loads(line)
                    if sensitive(bytes.fromhex(payload)):
                        raise ValueError('遥测中疑似存在凭据')
                    if re.search(r'password|credential|token|private_key|/auth/|/login|secret',topic,re.I):
                        raise ValueError('遥测含敏感话题')
                    first=first or rx
                    last=rx
                    counts[topic]+=1
                    if topic in TOPICS:
                        current.write(line)
                        if topic not in prior or mono-prior[topic]>=10**9:
                            old.write(line)
                            prior[topic]=mono
            if dict(counts)!=manifest['frames'] or (first,last)!=(manifest['start_ns'],manifest['end_ns']):
                raise ValueError('遥测清单与原始数据不一致')


def publish(mount,dst,stream,sha):
    """Keep every uploaded inode. A completed, verified inode is linked into place once."""
    checked(dst)
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        # Interrupted uploads remain unreferenced. Retries never reuse a partial inode.
        entry=mount/'.incoming'/uuid.uuid4().hex
        checked(entry)
        entry.parent.mkdir(mode=0o700,exist_ok=True)
        with entry.open('xb') as f:
            shutil.copyfileobj(stream,f,BLOCK)
            f.flush()
            os.fsync(f.fileno())
        if checksum(entry)!=sha:
            raise ValueError('上传后摘要与源不符')
        try:
            os.link(entry,dst,follow_symlinks=False)
        except FileExistsError:
            pass
    if checksum(dst)!=sha:
        raise ValueError('归档已存在但摘要不符，拒绝覆盖')


def obj(mount,h):
    if not re.fullmatch('[a-f0-9]{64}',h):
        raise ValueError('无效内容摘要')
    return checked(mount/'objects'/h[:2]/h)


def session(mount,key):
    if not re.fullmatch('p30w-[0-9]{1,19}',key):
        raise ValueError('无效采集 ID')
    return checked(mount/'sessions'/(key+'.json'))


def verify(capture_id,mount,manifest_sha256):
    mount=checked(mount)
    data=regular(session(mount,capture_id)).read_bytes()
    if hashlib.sha256(data).hexdigest()!=manifest_sha256:
        raise ValueError('归档清单与本地校验值不符')
    meta=json.loads(data)
    if meta['capture_id']!=capture_id or not meta['files']:
        raise ValueError('归档身份不符')
    for name,row in meta['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or str(Path(name))!=name:
            raise ValueError('清单路径无效')
        path=obj(mount,row['sha256'])
        if checksum(path)!=row['sha256'] or path.stat().st_size!=row['size']:
            raise ValueError('归档对象损坏')
    return meta


def restore(capture_id,mount,destination,manifest_sha256):
    mount,destination=map(checked,(mount,destination))
    guard(mount,destination)
    meta=verify(capture_id,mount,manifest_sha256)
    destination.mkdir(mode=0o700)
    for name,row in meta['files'].items():
        path=checked(destination/name)
        path.parent.mkdir(parents=True,exist_ok=True)
        with regular(obj(mount,row['sha256'])).open('rb') as src,path.open('xb') as dst:
            shutil.copyfileobj(src,dst,BLOCK)
        if checksum(path)!=row['sha256']:
            raise ValueError('恢复副本摘要不符')
    return meta


def write_json(path,data):
    checked(path)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def push(source,mount,cache=CACHE):
    source,mount,cache=map(checked,(source,mount,cache))
    guard(source,mount,cache)
    if not source.is_dir() or not mount.is_dir():
        raise ValueError('指定已存在的完整采集目录和挂载目录')
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    sentinel=checked(cache/'archive.lock')
    if any(cache.iterdir()) and not sentinel.is_file():
        raise ValueError('本地缓存必须为空或为本工具的专用缓存目录')
    status=checked(cache/'status.json')
    with sentinel.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        last=json.loads(status.read_text()).get('latest_capture_id') if status.exists() else None
        result=dict(state='failed',latest_capture_id=last,preview_hz=1,source_deleted=False)
        try:
            entries=snapshot(source)
            key,folders=metadata(source)
            result.update(capture_id=key,file_count=len(entries),total_bytes=sum(i['size'] for i in entries.values()))
            document={'format':1,'capture_id':key,'files':entries}
            raw=json.dumps(document,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
            sha=hashlib.sha256(raw).hexdigest()
            ref=session(mount,key)
            if ref.exists() and checksum(ref)!=sha:
                raise ValueError('相同会话 ID 对应不同内容，拒绝覆盖')
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                temp=Path(scratch)
                previews(folders,temp/'full.gz',temp/'low.gz')
                for name,row in entries.items():
                    with regular(source/name).open('rb') as src:
                        publish(mount,obj(mount,row['sha256']),src,row['sha256'])
                if entries!=snapshot(source):
                    raise ValueError('归档期间源内容发生改变，未发布清单')
                publish(mount,ref,io.BytesIO(raw),sha)
                verify(key,mount,sha)
                history=checked(cache/'history')
                history.mkdir(mode=0o700,exist_ok=True)
                os.replace(temp/'low.gz',checked(history/(key+'.jsonl.gz')))
                if last is None or int(key[5:])>=int(last[5:]):
                    os.replace(temp/'full.gz',checked(cache/'latest.jsonl.gz'))
                    result['latest_capture_id']=key
                result.update(state='verified',manifest_sha256=sha,verified_at=datetime.now(timezone.utc).isoformat())
                receipt=checked(cache/'receipts')
                receipt.mkdir(mode=0o700,exist_ok=True)
                write_json(receipt/(key+'.json'),result)
        except Exception:
            result['state']='failed'
            write_json(status,result)
            raise
        write_json(status,result)
        return result


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest='command',required=True)
    for name in ('push','verify','restore'):
        p=commands.add_parser(name)
        p.add_argument('--mount',type=Path,required=True)
        p.add_argument('--cache',type=Path,default=CACHE)
        if name=='push':
            p.add_argument('source',type=Path)
        else:
            p.add_argument('capture_id')
            p.add_argument('--digest')
            if name=='restore':
                p.add_argument('destination',type=Path)
    a=cli.parse_args()
    if a.command=='push':
        result=push(a.source,a.mount,a.cache)
    else:
        session(a.mount,a.capture_id)
        receipt=checked(a.cache/'receipts'/(a.capture_id+'.json'))
        expected=a.digest or json.loads(regular(receipt).read_text())['manifest_sha256']
        if a.command=='verify':
            meta=verify(a.capture_id,a.mount,expected)
        else:
            meta=restore(a.capture_id,a.mount,a.destination,expected)
        result={'capture_id':a.capture_id,'files':len(meta['files']),'state':'verified'}
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
