"""Extract just the pinned CPython runtime under a private virtual prefix. No conda installation required."""
from pathlib import Path
from kit_build import check,sha
import ctypes,io,tarfile,zipfile,json,re,csv,os,sys
PINS={'基础包.csv':'8058765cfccbfa82b3dd6c550f46cb8f4d9cfd369634644a687176bf9d998d3d',
      '依赖包.csv':'d0c7665ad649c79aef9967ee6b9488bd8dadf1ed40fd7bab6a57c443b113e917',
      'conda/explicit.txt':'7cdc9a75e6f2dc8f3deef986b4c162924bdd90ad8f036ada855d3e7ecea75628',
      'wheels/requirements.txt':'e9e39e2fa06b9d2558f8bbb7dc9a630c4a6be268b04fb41c980d0975398accb0',
      'local.tar':'6ceab26b5cfeb669da4cb463911576ce80709b728a9d66b661fd79b3d2b40b45',
      '直接依赖.csv':'70b60be44a3e5f76cf308a76eae80a7c3adf7715d0e8eeeec8b1e93068dd92d8'}
def pinned(f,digest):
    check(f.resolve()==f.absolute() and f.is_file() and sha(f)==digest,'mismatch '+f.name)
def verify(kit):
    for name,digest in PINS.items():
        pinned(kit/name,digest)
    groups=[]
    for label,folder,lock in [('基础包.csv','conda','explicit.txt'),('依赖包.csv','wheels','requirements.txt')]:
        with (kit/label).open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        expected={r['archive'] for r in rows}|{lock}
        check(expected=={f.name for f in (kit/folder).iterdir()},'extra or missing package')
        for r in rows:pinned(kit/folder/r['archive'],r['sha256'])
        groups.append(rows)
    return groups
def unpack(blob):
    z=ctypes.CDLL('libzstd.so.1')
    z.ZSTD_getFrameContentSize.restype=ctypes.c_ulonglong
    count=z.ZSTD_getFrameContentSize(blob,len(blob))
    if count==2**64-1:count=16*1024*1024
    check(0<count<=260*1024*1024,'invalid frame')
    data=ctypes.create_string_buffer(count)
    z.ZSTD_decompress.restype=ctypes.c_size_t
    n=z.ZSTD_decompress(data,count,blob,len(blob))
    check(n<=count,'bad decompression')
    return tarfile.open(fileobj=io.BytesIO(data.raw[:n]),mode='r:')
def rebase(payload,placeholder,mode):
    old=placeholder.encode()
    prefix=b'/opt/p30'
    if mode=='text':
        return payload.replace(old,prefix)
    check(mode=='binary' and len(prefix)<=len(old),'invalid binary prefix')
    def patch(m):
        part=m.group()
        result=part.replace(old,prefix)
        return result+b'\0'*(len(part)-len(result))
    return re.sub(re.escape(old)+b'[^\0]*\0',patch,payload)
def item_name(name,noarch):
    relative=Path(name)
    check(relative.parts and not relative.is_absolute() and '..' not in relative.parts and name==str(relative),'unsafe tar member')
    if noarch and relative.parts[0]=='site-packages':
        return Path('lib/python3.11')/relative
    return relative
def seed(kit,blank):
    rows,_=verify(kit)
    blank.mkdir(mode=0o700)
    links=[]
    edits=0
    for r in rows:
        with zipfile.ZipFile(kit/'conda'/r['archive']) as z:
            info,=[s for s in z.namelist() if s.startswith('info-')]
            package,=[s for s in z.namelist() if s.startswith('pkg-')]
            with unpack(z.read(info)) as src:
                index=json.load(src.extractfile('info/index.json'))
                records={x['_path']:x for x in json.load(src.extractfile('info/paths.json'))['paths']}
            with unpack(z.read(package)) as src:
                for member in src:
                    path=blank/item_name(member.name,index.get('noarch')=='python')
                    if member.isdir() or member.name.startswith("info/"):continue
                    spec=records.pop(member.name)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    if member.issym() or member.islnk():
                        links.append((path,member.linkname,member.issym()))
                        continue
                    check(member.isfile(),'unsafe file type')
                    data=src.extractfile(member).read()
                    if spec.get('prefix_placeholder'):
                        data=rebase(data,spec['prefix_placeholder'],spec['file_mode'])
                        edits+=1
                    with path.open('xb') as out:out.write(data)
                    path.chmod(member.mode&0o755)
                check(not records,'missing conda object')
    for path,target,symbolic in links:
        dest=(path.parent if symbolic else blank)/target
        check(not os.path.isabs(target) and dest.resolve().is_relative_to(blank.resolve()),'unsafe link')
        if symbolic:path.symlink_to(target)
        else:os.link(dest,path)
    print('seeded',len(rows),'archives',len(links),'links',edits,'relocations',flush=True)
if __name__=='__main__':
    seed(*map(Path,sys.argv[1:]))
