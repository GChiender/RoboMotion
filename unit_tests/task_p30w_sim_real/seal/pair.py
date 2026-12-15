"""Offline two-session preflight. Verify opaque inputs, never authorize unblinding."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import seal_session as seal


def checked(root,spec):
    name,out,trusted=spec
    seal.require(seal.process(root,name,out,trusted)=='OK')
    p=Path(out).expanduser().absolute()
    with ExitStack() as stack:
        dest=seal.directory(stack,p.parent)
        folder=seal.directory(stack,root/name)
        with seal.regular(dest,p.name) as f:
            blob=f.read()
        seal.require(hashlib.sha256(blob).hexdigest()==trusted)
        record=json.loads(blob,object_pairs_hook=seal.unique)
        files=record['files']
        def lifecycle(filename):
            with seal.regular(folder,filename) as f:
                data=f.read(seal.BLOCK+1)
            seal.require(hashlib.sha256(data).hexdigest()==files[filename]['sha256'])
            return json.loads(data,object_pairs_hook=seal.unique)
        session=lifecycle('session.json')
        status=lifecycle('capture.json')
        seal.require(session.get('capture_only') is True and 'frozen-input.json' not in files)
        raw={row['sha256'] for key,row in files.items() if key.startswith('raw/')}
        seal.require(raw and len(raw)==status['closed_segments'])
        return session,status,raw


def check_pair(root,calibration,blind):
    a,x,raw_a=checked(root,calibration)
    b,y,raw_b=checked(root,blind)
    seal.require(a['capture_id']!=b['capture_id'] and not raw_a.intersection(raw_b))
    seal.require(a['device']==b['device'] and a['urdf_sha256']==b['urdf_sha256'])
    seal.require(x['start_unix_ns']<x['stop_unix_ns']<y['start_unix_ns']<y['stop_unix_ns'])
    if a['boot_id']==b['boot_id']:
        seal.require(x['stop_mono_ns']<y['start_mono_ns'])
    return 'integrity_only'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for role in ['calibration','blind']:
        parser.add_argument('--'+role,nargs=3,required=True,metavar=('SESSION','MANIFEST','SHA256'))
    args=parser.parse_args(argv)
    try:
        check_pair(seal.ROOT,args.calibration,args.blind)
    except (OSError,ValueError,TypeError,AttributeError,KeyError,RecursionError):
        print('未通过两场预检。请核对文件、角色、身份、时间范围和独立摘要。',file=sys.stderr)
        return 2
    print('两场字节与元数据预检通过。未解码，未核验动作和盲验资格。')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
