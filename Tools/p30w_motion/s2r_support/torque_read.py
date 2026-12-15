"""Verify all turn observations against their original compressed records."""
import gzip
import json
import struct
import numpy as np
from s2r_unified.periodic_input import source,sha,TOPICS
from s2r_transfer.sessions import decode, NAMES, require
from s2r_response.drive_read import read, HERE

PARTS={'CL2':[505,506],'CL3':[562,563],'CR1':[633,634],'CR2':[643,644],'D12':[24,25,26]}
OLD='422bd5986ab3da88024e591aca9ee066e8e293a66f215ea23eaf84b0b7e301c1'
PINS={
    'C505':'1d194d38589aec59ba3ac1f14563e8d31366b684dfcebd9bfb40f887b3b62e53',
    'C506':'b424627b6274fdbc63d2095740bdd466e740c1dfb79d6703c47ca34483926727',
    'C562':'9e1cf93041e49b1274875df25b4e2e6e6c948716f3c631c4f6b57667550b55d5',
    'C563':'5d25aebfb2ecb0316b4fdc0eb98bcc22e91eb9010aa4b88b0ecd4648a32a60f2',
    'C633':'8c89e4f9ad60b1fd17a97ef66b6e25a77dfccad1df7e1f97db9190bcbbaf0ac8',
    'C634':'6403b1caea620015ea3a9256c6929bb2f4412168fabf6853006e68f43109b68e',
    'C643':'6bd8824972849896260975daf378cad1a17cfba890b2f50a79d79bc395cced02',
    'C644':'319c7679feffec77559c841682181e46e4ede3ced97766d4712e214f1159e45a',
    'D24':'cbccb14792cfa00d477387a0c5c35039b71087e009fed7ebfb9a492d6b04d292',
    'D25':'1b45429d9ed3b35ed07d29cad1fb93f9100ac6647191efe91c78fb5ab74124e0',
    'D26':'61d2913afb030e2bcb5e0d145382fabcf0a2971e5a7c7752fbd537e5a1d81c24',
}


def prior():
    f=HERE/'正式/冻结.json'
    require(sha(f)==OLD,'reference')
    return json.loads(f.read_text())['selected']


def verify(r):
    key=r['key']
    jobs=source(key[0])[0]
    expected={'state':(r['t0'],r['state']),'target':(r['x'],r['u'])}
    rows={k:[] for k in expected}
    for n in PARTS[key]:
        p=jobs[n-1][2]
        require(sha(p)==PINS[key[0]+str(n)],'raw pin')
        for i,row in enumerate(gzip.decompress(p.read_bytes()).splitlines(),1):
            _,h,k,z=row.split(b',',3)
            k=TOPICS.get(k)
            if k not in rows:
                continue
            t=struct.unpack('<q',bytes.fromhex(z[35:51].decode()))[0]
            arr=expected[k][0]
            if arr[0]<=t<=arr[-1]:
                stamp,val=decode(k,bytes.fromhex(z[1:-2].decode()))
                rows[k].append((stamp,n,i,val,int(h)))
    result=[]
    for k,block in rows.items():
        stamps,n,i,x,h=zip(*block)
        t,vals=expected[k]
        np.testing.assert_array_equal(stamps,t)
        np.testing.assert_array_equal(vals,x)
        require(min(np.diff(h))>=0,'host order')
        result.append(dict(series=key,channel=k,first_shard=n[0],first_row=i[0],last_shard=n[-1],last_row=i[-1],
            first_ns=t[0],last_ns=t[-1],source_sha=r['summary']['source_sha'],count=len(t),
            compare_count=r['summary']['states' if k=='state' else 'targets'],
            max_board_ns=max(np.diff(t)),max_host_ns=max(np.diff(h)),rx_gaps=sum(np.diff(h)>20_000_000)))
    return result
