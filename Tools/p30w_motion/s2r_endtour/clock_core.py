"""Inputs and typed, offline-only I/O for the independent timing audit."""
from pathlib import Path
from hashlib import sha256, file_digest
import csv,json

PACKAGE=Path(__file__).resolve().parent
SUITES=PACKAGE.parents[2]/'unit_tests'
HERE=SUITES/'task_p30w_s2r_endtour/clock'
NEW=HERE.parent/'main/长测'
OLD=SUITES/'task_p30w_s2r_continuum/main/长测'
HISTORY=SUITES/'task_p30w_s2r_sameworld/history'
LAB=(Path.home() / 'Workspace/RoboDog/实验')
D='手动双向三圈_20261212T100859Z'
B='步控_20261212T020144_818778464Z'
MS=1_000_000
STEP=20*MS
FRESH=250*MS
WARM=8
PERIOD=5301
PREVIOUS=13456
CURRENT=17940
PLAN='9dd79e2f603f056da8683c86008084da3a6a8770e4331b62081e7bc868c5e8ff'
HISTORICAL='ee34fcc98dd15b096dcac8755d0ea2036eb11803f43ea2ff5cd6e83a45c1b299'
ORIGINAL='4ef7f98cf1887b4f9cd072ea9e52fb02b14b41ccae4b399a16cfcefe55380644'
CAPTURE='7a740f17b76e11811235dd3bc237b114565e3efac9e1a0f8f45137251807f3d2'
OLD_INPUT='97c6359456e24a02d4da4d4ffa287d0440a4201e6f494c1b26fe6cb864c67cc4'
SIDES=('0','2')
BITS=['first0_alarm','first2_alarm','full0_alarm','full2_alarm']
OUT=['terminal0','terminal2','detail0','detail2',*BITS,'crops']

def require(ok,reason):
    if not ok:raise ValueError(reason)

def sha(f):
    require(f.is_file() and not f.is_symlink() and f.resolve()==f,'unverified local file '+f.name)
    with f.open('rb') as stream:return file_digest(stream,'sha256').hexdigest()

def pin(f,key):
    require(sha(f)==key,'signature '+str(f))
    return f

def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()

def digest(obj):return sha256(canonical(obj)).hexdigest()

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=csv.DictReader(f)
        require(len(rows.fieldnames)==len(set(rows.fieldnames)), 'column names')
        result=list(rows)
    require(result and all(None not in r and None not in r.values() for r in result),'empty or ragged')
    return result

def save(path,rows):
    require(rows and all(row.keys()==rows[0].keys() for row in rows),'missing rows or fields')
    with path.open('x',encoding='utf-8-sig',newline='') as fd:
        out=csv.DictWriter(fd,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def load(f):return json.loads(f.read_bytes())
def write(f,o):
    with f.open('x',encoding='utf-8') as fd:json.dump(o,fd,ensure_ascii=False,allow_nan=False,indent=2)
