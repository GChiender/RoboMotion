"""Read-only alignment audit of D-session packets and COPY data. No database or device writes."""
from pathlib import Path
import csv,gzip,json,sys,hashlib,io,re,collections,itertools
import numpy as np

PLAN='a2b1c0bb81648d282f00065b75d2bfae560007afc7486055615cd0886e46172d'
RUN='p30w-turn-20261212t100859z'
STATE=('q','dq','tau','motor_temp','pcb_temp','state_num','err_num','heart')
AGE={'imu':10,'cmd':100,'target':4}

def need(ok,reason):
    if not ok:raise ValueError(reason)

def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()

def causal(board,mono,src,arrival,limit_ns):
    src=np.asarray(src,dtype=np.int64)
    arrival=np.asarray(arrival,dtype=np.int64)
    need(src.shape==arrival.shape and len(src) and np.all(np.diff(src)>0)
         and np.all(np.diff(arrival)>=0),'clock')
    i=np.minimum(np.searchsorted(src,board,side='right'),np.searchsorted(arrival,mono,side='right'))-1
    return np.where((i>=0)&(np.asarray(board)-src[i]<=limit_ns),i,-1)

def array_equal(text,want):
    width=int(np.prod(want.shape[1:]))
    missing=','.join(['nan']*width)
    data=[missing if v=='\\N' else v.replace('{','').replace('}','') for v in text]
    if any(x.count(',')!=width-1 for x in data):return False
    values=np.fromstring(','.join(data),sep=',')
    return values.size==want.size and np.array_equal(values,want.reshape(-1),equal_nan=True)

def stat(x):
    arr=np.asarray(x,dtype=float)
    return dict(n=len(x),min=float(arr.min()),median=float(np.median(arr)),p95=float(np.percentile(arr,95)),max=float(arr.max()))

class Inputs:
    def __init__(self,backup,raw):
        self.backup=backup
        self.raw=raw
        f=backup/'待传清单.json'
        need(f.resolve()==f and sha(f)==PLAN,'source plan')
        data=json.loads(f.read_bytes())
        self.files={}
        self.used=set()
        for e in data['entries']:
            k=e['relative_to_authorized_root'].split('/',3)[-1]
            need(k not in self.files and not Path(k).is_absolute() and '..' not in Path(k).parts,'entry')
            self.files[k]=e

    def at(self,name):
        meta=self.files[name]
        group,rel=name.split('/',1)
        need(group in ('索引','原始'),'group')
        f=(self.backup if group=='索引' else self.raw)/rel
        need(f==f.resolve() and f.is_file(),'path')
        if name not in self.used:
            need(f.stat().st_size==meta['bytes'] and sha(f)==meta['sha256'],'archive source '+name)
            self.used.add(name)
        return f

    def data(self):
        with np.load(self.at('索引/全场母源.npz'),allow_pickle=False) as z:return dict(z)

    def path(self,k):return self.at('索引/PostgreSQL/'+k+'.copy.txt.gz')

    def batches(self,k):
        with gzip.open(self.path(k),'rt',encoding='utf-8') as h:
            while rows:=list(itertools.islice(h,1024)):
                yield [r.rstrip('\n').split('\t') for r in rows]


def relational(inp,d):
    schema=json.loads(inp.at('索引/PostgreSQL/schema.json').read_bytes())
    run,=next(inp.batches('runs'))
    need(run[0]==RUN==schema['run_id'] and run[1]=='P30W-C0-HW0D3' and run[3]==schema['sha256']==inp.files['索引/全场母源.npz']['sha256'],'run')
    need(run[5]=='{'+','.join(d['joint_names'])+'}' and tuple(map(int,run[6:10]))==(d['send_ns'][0],d['send_ns'][-1],len(d['q']),len(d['raw_imu'])),'run clocks')
    counts={}
    for name,pre in [('imu','raw_imu_'),('joints','')]:
        i=0
        for rows in inp.batches(name):
            n=len(rows)
            sl=slice(i,i+n)
            parts=list(zip(*rows,strict=True))
            need(all(r==RUN for r in parts[0]),'id')
            for j,k in enumerate(('send_ns','rx_ns'),1):
                need(np.array_equal(np.array(parts[j],np.int64),d[pre+k][sl]),'timestamp '+k)
            if name=='imu':
                need(array_equal(parts[3],d['raw_imu'][sl]),'imu')
            else:
                for j,k in enumerate(STATE,3):
                    need(array_equal(parts[j],d[k][sl]),'feedback '+k)
                for j,k in [(11,'sequence_start'),(14,'all_valid')]:
                    need(parts[j]==tuple('t' if b else 'f' for b in d[k][sl]),'mask '+k)
                for j,k in enumerate(('imu','cmd','target'),15):
                    need(array_equal(parts[j],d[k][sl]),'joint observation '+k)
            i+=n
        need(i==len(d[pre+'send_ns'])==schema['tables'][name]['rows'],'coverage')
        counts[name]=i
        print('aligned COPY',name,i,flush=True)
    return counts


def check_alignment(d):
    out={}
    for k,age in AGE.items():
        p='raw_'+k
        send=d[p+'_send_ns']
        i=causal(d['send_ns'],d['mono_ns'],send,d[p+'_mono_ns'],age*1000000)
        good=i>=0
        need(np.array_equal(i,d[k+'_index']) and np.array_equal(good,d[k+'_valid']),'causality '+k)
        need(np.array_equal(d[k][good],d[p][i[good]]) and np.isnan(d[k][~good]).all(),'selection')
        age_ms=(d['send_ns'][good]-send[i[good]])/1e6
        out[k]=dict(age_ms=stat(age_ms),missing=int((~good).sum()),records=len(send))
    valid=np.logical_and.reduce([d[k+'_valid'] for k in AGE])
    need(np.array_equal(valid,d['all_valid']),'combined')
    return dict(all_valid=int(valid.sum()),incomplete=int((~valid).sum()),streams=out)

def inspect(backup,raw,out):
    inp=Inputs(backup,raw)
    d=inp.data()
    res=dict(manifest=PLAN,alignment=check_alignment(d),tables=relational(inp,d),inputs=sorted(inp.used))
    with out.open('x') as f:json.dump(res,f,ensure_ascii=False,indent=2)

if __name__=='__main__':inspect(*(Path(a).absolute() for a in sys.argv[1:]))
