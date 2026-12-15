"""Anonymous local review of frozen optic CSVs. No network or image resources."""
import csv
import hashlib
import io
import json
from pathlib import Path

LOCK={
'停后窗口.csv':'66423f81293197882e30c7b73724fe47547e722ee0620d6af558aa4f9eed049d',
'故障.csv':'132f66b9ecf8cc1d5aeb76aa0b5f2602afc4114d6068cc28943aa33a93ed876a',
'标注帧.csv':'170be9b730ae6f6ccafaca9869ed1f7a9f1a5331ca7005bbe5aab7305eb8f2ed',
'逐对.csv':'0d234281feb0b96332741689b3b7c0aaa5f80292234c0e51a8aa43b962ece84b'}
MODES=['archive','clean','blur9','blur33','cover25','cover50','dark','black','old20']


def collect(root):
    source=Path(root)/'optic/正式'
    def read(name):
        payload=(source/name).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=LOCK[name]:
            raise ValueError('Changed frozen optic file '+name)
        return list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))

    stops=read('停后窗口.csv')
    observations=read('逐对.csv')
    groups=[]
    keys=('quiet','valid','alarm','early','person','video0_alarm','video2_alarm','candidate')
    for row in stops:
        data=[]
        best=pos=-1
        start=last=None
        for q in observations:
            if q['window']!=row['window']:continue
            flags=sum(int(q[k])<<i for i,k in enumerate(keys))
            seq=int(q['seq'])
            now=int(q['board_ns'])
            if flags&128:
                if last is None or now-last>150000000 or data[-1][0]+1!=seq:
                    start=now
                    idx=len(data)
                if now-start>best:
                    pos=idx
                    best=now-start
                last=now
            else:last=None
            data.append([seq,round(float(q['after_zero_ms'])*1000),round(float(q['age_ms'])*1000),
                         round(float(q['skew_ms'])*1000),round(float(q['max_gyro'])*10000),
                         round(float(q['max_wheel'])*10000),flags])
        if len(data)!=int(row['pairs']) or round(max(0,best)/1e6,3)!=float(row['candidate_ms']):
            raise ValueError('window identity')
        groups.append(dict(name=row['name'].split('_',1)[1],duration=float(row['duration_ms']),
                      pairs=len(data),quiet=int(row['quiet_pairs']),count=int(row['candidate_pairs']),
                      warnings=int(row['quiet_warning']),span=float(row['candidate_ms']),pos=pos,data=data))
    primary=read('标注帧.csv')
    ars=[dict(r,mode='archive',alarm=r['archive_alarm'],scene=r['archive_scene']) for r in primary]
    index={(q['mode'],q['sha256']):q for q in ars+primary+read('故障.csv')}
    pairs={}
    for q in primary:
        if q['group']!='main':continue
        k=int(q['batch'])
        risk=int(q['obstacle']) or q['occupied']=='1'
        states=[]
        for mode in MODES:
            r=index[mode,q['sha256']]
            states.append(int(r['alarm'])+2*int(r['obstructed'])+4*int(r['scene']))
        pairs.setdefault(k,{})[q['camera']]=[int(q['segment']),int(q['idx']),int(risk),states]
    if len(pairs)!=48 or not all(len(p)==2 and any(z[2] for z in p.values()) for p in pairs.values()):
        raise ValueError('missing paired truth')
    stats={}
    for i,mode in enumerate(MODES):
        def missed(bits):
            return sorted(k for k,p in pairs.items() if not any(z[3][i]&bits for z in p.values()))
        rr=[q for (m,_),q in index.items() if m==mode]
        stats[mode]=dict(miss=missed(1),held=missed(3),
          false=sum(int(q['alarm']) for q in rr if q['clear']=='1'),
          single=sum(q['alarm']=='0' for q in rr if q['group']=='main' and
                     (q['obstacle']=='1' or q['occupied']=='1')),
          restart=sum(q['scene']=='1' and q['obstacle']=='0' for q in rr if q['group']=='restart'))
    return dict(windows=groups,pairs=pairs,stats=stats,modes=MODES)


def render(root):
    page=Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    payload=json.dumps(collect(root),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if page.count('@@DATA@@')!=1:raise ValueError('template marker')
    return page.replace('@@DATA@@',payload.replace('<',r'\u003c'))
