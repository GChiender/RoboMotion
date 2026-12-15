"""Assemble all evidence for offline review. Retain failures and preserve hash-bound raw telemetry."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,sys,json,shutil
from s2r_contact.catalog import sha,load,write,require,csv_out

def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def copy(src,dest):
    require(not src.is_symlink() and src.is_file(),'source')
    dest.parent.mkdir(exist_ok=True,parents=True)
    with src.open('rb') as a,dest.open('xb') as b:shutil.copyfileobj(a,b,2**20)
    require(sha(src)==sha(dest),'copy')

def aggregate(src,prev,out):
    a=read(src/'normal-a/任务.csv')
    b=read(src/'fault-a/任务.csv')
    u=read(src/'normal-a/回执.csv')
    fine=read(src/'fine/全部.csv')
    tape=read(src/'tape/接入.csv')
    require([len(a),len(b),len(tape)]==[240,112,48],'coverage')
    old={(r['id'],r['model']):r for r in read(prev/'路径/逐圈.csv')}
    pairs=defaultdict(dict)
    for r in a+b:pairs[(r['site'],r['model'],r['case'])][r['mode']]=r
    dif=[]
    for (s,m,k),rows in sorted(pairs.items()):
        x,y=rows['hybrid'],rows['gpt']
        same=x['trace']==y['trace']
        ref=old[s,m] if k=='normal' else None
        dif.append(dict(site=s,model=m,condition=k,identical=int(same),hybrid=x['trace'],gpt=y['trace'],
             hybrid_end=x['reason'],gpt_end=y['reason'],old_ms=round(1000*float(ref['duration_s'])) if ref else '',
             new_ms=x['ms'],delta_ms=(int(x['ms'])-round(1000*float(ref['duration_s']))) if ref else '',
             previous_trace=ref['trace_sha'] if ref else ''))
    ref={(r['site'],r['model']):r['trace'] for r in a if r['mode']=='hybrid'}
    require(all(r['trace']==ref[r['site'],r['model']] for r in fine),'replay')
    for r in tape:
        folder=src/'tape'/r['folder']
        rec=load(folder/'case.json')
        require(sha(folder/'delivered.json')==r['delivered'] and sha(folder/rec['name']/'trace.npz')==r['trace'],'camera')
    def total(rows,k):return sum(int(r[k]) for r in rows)
    def maxval(rows,k):return max([float(r[k]) for r in rows if r[k]!=''] or [None])
    def minval(rows,k):return min([float(r[k]) for r in rows if r[k]!=''] or [None])
    def group(rows):
        return dict(n=len(rows),checks=total(rows,'pass_checks'),complete=total(rows,'returned'),review=total(rows,'review'),
            steps=total(rows,'acks'),invalid_accepted=total(rows,'unsound'),points=total(rows,'points'),
            clearance_min=minval(rows,'min_clearance'),resumes=total(rows,'resume'),resumes_bad=total(rows,'bad_restart'),
            terminal_still=total(rows,'stable'),nonzero_after_review=total(rows,'after_review'),
            distinct_traces=len({r['trace'] for r in rows}),issues=total(rows,'issues'),over_steps=total(rows,'over_steps'),
            peak_wheel_demand=maxval(rows,'max_nm'),distance=sum(float(r['distance']) for r in rows),
            duration_s=sum(int(r['ms']) for r in rows)/1000,reasons=Counter(r['reason'] for r in rows))
    receipts=[r for r in fine if r['kind']=='receipt']
    require(len(fine)==sum(int(r['acks'])+int(r['resume']) for r in a if r['mode']=='hybrid'),'substep coverage')
    p=[r for r in dif if r['condition']=='normal']
    recap=dict(normal=group(a),fault=group(b),geometry=len({r['map_sha'] for r in a}),labels=len({r['label'] for r in a}),
          identical=sum(r['identical'] for r in p),identical_faults=sum(r['identical'] for r in dif)-sum(r['identical'] for r in p),
          delta_ms=[minval(p,'delta_ms'),maxval(p,'delta_ms')],receipt=dict(max_mm=maxval(u,'mm'),max_deg=maxval(u,'deg'),
          max_v=maxval(u,'speed_mm_s'),max_g=maxval(u,'spin'),max_xyz=maxval(u,'spin_xyz'),
          over_xyz=sum(float(r['spin_xyz'])>.05 for r in u),max_icp_mm=maxval(u,'icp_mm')),
          substeps=dict(windows=len(fine),receipts=len(receipts),samples=total(fine,'points'),matched=total(fine,'matched'),
               passed=total(fine,'all_ok'),endpoints=total(fine,'sample_ok'),max_error=maxval(fine,'max_error'),
               max_v=maxval(receipts,'max_v'),max_g=maxval(receipts,'max_g'),max_mm=maxval(receipts,'max_m')*1000),
          rgb=dict(n=len(tape),veto=Counter(int(r['veto_ms']) for r in tape),review=Counter(int(r['review_ms']) for r in tape),
               stable=total(tape,'stable_final'),max_mm=maxval(tape,'max_mm'),speed_range=[minval(tape,'speed'),maxval(tape,'speed')],
               zero_latency=[minval(tape,'command_zero_ms'),maxval(tape,'command_zero_ms')],
               still_after_veto=[minval(tape,'stable_ms'),maxval(tape,'stable_ms')]))
    out.mkdir()
    csv_out(out/'配对.csv',dif)
    write(out/'摘要.json',recap)
    print(json.dumps(recap,ensure_ascii=False),flush=True)
    for folder in ['full','fault','tape','normal-a','fault-a','fine']:
        for f in sorted((src/folder).rglob('*')):
            if f.is_file():copy(f,out/f.relative_to(src))
    copy(prev/'路径/逐圈.csv',out/'既有路线.csv')
    copy(prev.parent/'全图制动01/地图.json',out/'地图.json')


if __name__=='__main__':aggregate(*map(Path,sys.argv[1:]))
