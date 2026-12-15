"""Check episode coverage independently from the segmentation implementation."""
import sys,statistics
from collections import Counter
from pathlib import Path
from .scene_compare import csv_rows,key
from .scene_windows import dump,read,D,save,require,SECTIONS

def run(out):
    def rows(label):return csv_rows(out/(label+'.csv'))
    pairs=rows('原始双视')
    ids={(r['session'],int(r['seq'])):r for r in pairs}
    require(len(ids)==len(pairs)==11701,'pairs')
    summary=rows('窗口汇总')
    windows=rows('无提示窗口')
    for item in summary:
        group=item['period']
        session='C' if group=='C' else 'D'
        lo,hi=SECTIONS[group]
        def clean(i):
            r=ids[session,i]
            bits=int(r['full']) | (0 if item['branch']=='terminal' else int(r['first']))
            if item['branch']=='scene_only':return not(bits&1)
            if item['branch']=='person_only':return not(bits&6)
            return not bits and (item['branch']!='valid_both' or int(r['valid']))
        def continuous(i):
            return all(0<int(ids[session,i][k])-int(ids[session,i-1][k])<=int(item['gap_ms'])*10**6 for k in ('t0','t2'))
        def time(i):return min(int(ids[session,i][k]) for k in ('t0','t2'))
        expected={i for i in range(lo,hi+1) if clean(i)}
        actual=[]
        blocks=[x for x in windows if all(item[k]==x[k] for k in ('period','branch','gap_ms'))]
        for x in blocks:
            a,b=int(x['start']),int(x['end'])
            require(a<=b and a-1 not in expected or a<=b and not continuous(a),'start')
            require(b+1 not in expected or not continuous(b+1),'end')
            require(all(continuous(i) for i in range(a+1,b+1)),'gap')
            require(round(float(x['span_ms'])*1e6)==time(b)-time(a),'duration')
            actual.extend(range(a,b+1))
        require(actual==sorted(expected) and len(expected)==int(item['quiet']),'quiet interval')
    alarms=rows('保留告警')
    require(len(alarms)==9 and all(r['first']=='2' and r['full']=='8' for r in alarms),'unresolved')
    frames=rows('主操作逐帧')
    fr={key(r):r for r in frames}
    require(len(frames)==len(fr)==1152,'V10 frames')
    hits=Counter()
    for (i,c),r in fr.items():
        pair=ids['D',i]
        require(pair['sha256'+c[-1]]==r['sha256'] and pair['full'+c[-1]]==r['final'],'D decision')
        if r['obstacle']=='1':
            hits['all']+=1
            hits['no_box']+=int(r['box']=='0')
            hits['threshold']+=int(float(r['score'])>.52)
            hits['all_floor']+=int(r['floor']=='126')
    comp=rows('跨圈复核')
    require(len(comp)==1632,'visual sample')
    for x in comp:
        ref=int(x['ref_seq']),x['camera']
        a,b=int(fr[key(x)]['final']),int(fr[ref]['final'])
        require(4572<=ref[0]<=4625<int(x['seq']),'noncausal reference')
        require(fr[ref]['sha256']==x['ref_sha256'] and fr[key(x)]['sha256']==x['sha256'],'image')
        require((int(x['scene_diff']),int(x['human_diff']),int(x['any_diff']))==(bool(a&1)!=bool(b&1),bool(a&6)!=bool(b&6),bool(a)!=bool(b)),'counter')
    humans=rows('人员证据')
    movement=[]
    for status in ('near_in_lane','uncertain','outside_near_lane'):
        obs=[r for r in humans if r['status']==status]
        data=[r for r in obs if r['raw_px_s'] and r['compensated_px_s'] and r['ego']=='1' and r['ego_match']=='1']
        raw=[float(r['raw_px_s']) for r in data]
        compn=[float(r['compensated_px_s']) for r in data]
        movement.append(dict(status=status,n=len(obs),clipped=sum((r['side']=='1' or r['bottom']=='1') for r in obs),
           valid=len(data),raw_px_s=statistics.median(raw),adjusted_px_s=statistics.median(compn),
           smaller=sum(a>b for a,b in zip(raw,compn)),zero=compn.count(0)))
    save(out/'帧间运动.csv',movement)
    invalid=[]
    for r in read(D/'frames.jsonl')[2*4473:2*4496]:
        if r['strict']:continue
        for k,y in r['refs'].items():
            invalid.append(dict(seq=r['seq'],camera=r['camera'],stream=k,**y))
    require(len(invalid)==3 and len([y for y in invalid if y['previous_host_gap_ns']>20000000])==1,'gap evidence')
    save(out/'关联中断.csv',invalid)
    dump(out/'复核.json',dict(pair_count=len(ids),groups=len(summary),intervals=len(windows),frame_count=len(frames),scene=hits,
                   occ=len(humans),comparisons=len(comp),cases=len(rows('难例')),retained=len(alarms)))
if __name__=='__main__':run(Path(sys.argv[1]))
