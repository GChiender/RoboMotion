"""Reconstruct warning opportunities and payload evidence separately."""
from argparse import ArgumentParser
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import csv
import json
from s2r_transfer.sessions import DEVICE,SHA,sha,require
from .clock import MS, CADENCE, KEYS, WINDOWS, fit, score
from .clock_raw import read, neighborhoods, PINS, receive


def axis(event,key):
    return event[key] - int(key=='ordinal')  # target is the final message before the gap


def evaluate(events,spans):
    models={lane:fit(events,lane) for lane in CADENCE}
    records, counts, residuals, errors = [], [], [], {}
    for row in spans:
        tag,k = row['span'], row['lane']
        block = [e for e in events if e['span']==tag and e['channel']==k]
        require(len(block)==row['board_bad'],'count')
        long = [r for r in block if r['board_gap']>10*MS]
        case = dict(group='fit' if tag=='C1' else 'check',span=tag,channel=k)
        for prev,cur in zip(long,long[1:]):
            error={key:axis(cur,key)-axis(prev,key)-models[k][key] for key in KEYS}
            errors[tag,k,cur['order']]=error['ordinal']
            residuals.append(dict(**case,order=cur['order'],anchor_order=prev['order'],
                issue_board=prev['board'],issue_host=prev['host'],
                predicted_ordinal=axis(prev,'ordinal')+models[k]['ordinal'],
                actual_ordinal=axis(cur,'ordinal'),count_error=error['ordinal'],
                board_error_ns=error['previous_board'],host_error_ns=error['previous_host']))
        for key,last in zip(KEYS,[row['samples'],row['last_ns'],row['end']]):
            predicted={axis(e,key)+models[k][key]:e for e in long}
            truth={axis(e,key):e for e in block}
            require(len(truth)==len(block),'collision')
            # For host cutoffs only a strict upper bound is needed for these captures.
            if predicted and key=='previous_host':
                require(max(predicted)-max(WINDOWS[key])>last,'ambiguous host tail')
            for radius in WINDOWS[key]:
                ident=dict(**case,axis=key,radius=radius)
                pairs=score([axis(e,key) for e in long],list(truth),last,models[k][key],radius)
                c=Counter(status for _,_,status in pairs)
                require(c['hit']+c['miss']+c['cold']==len(block),'event accounting')
                require(c['hit']+c['false']+c['cut']==len(long),'alert accounting')
                counts.append(dict(**ident,samples=row['samples'],gaps=len(block),anchors=len(long),
                                   cold=c['cold'],hit=c['hit'],miss=c['miss'],false=c['false'],cut=c['cut']))
                for due,actual,status in pairs:
                    anchor=predicted.get(due,{})
                    records.append(dict(**ident,anchor_order=anchor.get('order'),issue_board=anchor.get('board'),
                        issue_host=anchor.get('host'),prediction=due,actual=actual,
                        order=truth.get(actual,{}).get('order'),status=status))
    return models,counts,records,residuals,errors


def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def execute(dest):
    events,spans=read('事件'),read('各段')
    models,counts,records,residuals,errors=evaluate(events,spans)
    raw=neighborhoods(events,spans,errors)
    from .clock_report import report, short_gaps
    arrivals=receive(events,raw,residuals,models)
    text,summary=report(models,counts,residuals,raw)
    dest.mkdir(exist_ok=False)
    write(dest/"预警收包.csv",arrivals)
    for name,rows in [('短间隔',short_gaps(raw)),('预报',records),('分段',counts),('周期残差',residuals),('原包邻域',raw)]:
        write(dest/(name+'.csv'), rows)
    (dest/'汇总.json').write_text(json.dumps(dict(device=DEVICE,urdf=SHA,pins=PINS,models=models,
        summary=summary),ensure_ascii=False,indent=2)+'\n')
    (dest/'报告.md').write_text(text)
    print('PASS',len(counts),len(residuals),len(raw))


def main():
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    if not args.verify:
        execute(args.dest)
        return
    with TemporaryDirectory() as d:
        copy=Path(d)/'copy'
        execute(copy)
        for item in copy.iterdir():
            require(sha(args.dest/item.name)==sha(item),'mismatch '+item.name)


if __name__=='__main__':
    main()
