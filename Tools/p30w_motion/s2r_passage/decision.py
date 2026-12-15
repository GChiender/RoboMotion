"""Read-only offline admission against one frozen generation. Never executes a job."""
from hashlib import sha256
from io import StringIO
import csv,json,sys
from .study import HERE,planner
from .verdict import gate

PINS={
    '核验/任务.csv':'9f036c1ba5a8ff40d8d00e77ba228a5f8e4adc85e624eb1e673ffcfa361fa524',
    '汇总/路线.csv':'b910a54a6ba6d2b7621091e12223e48ebb4c591d0a9bbc01cd86ab57b309f730',
    '实验/设计.json':'31bc088c6581bbed3960b3511c1eadea2260c39140597ad21e305984c0dff251',
    '../../task_p30w_s2r_refuge/layout/正式/地图.json':'977b8639293ce07e6d62000d4c8667e357c61ab1c843cb2c608dab203a85117a',
    '../../task_p30w_s2r_refuge/layout/正式/通道.json':'cd1bb02ad2e86e48809ede8db074576ab24603a08aaac069208e822b7119982c',
    'plan.md':'7c62a79ae8fbd10badb491a048675f95a0076d48b28948a376a4a48a21c2bde0',
}

def pinned(name):
    path=HERE/name
    if path.is_symlink() or path.resolve()!=path.absolute().parent.resolve()/path.name:
        raise ValueError('invalid path')
    data=path.read_bytes()
    if sha256(data).hexdigest()!=PINS[name]:
        raise ValueError('changed')
    text=data.decode('utf-8-sig')
    if name.endswith('.csv'):return list(csv.DictReader(StringIO(text)))
    if name.endswith('.json'):return json.loads(text)
    return text


def review(site):
    def verdict(reason):
        return dict(site=site,device=False,started=False,reason=reason,
                    result='OFFLINE_ONLY' if reason=='OFFLINE_ONLY' else 'REVIEW')
    if site not in planner.SITES:return verdict('UNKNOWN')
    try:
        pinned('plan.md')
        scene=pinned('../../task_p30w_s2r_refuge/layout/正式/地图.json')[site]
        zone=pinned('../../task_p30w_s2r_refuge/layout/正式/通道.json')[site]['zone']
        path=planner.select(scene,zone)
        closure=pinned('实验/设计.json')['closures'][site]
        row,=[r for r in pinned('汇总/路线.csv') if r['site']==site]
        runs=[r for r in pinned('核验/任务.csv') if r['site']==site and r['layout']=='new' and r['branch']=='avoid']
        connected=bool(path['legs'])
        reason=gate(runs,connected)
        if (scene['id']!=site or closure!=dict(path,cells=[zone]) or
            row['device']!='0' or row['connected']!=str(int(connected)) or
            len(runs)!=(7 if connected else 0) or row['decision']!=reason or
            row['result']!=verdict(reason)['result'] or row['approved']!=str(int(reason=='OFFLINE_ONLY'))):
            return verdict('EVIDENCE')
        return verdict(reason)
    except (OSError,TypeError,ValueError,KeyError,IndexError,OverflowError,csv.Error):
        return verdict('EVIDENCE')



def precheck(site,degrees):
    """Validate a declared map heading in degrees before queueing any offline plan."""
    import math
    base=review(site)
    if base['reason'] in ('NO_ROUTE','EVIDENCE','UNKNOWN'):return base
    if type(degrees) not in (int,float) or not -360<=degrees<=360:
        return dict(base,result='REVIEW',reason='INVALID_HEADING')
    if abs(math.remainder(degrees,360))>5:
        return dict(base,result='REVIEW',reason='HOME_HEADING')
    return base


if __name__=='__main__':
    if len(sys.argv)==3:
        try:value=float(sys.argv[2])
        except ValueError:value=None
        d=precheck(sys.argv[1],value)
    else:d=review(sys.argv[1] if len(sys.argv)==2 else None)
    print(json.dumps(d,ensure_ascii=False))
    raise SystemExit(0 if d['result']=='OFFLINE_ONLY' else 3)
