"""Read-only offline admission against one frozen generation. Never executes a job."""
from hashlib import sha256
from io import StringIO
import csv,json,sys
from .study import HERE,planner
from .verdict import gate

PINS={
    '核验/任务.csv':'7f11ae7f22797c0f592b8b29883e8c372fea757c3a666f94a7bb0039e6765d4a',
    '核验/路线.csv':'7ec028e3c0f6b4327c20f9f17a0bb244a6bf49358774a8a0c1ddfffdc152300c',
    '巡检/设计.json':'801990b59f54871275d7cb340eddd89cec2ca4a63cb4b656c6090e8ba55a9aea',
    '../layout/正式/地图.json':'977b8639293ce07e6d62000d4c8667e357c61ab1c843cb2c608dab203a85117a',
    '../layout/正式/通道.json':'cd1bb02ad2e86e48809ede8db074576ab24603a08aaac069208e822b7119982c',
    'plan.md':'28ce39184848ba9813be9462baf377ecd073809da1976ddaabe1b0d1f7eb9ba2',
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
        scene=pinned('../layout/正式/地图.json')[site]
        zone=pinned('../layout/正式/通道.json')[site]['zone']
        path=planner.select(scene,zone)
        closure=pinned('巡检/设计.json')['closures'][site]
        row,=[r for r in pinned('核验/路线.csv') if r['site']==site]
        runs=[r for r in pinned('核验/任务.csv') if r['site']==site and r['layout']=='new' and r['branch']=='avoid']
        connected=bool(path['legs'])
        reason=gate(runs,connected)
        if (scene['id']!=site or closure!=dict(path,cells=[zone]) or
            row['device']!='0' or row['connected']!=str(int(connected)) or
            len(runs)!=(5 if connected else 0) or row['decision']!=reason or
            row['result']!=verdict(reason)['result'] or row['approved']!=str(int(reason=='OFFLINE_ONLY'))):
            return verdict('EVIDENCE')
        return verdict(reason)
    except (OSError,TypeError,ValueError,KeyError,IndexError,OverflowError,csv.Error):
        return verdict('EVIDENCE')


if __name__=='__main__':
    d=review(sys.argv[1] if len(sys.argv)==2 else None)
    print(json.dumps(d,ensure_ascii=False))
    raise SystemExit(0 if d['result']=='OFFLINE_ONLY' else 3)
