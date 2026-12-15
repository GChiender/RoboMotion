"""Verify all offline results or reconstruct one mission from frozen site inputs."""
from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import sys
from .resume_run import prev,q,link,require,OFFSETS,PIN,REFERENCE,HERE,jobs,one


def check(dest):
    receipt=json.loads((dest/'核验.json').read_bytes())
    require(receipt['offline'] and not receipt['device'] and not receipt['authorized'] and
            receipt['offsets_ms']==list(OFFSETS) and receipt['sites']==32 and receipt['model']=='SE2','scope')
    require(receipt['inputs']==link.design()['inputs'],'graph versions')
    require(set(receipt['origin'])=={'中断.csv','代次.csv'} and q.sha(REFERENCE)==PIN,'manifest')
    for k,v in receipt['origin'].items():
        require(q.sha(dest/k)==v,'result file digest')
    for k,v in receipt['sources'].items():
        src=q.ROOT/k
        require(src.resolve()==src and src.is_relative_to(q.ROOT) and q.sha(src)==v,'source drift')
    refs=prev.rows(REFERENCE)
    missions=prev.rows(dest/'中断.csv')
    ticks=prev.rows(dest/'代次.csv')
    require(len(missions)==len(refs)==receipt['jobs']==192 and len(ticks)==receipt['restarts']==1152,'sizes')
    prior={}
    for i,(a,b) in enumerate(zip(missions,refs,strict=True)):
        require(a['status']=='REVIEW' and a['restarts']=='6' and a['review_frames']==a['id_matches']=='35' and
                a['new_receipts']==a['executions']==a['device']==a['permits']=='0','authority')
        require(all(a[k]==b[k] for k in a if k not in ('review_frames','id_matches','restarts')),'trajectory')
        key=a['site'],a['phase'],a['duration_ms']
        require(key not in prior,'duplicate mission')
        generations=ticks[i*len(OFFSETS):(i+1)*len(OFFSETS)]
        prior[key]=generations
        parent=''
        for j,(row,delta) in enumerate(zip(generations,OFFSETS,strict=True)):
            require(all(row[k]==a[k] for k in ('site','phase','duration_ms','pending','cursor','status')) and
                    row['duplicate_cursor']==a['cursor'] and row['duplicate_id']==a['pending'],'action identity')
            require(row['permit']==row['probe_writes']=='0' and row['feedback_blocked']==row['conflicts']=='1'
                    and row['duplicates']=='2','probe result')
            require(int(row['offset_ms'])==delta and int(row['restart_ms'])==int(a['trigger_ms'])+delta and
                    int(row['generation'])==j+1 and int(row['prior_connected'])==int(delta-200>=int(a['duration_ms']))
                    and int(row['connected'])==int(delta>=int(a['duration_ms']))
                    and int(row['stopped'])==int(delta>=int(a['stop_ms'])),'timing')
            require(row['parent']==parent and len(bytes.fromhex(row['ledger']))==32 and row['ledger']!=parent,
                    'missing or reordered generation')
            if delta==4000:
                require(row['ledger']==b['checkpoint_sha'],'anchor')
            parent=row['ledger']
        if a['duration_ms']=='6000':
            short=prior[key[0],key[1],'200']
            require(short[0]['ledger']==generations[0]['ledger'] and
                    all(x['ledger']!=y['ledger'] for x,y in zip(short[1:],generations[1:],strict=True)),
                    'same history before reconnection only')
    return missions,ticks


def inspect(key):
    """Return actual outputs, never bypass checks by printing precomputed rows alone."""
    if (len(key)!=3 or key[0] not in q.SITES or key[1] not in link.CASES[1:] or key[2] not in ('200','6000')):
        print('inspect U801..U832 outbound|pivot|home 200|6000',file=sys.stderr)
        return 2
    cases,events=check(HERE/'正式')
    _,work=jobs()
    ix,=[i for i,row in enumerate(cases) if [row[k] for k in ('site','phase','duration_ms')]==key]
    with redirect_stdout(io.StringIO()):
        trial,cycle=one(work[ix])
    for generated,archived in zip([trial,*cycle],[cases[ix],*events[6*ix:6*ix+6]],strict=True):
        require({k:str(v) for k,v in generated.items()}==archived,'replay mismatch')
    print(json.dumps(dict(**trial,simulated=True,authorized=False,matched=True,
                     reopened=[dict(offset_ms=g['offset_ms'],connected=bool(g['connected']),
                               stopped=bool(g['stopped']),pending=g['pending'],status=g['status']) for g in cycle]),
                     ensure_ascii=False,indent=2))
    return 3


if __name__=='__main__':
    if sys.argv[1]=='inspect':
        sys.exit(inspect(sys.argv[2:]))
    a,b=check(Path(sys.argv[1]))
    print('verified missions',len(a),'restarts',len(b),'blocked',sum(int(t['feedback_blocked'])+int(t['conflicts']) for t in b))
