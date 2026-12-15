"""Rebuild the full new traces without executing the simulator, using only frozen input and output records."""
import json
import sys
from pathlib import Path
from .renew_run import OLD,rows,require,q,outage,review


def digest(value):
    return q.digest(json.dumps(value,separators=(',',':'),allow_nan=False).encode())


def check(root):
    record=json.loads((root/'验证.json').read_bytes())
    require(not record['device'] and not record['authorized'] and record['offline'],'scope')
    for file,key in record['origin'].items():
        require(Path(file).name==file and q.sha(root/file)==key,'changed output')
    require(q.sha(OLD/'核验.csv')==review.PIN and q.sha(outage.OLD/'明细.csv')==outage.PIN,'history')
    history={(r['site'],r['case']):r for r in rows(outage.OLD/'明细.csv')}
    normal=rows(root/'常规.csv')
    require([r['site'] for r in normal]==q.SITES,'nominal set')
    for r in normal:
        prev=history[r['site'],'nominal']
        require(r['status']=='COMPLETED' and r['trace']==prev['raw_sha256'] and
                r['panels']=='3' and r['receipts']==prev['receipts'] and float(r['home_m'])<=.08,'nominal')
    ledger=rows(root/'恢复.csv')
    old=rows(OLD/'核验.csv')
    probes=rows(root/'异常.csv')
    patches=[json.loads(line) for line in (root/'重启事件.jsonl').read_bytes().splitlines()]
    keys=('site','phase','duration_ms')
    names={'age','digest','route','wrong_task','cursor','acceptance','feedback','conflict'}
    require(len(ledger)==192 and len(probes)==1536,'trial count')
    for i,(r,p,receipt) in enumerate(zip(ledger,patches,old,strict=True)):
        batch=probes[i*8:i*8+8]
        require({a['probe'] for a in batch}==names and all(a['blocked']=='1' for a in batch),'tamper tests')
        for item in [p,receipt,*batch]:
            require(all(str(item[k])==r[k] for k in keys),'identifier')
        base=outage.reference(history[r['site'],r['phase']])
        source=OLD/(r['site']+'-'+r['phase']+'-'+r['duration_ms']+'.json')
        require(q.sha(source)==receipt['digest']==r['source_digest'],'previous patch')
        amendment=json.loads(source.read_bytes())
        require(amendment['previous']==receipt['reference'],'parent')
        start=int(receipt['trigger_ms'])//200
        base['events'][start:]=amendment['events']
        base['checkpoint']=amendment['checkpoint']
        base['duplicate']=amendment['duplicate']
        require(digest(base)==r['previous']==receipt['trace']==p['previous'],'historical trace')
        idx=len(base['receipts'])
        pending=base['result']['job']+':P30W:1:0:'+str(idx)
        require(idx==int(r['cursor'])==p['duplicate']['index'] and pending==r['pending']==p['duplicate']['action_id']
                and p['duplicate']['status']=='DUPLICATE' and not p['duplicate']['effects'] and
                not p['duplicate']['permit'] and p['duplicate']['action']==base['checkpoint']['queue'][0],'pending')
        base['duplicate']=p['duplicate']
        tail=base['events'][start+20:]
        require(len(tail)==int(r['id_matches'])==16 and r['initial_matches']=='0','frames')
        for e,identity in zip(tail,p['action_ids'],strict=True):
            require(e['action_id'] is None and identity==pending and e['status']=='REVIEW' and
                    not e['permit'] and not e['done'] and e['effects']==['STOP','ALERT'],'review')
            e['action_id']=identity
        require(digest(base)==p['digest']==r['trace'],'rebuilt trace')
    print('traces reconstructed',len(ledger),'nominal',len(normal),'denials',len(probes))


if __name__=='__main__':
    check(Path(sys.argv[1]))
