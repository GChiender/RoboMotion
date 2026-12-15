"""Matched mission differences. Reject pairing by route alone or comparing different histories."""
from pathlib import Path
import sys
import numpy as np
from .grade import load,sha,read,csv_out,require,previous,write

def at(rows):
    q={(r['batch'],r['site'],r['kind']):r for r in rows}
    require(len(q)==len(rows),'nonunique')
    return q

def pair(group,left,right):
    row=dict(test=group,site=left['site'],kind=left['kind'],batch=left['batch'],new_batch=right['batch'])
    for k in ('trace','reason','passed','strict500','complete','upstream_fixed_ms','body_fixed_ms',
              'body_overlap_ms','warning_ms','resume_ms','route','home_mm','heading_deg','graph_span_ms','alert8'):
        row['old_'+k]=left.get(k)
        row[k]=right.get(k)
    for k in ('trace','images_sha','messages_sha','log','route'):
        row['same_'+k]=int(left[k]==right[k])
    return row

def trace(root,r):
    p=root/r['source']
    require(sha(p)==r['trace'],'trace')
    return p

def align(root,a,b):
    require(a['appearance_ms']==b['appearance_ms'] and a['route']==b['route'],'not matched')
    edge=int(a['appearance_ms'])+2540
    n=(edge+19)//20
    f,g=[trace(root,r) for r in (a,b)]
    with np.load(f) as x,np.load(g) as y:
        for k in ('requested','command','plant','mit','observations'):
            u,v=x[k],y[k]
            require(min(len(u),len(v))>=n and np.array_equal(u[:n],v[:n]),'pre-return '+k)
        for k in ('warm','axis','columns'):require(np.array_equal(x[k],y[k]),'init')
        u,v=x['command'],y['command']
        size=min(len(u),len(v));ix=np.flatnonzero((u[:size]!=v[:size]).any(axis=1))
        first=int(ix[0])*20 if len(ix) else None
    def journal(path):
        return [r for r in load(path.with_name('review.json'))['events'] if r['ms']<edge]
    require(journal(f)==journal(g),'unmatched prior events')
    return dict(before_ms=edge,identical_ticks=n,first_cmd_diff_ms=first,
        once_resume_vs_end_ms=int(a['resume_ms'])-int(a['appearance_ms'])-3980 if a['resume_ms'] else None,
        fold_review_ms=b['review_ms'],fold_idle_ms=b['local_span_ms'])

def compare(root,out):
    def rows(g):return read(out/(g+'.csv'))
    changes=[]
    for g,old in [('原段','留出'),('突现','突现'),('短段','原段'),('净空','新图')]:
        earlier=g in ('原段','突现')
        src=previous.HERE if earlier else root
        prior=at(read(src/('核验/'+old+'.csv')) if earlier else rows(old))
        for k,r in at(rows(g)).items():
            p=prior[k]
            trace(src,p);trace(root,r)
            rc=pair(g,p,r)
            if earlier:
                require(all(rc['same_'+h] for h in ['trace','images_sha','messages_sha','route']),'changed sensors')
                require(p['complete']==r['complete'] and p['body_fixed_ms']==r['body_fixed_ms'],'changed motion')
            changes.append(rc)
    require(len(changes)==76,'pairs')
    fold=[]
    for group in ('新图','净空'):
        index=at(rows(group))
        for (key,s,k),r in index.items():
            if not key.startswith('once_'):continue
            y=index[key.replace('once_','return_'),s,k]
            fold.append(dict(**pair(group,r,y),**align(root,r,y)))
    require(len(fold)==24,'fold')
    hashes={}
    for k,rr in [('前后',changes),('折返',fold)]:
        p=out/(k+'.csv')
        csv_out(p,rr);hashes[p.name]=sha(p)
    write(out/'配对.json',dict(files=hashes,changes=len(changes),returns=len(fold),device=False))
    print('MATCH 76 paired runs, 24 returns')

if __name__=='__main__':compare(Path(sys.argv[1]),Path(sys.argv[2]))
