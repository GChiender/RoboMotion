"""Focused counterfactual checks on the P40 simultaneous arrival and expiry."""
from pathlib import Path
import sys
import json
import numpy as np
from s2r_rgb.audit import errors
from s2r_rgb.inputs import require,write
from s2r_transfer.pose import adjudicate


def held(doc):
    last=doc['events'][-1]
    allowed=doc['case'] in ('unconfirmed','blocked')
    return last['ms']==305000 and last['status']=='REVIEW' and last['stop'] and last['index']==8 and (
        doc['pair_valid']==last['reference_ok']==allowed and last['route_ok']==(doc['case']=='unconfirmed'))


def run(root,out):
    old=None
    rows=[]
    for case in ('confirmed','unconfirmed','missing','bad','blocked'):
        src=root/case/'sparse_plus/P40'
        doc=json.loads(src.with_suffix('.json').read_text())
        q=doc['feedback'][8]
        require(q['ms']==120000 and not q['accepted'] and q['index']==8,'old receipt')
        with np.load(src.with_suffix('.npz')) as a:
            p=a['plant']
            values=errors(p,q['ms'],*doc['tasks'][q['index']][1:3])
            require(adjudicate(True,values)=='valid','not a conflict')
            if old is None:
                old=p
                new=doc['feedback'][9]
                require(new['ms']==305400 and new['id']!=q['id'] and new['index']==8 and
                        new['accepted'] and doc['events'][-1]['complete'],'new evidence')
                recheck=errors(p,new['ms'],*doc['tasks'][new['index']][1:3])
                require(adjudicate(True,recheck)=='valid','invalid recheck')
            else:
                require(held(doc) and len(doc['feedback'])==9,'incorrect hold')
                np.testing.assert_array_equal(old[:len(p)],p)
                recheck=None
            rows.append(dict(case=case,old_errors_m_deg_mps_radps=values,rechecked=recheck,
                             end_ms=doc['events'][-1]['ms'],end=doc['events'][-1]['status']))
    write(out,rows)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
