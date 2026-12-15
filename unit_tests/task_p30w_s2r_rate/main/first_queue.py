"""While later rooms finish, build the first receipt from the completed original traces."""
import sys,json
from unittest.mock import patch
from pathlib import Path
from s2r_rate import queue
from s2r_rate.clock import HERE
def source(path):
    if path.parent==HERE/'候选':path=HERE/'预验15'/path.name
    return read(path)
read=queue.read
if __name__=='__main__':
    orders=dict(V702='v10',V720='high',V703='v10')
    base=HERE/'连续派单'
    base.mkdir()
    with patch.object(queue,'read',source):
        out=queue.execute(orders,list(queue.dispatch.plan()[1]),base)
    print(json.dumps(out,indent=2,ensure_ascii=False))
    assert out.get('error') is None and out['state']=='REVIEW' and out['pending']==['V703']
