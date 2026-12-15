"""One frozen evaluation, in six layouts added after the original suite."""
from pathlib import Path
import sys
from .extra import extra
from .coupled import run
from .batch import sha,dump
from .route import itinerary
from .body import install
from .mission import plan
from .scenes import scenes
import json

def evaluate(root):
    frozen=root/'全身调度_v5/controller.json'
    assert sha(Path(__file__).with_name('coupled.py'))==json.loads(frozen.read_text())['sha256']
    layouts=extra()
    assert [s['id'] for s in layouts]==[f'P{i}' for i in range(31,37)]
    out=root/'新图复验'
    out.mkdir()
    for s in layouts:
        d=out/s['id'];d.mkdir()
        counts,tasks=plan(s)
        dump(d/'map.json',dict(**s,legs=itinerary(s),counts=counts,tasks=tasks))
        _,xml=install(s)
        with (d/(s['id']+'.xml')).open('x') as f:f.write(xml)
    run(out/'v5',layouts,workers=6)
if __name__=='__main__':evaluate(Path(sys.argv[1]))
