import math
import copy
import unittest
from s2r_coasting import queue as q


class Queue(unittest.TestCase):
    def test_design(self):
        d=q.design()
        self.assertEqual(len(d['maps']),32)
        self.assertFalse(d['device'])
        self.assertEqual(len(d['jobs']),64)
        for site,scene in d['maps'].items():
            legs=d['routes'][site]
            for leg,point in zip(legs,scene['points']+[scene['start']],strict=True):
                self.assertLess(math.dist(leg[-1],point),1e-12)
            self.assertEqual(q.tasks(scene,legs),sum(map(len,legs))+3)

    def test_reject_route(self):
        d=q.design()
        scene=d['maps']['U801']
        legs=copy.deepcopy(d['routes']['U801'])
        legs[0][-1][0]+=0.01
        with self.assertRaises(ValueError):q.tasks(scene,legs)

    def test_corrupt(self):
        with self.assertRaises(ValueError):
            q.decode(dict(name='bad',data='dA==',sha256='0'*64))

from pathlib import Path
import json
import tempfile
from s2r_coasting import queue_check as qc


class Rebuild(unittest.TestCase):
    source=Path(__file__).resolve().parent/'正式'

    def test_attachments(self):
        hashes=json.loads((self.source/'设计.json').read_bytes())['attachments']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            qc.restore(self.source,path,'U801',hashes)
            for name in qc.names('U801'):
                self.assertEqual(q.sha(path/name),hashes[name])

    def test_reject_foreign_attachment(self):
        hashes=json.loads((self.source/'设计.json').read_bytes())['attachments']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/'附件').mkdir()
            content=(self.source/'附件/U802.jsonl').read_bytes()
            (path/'附件/U801.jsonl').write_bytes(content)
            with self.assertRaisesRegex(ValueError,'attachment identity'):
                qc.restore(path,path,'U801',hashes)

    def test_reject_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/'设计.json').symlink_to(self.source/'设计.json')
            with self.assertRaisesRegex(ValueError,'unexpected inventory'):
                qc.verify(path)

    def test_case_mismatch(self):
        d=json.loads((self.source/'设计.json').read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/'轨迹').mkdir()
            (path/'轨迹/U801-link.jsonl').write_bytes((self.source/'轨迹/U802-link.jsonl').read_bytes())
            with self.assertRaisesRegex(ValueError,'record hash'):
                qc.check((path,d['maps']['U801'],d['routes']['U801'],'link',d['hashes'][1],d['attachments']))


class Distinct(unittest.TestCase):
    def test_against_320(self):
        from s2r_coast import fleet
        old,_=fleet.design()
        new=q.design()['maps']
        scenes={**old,**new}
        self.assertEqual(len(scenes),352)
        self.assertEqual(len({q.normalized(s) for s in scenes.values()}),352)
        self.assertEqual(len({q.footprint(s) for s in scenes.values()}),352)
