import unittest
from s2r_lookahead import link


class Phase(unittest.TestCase):
    def test_schedule(self):
        cfg=link.design()
        self.assertEqual(128,len(set(map(tuple,cfg['jobs']))))
        self.assertEqual(32,len(cfg['nominal_hash']))
        self.assertFalse(cfg['device'])
        self.assertFalse(cfg['authorized'])

    def test_exact_gate(self):
        matches=link.matches
        self.assertTrue(matches('outbound',1,1,False,.151,0))
        self.assertFalse(matches('outbound',1,1,False,.15,0))
        self.assertFalse(matches('outbound',1,0,False,.19,0))
        self.assertFalse(matches('outbound',2,1,False,.19,0))
        self.assertTrue(matches('pivot',2,2,False,0,-.51))
        self.assertFalse(matches('pivot',2,2,False,.005,1.))
        self.assertFalse(matches('pivot',2,2,False,0,.50))
        self.assertFalse(matches('home',3,3,False,.18,0))
        self.assertTrue(matches('home',3,3,True,.18,0))

    def test_connection(self):
        self.assertTrue(link.connected(800,None))
        self.assertFalse(link.connected(800,800))
        self.assertFalse(link.connected(2600,800))
        self.assertTrue(link.connected(2800,800))

from pathlib import Path
import tempfile
import gzip
import json

class Evidence(unittest.TestCase):
    def test_reject(self):
        from s2r_lookahead import link_check as check
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            job='U801-outbound'
            for name in ['../bad','U802-outbound.db',job+'.db']:
                row=dict(name=name,sha256='0'*64,data='ZGF0YQ==')
                with self.assertRaises(ValueError):
                    check.unpack(folder,job,[row])

    def test_trace_tamper(self):
        from s2r_lookahead import link_audit as audit
        src=Path(__file__).resolve().parent/'原始'
        def load(job):
            return json.loads(gzip.decompress((src/job/(job+'.json.gz')).read_bytes()))
        data=load('U801-pivot')
        ref=load('U801-nominal')
        data['trace'][0][4]+=.0001
        with self.assertRaisesRegex(ValueError,'prefix'):
            audit.prefix(data,ref)

    def test_late_first(self):
        from s2r_lookahead import link_audit as audit
        src=Path(__file__).resolve().parent/'原始'
        data=json.loads(gzip.decompress((src/'U801-outbound/U801-outbound.json.gz').read_bytes()))
        data['result']['trigger_ms']+=200
        with self.assertRaisesRegex(ValueError,'phase'):
            audit.phase(data)

    def test_no_early_stop(self):
        from s2r_lookahead import link_audit as audit
        import numpy as np
        trace=np.zeros((40,10))
        trace[:8,4]=.18
        trace[17,5]=.6
        self.assertEqual(audit.stable(trace,8),27)
        trace[-1,5]=.7
        with self.assertRaisesRegex(ValueError,'drift'):
            audit.stable(trace,8)


class Recovery(unittest.TestCase):
    src=Path(__file__).resolve().parent/'正式'

    def test_wrong_input(self):
        from s2r_lookahead import link_read
        for site,case in (('../U801','home'),('U801','nominal'),('U801','request_action')):
            with self.assertRaisesRegex(ValueError,'phase'):
                link_read.show(self.src,site,case)

    def test_unresolved_from_database(self):
        from s2r_lookahead import link_read
        handoff=link_read.show(self.src,'U801','pivot')
        self.assertEqual(handoff['cursor'],15)
        self.assertEqual(handoff['unresolved_action'],'U801-pivot:P30W:1:0:15')
        self.assertEqual(handoff['adapter_duplicate_cursor'],0)
        self.assertFalse(handoff['adapter_consistent'])
        self.assertFalse(handoff['motion_allowed'])
        self.assertEqual(handoff['status'],'REVIEW')

    def test_reject_post_loss_request(self):
        from s2r_lookahead import link_audit as audit
        import numpy as np
        src=Path(__file__).resolve().parent/'原始'
        data=json.loads(gzip.decompress((src/'U801-home/U801-home.json.gz').read_bytes()))
        a=np.array(data['trace'],dtype=float)
        cut=data['result']['trigger_ms']//20
        a[cut+210,7]=.01
        with self.assertRaisesRegex(ValueError,'command'):
            audit.coast(link.design()['maps']['U801'],a,cut,data['result']['seed'])

    def test_duplicate_effect_forbidden(self):
        from s2r_lookahead import link_audit as audit
        src=Path(__file__).resolve().parent/'原始'
        def read(job):
            return json.loads(gzip.decompress((src/job/(job+'.json.gz')).read_bytes()))
        d=read('U801-outbound')
        d['duplicate']['effects']=['EXECUTE']
        state=dict(d['checkpoint'])
        state['guard']=dict(state['guard'],last_ms=d['result']['ms'])
        with self.assertRaisesRegex(ValueError,'duplicate effect'):
            audit.check_loss(link.design()['maps']['U801'],d,read('U801-nominal'),state['route'],state)
