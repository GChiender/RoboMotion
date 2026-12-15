import unittest
from s2r_newaisle import agent
from test_closure import make

class Queue(unittest.TestCase):
    def test_dispatch(self):
        result=agent.dispatch('replay-queue',['V701'],lambda s:make())
        self.assertEqual(result['state'],'COMPLETED')
        self.assertFalse(result['device'] or result['authorized'] or result['service'])
    def test_blocks(self):
        calls=[]
        def evidence(site):
            calls.append(site)
            rows=make()
            rows[2]['unknown']=1
            return rows
        r=agent.dispatch('replay-queue',['V701','V702'],evidence)
        self.assertEqual((calls,r['pending']),(['V701'],['V702']))
        self.assertEqual(r['state'],'REVIEW')
    def test_input(self):
        for ids in [[],['K603'],['V701','V701'],['V701','..']]:
            with self.assertRaises(ValueError):agent.dispatch('replay-queue',ids,lambda s:make())
        with self.assertRaises(ValueError):agent.dispatch('real',['V701'],lambda s:make())
    def test_provenance(self):
        r=agent.dispatch('replay-queue',['V702','V703'],lambda s:make())
        self.assertEqual(r['state'],'REVIEW')
        self.assertEqual(r['pending'],['V703'])
    def test_disconnected(self):
        def disconnected(s):raise ConnectionError()
        r=agent.dispatch('replay-queue',['V701','V702'],disconnected)
        self.assertEqual(r['state'],'REVIEW')
        self.assertEqual(r['pending'],['V702'])
