from unittest import TestCase
from s2r_still import agent,experiment,rating
from s2r_lighting import path
class Controls(TestCase):
    def test_known_profiles(self):
        for g in ('空场','单穿','后向'):
            p=experiment.plan(g,rating.profile(g))
            d=p.pop('standstill')
            self.assertEqual(p,path.plan(g))
            self.assertEqual(d['profile'],'combined' if g=='后向' else 'pose')
            self.assertFalse(p['device'])
    def test_no_arbitrary_routes(self):
        for label in ['原路../空场','../驻停后向','空场','改线单穿/','真机空场','测试','']:
            with self.assertRaises(ValueError):agent.read(label)
    def test_disabled_output(self):
        with self.assertRaises(ValueError):experiment.plan('单穿','deploy')
        with self.assertRaises(ValueError):experiment.plan('live','base')
