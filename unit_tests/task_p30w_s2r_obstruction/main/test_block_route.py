import unittest
from s2r_obstruction.route import replacement,compile_route,augment
from s2r_obstruction.source import load
class Schedule(unittest.TestCase):
    def test_segments(self):
        for _,s,cfg in load().values():
            for mode in cfg.values():
                plan=mode['result']
                if plan:
                    route=compile_route(plan)
                    self.assertTrue(1<=len(route)<=48)
                    self.assertEqual([r['station'] for r in route if r['step']['skill']=='inspect'],plan['order'])
                    self.assertEqual(route[-1]['end'],s['start'])
                    self.assertEqual(route[-1]['step'],{'skill':'return_home'})
    def test_new_route(self):
        for _,s,c in load().values():
            first,*rest=c['normal']['result']['order']
            for k in ('detour','blocked','isolated'):
                row=c[k]
                self.assertEqual(replacement(augment(s,row['extra']),first,rest),row['result'])
