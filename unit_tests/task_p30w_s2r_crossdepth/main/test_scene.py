import unittest
from s2r_crossdepth import scene
class Map(unittest.TestCase):
    def test_move_one_actor(self):
        site='V721'
        with scene.trial.scope():
            d=scene.design(site)[0]
            batch,s,k=d['jobs'][0][:3]
            c=d['cases'][batch]['cfg']['conditions'][k][s]
            self.assertEqual(c['distance'],1.2)
            self.assertEqual(c['reference'],11847)
            self.assertEqual(scene.trial.design(site)[0]['cases'][batch]['cfg']['conditions'][k][s]['distance'],1.4)
    def test_all_tracks(self):
        with scene.trial.scope():
            d=scene.trial.design('V701')[0]
            batch=d['jobs'][0][0]
            zone=d['cases'][batch]
            seen=[]
            for k,values in zone['cfg']['conditions'].items():
                for s,c in values.items():
                    c['distance']=1.2
                    self.assertTrue(scene.geometry(zone,s,k)[0])
                    seen.append(s)
            self.assertEqual(sorted(seen),list(scene.IDS))
    def test_frozen_no_target_templates(self):
        with scene.scope(),scene.trial.scope():
            try:
                d,_=scene.trial.scene.plan('ok','V701')
                valid=d['crossdepth']['now']==1.2
            except ValueError:
                valid=False
        self.assertTrue(valid,'scenario failed including unused empty templates')
