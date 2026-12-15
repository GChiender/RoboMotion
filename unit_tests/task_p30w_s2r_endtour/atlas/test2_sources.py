import unittest,json,copy
from s2r_endtour.atlas_sources import verify_scene,load,compact,HERE,GEOMETRY
class Sources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.rooms=load()
    def test_all(self):
        self.assertEqual(len(self.rows),532)
        self.assertEqual(len(set(x['family'] for x in self.rows)),123)
        self.assertEqual(self.rooms,json.loads(GEOMETRY.read_text()))
    def test_missing(self):
        r=self.rows[0]
        for key in ('label','grid_cm','site','shape','family','obstacles','width'):
            scene=dict(self.rooms[r['site']],label=r['label'],family=r['family'],id=r['site'])
            with self.assertRaises(ValueError,msg=key):verify_scene(dict(r,**{key:'bad'}),scene,self.rooms[r['site']])
    def test_shift(self):
        r=self.rows[0]
        scene=dict(self.rooms[r['site']],label=r['label'],family=r['family'],id=r['site'])
        for key in ('points','start','size','boxes'):
            other=copy.deepcopy(scene)
            if key in ('points','boxes'):other[key][0][0]+=.2
            else:other[key][0]+=.2
            with self.assertRaises(ValueError,msg=key):verify_scene(r,scene,compact(other))
