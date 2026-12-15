import unittest
from s2r_pivot.review import identify
class Review(unittest.TestCase):
    def test_conflicting_sources(self):
        key='U801-pivot:P30W:1'
        state=dict(key=key,active=key+':0:12',cursor=12,fault='lost_connected')
        self.assertEqual(identify(key,12,state,state),state['active'])
        for bad in [dict(active=None),dict(fault=None),dict(cursor=0),dict(active=key+':0:13'),dict(key='other')]:
            with self.assertRaises(ValueError):identify(key,12,state,dict(state,**bad))
