import unittest
from s2r_traction import halls


class Halls(unittest.TestCase):
    def test_extra(self):
        rooms=halls.layouts()
        self.assertEqual(len(rooms),6)
        self.assertEqual(len(halls.verify(rooms)),48)
        self.assertGreater(sum(r['detours'] for r in halls.verify(rooms)[42:]),6)

    def test_duplicate(self):
        rooms=halls.layouts()
        with self.assertRaisesRegex(ValueError,'duplicate'):
            halls.verify([*rooms[:5], dict(rooms[0],id='P48')])

    def test_home(self):
        rooms=halls.layouts()
        with self.assertRaises(ValueError):
            halls.verify([dict(rooms[0],start=[0.,0.]),*rooms[1:]])
