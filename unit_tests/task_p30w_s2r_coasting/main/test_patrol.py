import unittest
from s2r_coasting import patrol,atlas,trial

class Offline(unittest.TestCase):
    def test_forbid_unlisted(self):
        for args in [('U800','link'),('U808','device'),('U808','../nominal')]:
            with self.assertRaises(ValueError):patrol.simulate(*args)
    def test_page(self):
        page=atlas.render(trial.OLD.parent/'停车响应01')
        self.assertEqual((trial.HERE/'巡检布局.html').read_text(),page)
        self.assertNotIn('fetch(',page)
        self.assertNotIn('http:',page)
