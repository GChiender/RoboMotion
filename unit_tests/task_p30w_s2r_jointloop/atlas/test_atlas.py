import unittest
from s2r_jointloop.book import check


class Book(unittest.TestCase):
    def test_pair(self):
        q={'layout':'P01','model':'fit1','geometry':'a'}
        check([dict(q,model='sr9'),q],1)
        for rows in [[q],[q,q],[dict(q,model='sr9',geometry='b'),q]]:
            with self.assertRaises(ValueError):check(rows,1)

    def test_relabel(self):
        q={'layout':'P01','model':'fit1','geometry':'a'}
        with self.assertRaises(ValueError):
            check([dict(q,model='sr9'),q,dict(q,layout='P02',model='sr9'),dict(q,layout='P02')],2)
