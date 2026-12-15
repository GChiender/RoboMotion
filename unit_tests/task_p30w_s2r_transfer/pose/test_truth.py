import unittest
from s2r_transfer.pose import adjudicate


class Truth(unittest.TestCase):
    def test_true_arrival(self):
        self.assertEqual(adjudicate(True, [.08,5.,.01,.05]), 'valid')

    def test_false_accept(self):
        for i in range(4):
            errors = [.08,5.,.01,.05]
            errors[i] += 1e-7
            self.assertEqual(adjudicate(True, errors),'false_accept')

    def test_false_reject(self):
        self.assertEqual(adjudicate(False,[.02,.01,0.,0.]), 'false_reject')
