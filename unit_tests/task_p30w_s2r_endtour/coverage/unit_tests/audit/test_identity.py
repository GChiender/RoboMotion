import unittest
from audit import alias
class Group(unittest.TestCase):
    def test_overlap(self):
        table={}
        self.assertEqual(alias(table,'source_a','B'),alias(table,'source_a','C'))
        self.assertNotEqual(alias(table,'source_a','C'),alias(table,'source_b','C'))
    def test_unresolved(self):
        table={}
        self.assertEqual(alias(table,None,'A'),'unknown')
        self.assertEqual(alias(table,'','A'),'unknown')
        self.assertEqual(table,{})
