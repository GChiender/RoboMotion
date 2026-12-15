"""Reject partial or unbound queue rows in the simulation index."""
from unittest import TestCase
from s2r_support.orders import audit

class Order(TestCase):
    def setUp(self):
        self.sites=['V702','V703','V704']
        self.row=dict(profile='drive',first='V702',last='V703',position=2,
            approved=3,pending=1,reason='board_imu',state='REVIEW',
            trace='c'*64,invoked='V702,V703',held='V704')
        self.evidence={('V703','drive'):('c'*64,'board_imu')}
    def test_control_and_record(self):
        self.assertTrue(audit(self.row,self.sites,self.evidence))
        complete=dict(self.row,profile='pauseC',last='V704',approved=9,position=3,pending=0,
            reason='complete',state='COMPLETED',invoked='V702,V703,V704',held='')
        self.assertTrue(audit(complete,self.sites,{('V704','pauseC'):('c'*64,'complete')}))
    def reject(self,**updates):
        with self.assertRaises(ValueError):audit(dict(self.row,**updates),self.sites,self.evidence)
    def test_unexpected_start(self):self.reject(invoked='V702,V703,V704')
    def test_inverted_calls(self):self.reject(invoked='V703,V702')
    def test_duplicate_pending(self):self.reject(held='V704,V704')
    def test_excess_approval(self):self.reject(approved=6)
    def test_wrong_terminal(self):self.reject(reason='complete')
    def test_rebound_trace(self):self.reject(trace='d'*64)
    def test_missing_terminal(self):self.reject(last='V706')
    def test_queue_index(self):self.reject(position=0)
    def test_scope(self):self.reject(profile='live')
