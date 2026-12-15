"""Unchanged reference for the initial contract run."""
class Brake:
    def __init__(self,mode):
        self.mode=mode
    def apply(self,cmd,q,v,mit):
        return mit
