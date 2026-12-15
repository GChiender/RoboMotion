from .still import measure

def novelty(a,b):
    return measure(a,b)['rate']
