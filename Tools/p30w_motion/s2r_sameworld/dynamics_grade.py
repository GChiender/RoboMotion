"""Group gates and coupled regressions, no tuning against D."""
import math
from statistics import mean
def gate(old,new,ref,axes,peak):
    if (not old or set(old)!=set(new) or len(ref)!=16 or set(ref)!=set(axes)
            or not all(math.isfinite(x) and x>=0 for x in
                [*old.values(),*new.values(),*ref.values(),*axes.values(),peak]) or min(ref.values())<=0):
        raise ValueError('incomplete or invalid metric')
    return (mean(new.values())<mean(old.values()) and max(new.values())<=max(old.values())
            and max(axes[k]/v for k,v in ref.items())<=1.1 and peak<15.)

def unique(rows,fields,expected):
    values= {tuple(row[field] for field in fields):row for row in rows}
    if len(values)!=len(rows) or set(values)!=expected or not expected:
        raise ValueError('unexpected, duplicated or incomplete rows')
    return values
