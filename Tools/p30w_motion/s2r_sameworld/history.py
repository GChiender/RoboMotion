"""Store the original policy details in the exact canonical form used for its digest."""
from hashlib import sha256
from s2r_reserve.fast_core import canonical

def observe(value,detail):
    text=canonical(value)
    digest=sha256(text.encode()).hexdigest()
    if isinstance(value,tuple) and detail.setdefault(digest,text)!=text:
        raise ValueError('serialization mismatch')
    return digest
