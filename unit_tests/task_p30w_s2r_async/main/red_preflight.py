from . import ground as g
def repeat(job):
    src,dest,surface,site,rule=job
    (dest/surface/rule).mkdir(parents=True,exist_ok=True)
    return g.one((dest,g.verify(src)[site],site,surface,'sr9',rule))
