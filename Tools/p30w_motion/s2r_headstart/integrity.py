"""Independent row-level time consistency."""
def valid(item,pair,previous=None):
    def at(key):return int(item[key+'_ns'])
    if not at('due')<=max(pair)<=at('submit')<=at('begin')<=at('decoded')<=at('resume')<=at('primary'):return False
    if previous is not None and previous>at('resume'):return False
    return all(t==at(k+'_due')<=at(k+'_start')<=at(k+'_decode')<=at(k+'_end')<=at('decoded')
        for k,t in zip(['rear','front'],pair,strict=True))
