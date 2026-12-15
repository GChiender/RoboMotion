from s2r_still import rating as r
from s2r_still.context import HERE
from s2r_frontier.bundle import safe_copy
a=HERE/'基线'
root=a/'后向'
spec=r.load(root/'设计.json')
items=r.load(root/'回执.json')
for item in items:
    site=item['episode'][1]
    sample,=[row for row in r.history.read('改线空场') if row['site']==site]
    d=a/sample['source']
    if not d.exists():safe_copy(r.OLD/sample['source'],d)
    assert r.sha(d)==sample['trace']
    old,=[row for row in r.history.read('改线后向') if row['site']==site]
    ref,=[x for x in r.load(r.OLD/'后向/回执.json') if x['episode']==item['episode']]
    assert dict(ref,stand=item['stand'])==item
    row,photos,bad=r.review((root,spec,item,old))
    assert str(row['qualified'])==old['qualified'] and row['first_change_ms'] is None and len(photos)==3 and not bad
print('MATCH control 2')
