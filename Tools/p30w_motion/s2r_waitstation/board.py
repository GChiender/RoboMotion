"""Single-file offline comparison rebuilt from raw K610 camera samples and station receipts."""
from pathlib import Path
import base64,csv,io,json
import numpy as np
from PIL import Image
from .scene import HERE,require,sha

def render(root):
    def read(name):
        with (root/'评估'/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    records=read('巡检')
    main={r['site']:{k:r[k] for k in ['provider','qualified','duration_ms','unknown','home_mm','retries','old_qualified']}
          for r in records if r['arm']=='ok'}
    for k,f in [('current','逐站'),('prior','对照')]:
        for r in read(f):
            if r['arm']==('ok' if k=='current' else 'C05_v100'):
                main[r['site']].setdefault(k,[]).append({key:r[key] for key in (
                  'station','delay_photo_ms','delay_total_ms','delay_ms','approved','receipt_mm','drift_mm','peak_speed')})
    require(len(main)==32 and all(len(r['current'])==3 and len(r['prior']) in (2,3) for r in main.values()),'map input')
    frames=[]
    for arm in ('ok','light','ramp','guard'):
        r,=(x for x in records if x['arm']==arm and x['site']=='K610')
        p=root/'试验'/r['frames_path']
        require(sha(p)==r['rgb'],'frame integrity')
        strip=[]
        with np.load(p) as z:
            rgb=z['rgb'];clock=z['clock']
            for t in range(129300,130000,100):
                i=t//50
                require(list(clock[i,:2])==[t,0] and rgb[i].shape==(54,96,3),'exposure')
                buf=io.BytesIO()
                Image.fromarray(rgb[i]).save(buf,format='PNG')
                strip.append([int(clock[i,3]),base64.b64encode(buf.getvalue()).decode()])
        frames.append(strip)
    data=json.dumps([main,frames],ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    return Path(__file__).with_name('view.html').read_text().replace('@@DATA@@',data)
if __name__=='__main__':
    (HERE/'到站等候.html').write_text(render(HERE))
