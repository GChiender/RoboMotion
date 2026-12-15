"""Verify original JPEG and V4L2 stamps for the long run and adjoining frames."""
import hashlib,io,json
import numpy as np
from PIL import Image
from s2r_transfer.sessions import require

def inspect(clocks,frames):
    from .motion_run import DIR,CAMS,S,E,MS
    entries=[];summary={}
    for k,camera in enumerate(CAMS):
        folder=DIR/'同步影像'/camera
        stamps={};before=None;last=None
        for i in range(S-10,E+11):
            v=clocks[2*i+k]
            peer=clocks[2*i+1-k]
            n=v['segment']
            if n not in stamps:stamps[n]=[json.loads(x) for x in (folder/f'{n:07d}.jsonl').read_text().splitlines()]
            meta=stamps[n][v['idx']]
            require(meta['epoch']==1 and meta['sequence']==i and meta['board_unix_ns']==v['board_ns']
                and meta['v4l2_mono_ns']==v['v4l2_ns'] and
                meta['v4l2_mono_ns']+meta['clock_offset_ns']==v['board_ns'],'time')
            with (folder/f'{n:07d}.mjpg').open('rb') as f:
                f.seek(meta['offset_bytes'])
                b=f.read(meta['length_bytes'])
            require(hashlib.sha256(b).hexdigest()==v['sha256'],'JPEG')
            with Image.open(io.BytesIO(b)) as im:
                require(im.size==(1280,720),'image size')
                grey=np.asarray(im.convert('L'))
            if i==S-10 or i==S:anchor=grey
            def difference(x):return float(np.abs(grey.astype('int16')-x).mean())
            entries.append(dict(camera=camera,seq=i,inside=int(S<=i<=E),board_ns=v['board_ns'],
                      role=frames[2*i+k]['label'],reason=frames[2*i+k]['reason'],
                      same_seq_offset_ms=(v['board_ns']-peer['board_ns'])/MS,
                      gap_ms=(v['board_ns']-last)/MS if last else None,
                      dequeue_ms=v['dequeue_ns']/MS,clock_uncertainty_us=v['uncertainty_ns']/1000,
                      jpeg_sha256=v['sha256'],decoded_sha256=hashlib.sha256(grey).hexdigest(),
                      grey_mae_prev=difference(before) if before is not None else None,
                      grey_mae_anchor=difference(anchor),changed_fraction_gt20=float(
                          (np.abs(grey.astype('int16')-anchor)>20).mean()),strict=int(v['strict'])))
            before=grey;last=v['board_ns']
        part=[r for r in entries if r['inside'] and r['camera']==camera]
        def range3(key,skip=0):
            x=[r[key] for r in part[skip:]]
            return [min(x),np.median(x),max(x)]
        summary[camera]=dict(n=len(part),strict=sum(v['strict'] for v in part),
           jpeg=len({v['jpeg_sha256'] for v in part}),decoded=len({v['decoded_sha256'] for v in part}),
           abs_offset_ms=max(abs(v['same_seq_offset_ms']) for v in part),gap_ms=range3('gap_ms',1),
           dequeue_ms=range3('dequeue_ms'),prev_mae=range3('grey_mae_prev',1),
           anchor_mae=range3('grey_mae_anchor',1),
           changed_fraction_gt20=range3('changed_fraction_gt20',1),roles={k:sum(x['role']==k for x in part)
                         for k in ('clear','invalid','added','alarm')})
    return entries,summary
