"""Compare decoded image regions and absolute heading labels with the logged body traces."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Tools/p30_route_sim'))
from rig_fpv import Trace, font, sample_pose
from rig_vision import RigVision, cv2
from slip_fpv import DEFAULT, CAM_TOP


def verify(root):
    checks=[]
    for scene in ('none','left','right'):
        video=root/'media'/f'{scene}_01_FPV.mp4'
        metadata=json.loads(video.with_suffix('.json').read_text())
        cap=cv2.VideoCapture(str(video))
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=metadata['frames']:
            raise ValueError(f'Incorrect video length for {scene}')
        traces=[Trace(root/scene/'01'/k/'trace.csv') for k in ('baseline','comp')]
        with RigVision('P30W',width=640,height=360) as rig:
            for k in [0,6*24,23*24,37*24,55*24,metadata['frames']-1]:
                cap.set(cv2.CAP_PROP_POS_FRAMES,k)
                ok,pixels=cap.read()
                if not ok: raise RuntimeError(f'Failed to decode {video}, frame {k}')
                rgb=cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB)
                t=min(k*metadata['playback_speed']/metadata['fps'],metadata['sim_duration_s'])
                for ci,trace in enumerate(traces):
                    offset=12+648*ci
                    pose=sample_pose(trace.t,trace.poses,t)
                    camera=rig.front_view(pose).astype(float)
                    mse=np.mean((camera-rgb[CAM_TOP:CAM_TOP+360,offset:offset+640])**2)
                    psnr=10*math.log10(255**2/max(mse,1e-8))
                    if psnr<29:
                        raise ValueError(f'Image mismatches physical front camera at {scene} frame {k}, {psnr}')
                    j=min(np.searchsorted(trace.t,t,side='left'),len(trace.t)-1)
                    angle=math.degrees(math.atan2(math.sin(pose[2]),math.cos(pose[2])))
                    course=None
                    if j>0 and t<=trace.t[-1]:
                        r=trace.rows[j]
                        course=math.degrees(float(r['course_yaw'])) if r['course_yaw'] else None
                    label_score=[]
                    for h,num in enumerate((angle,course,angle)):
                        string='—' if num is None else f'{num:+.1f}°'
                        ref=Image.new('L',(125,32),0)
                        ImageDraw.Draw(ref).text((0,0),string,font=font(22),fill=255,anchor='lt')
                        xx=offset+h*212+58
                        real=np.min(rgb[501:533,xx:xx+125,:],axis=2)>140
                        mask=np.asarray(ref)>140
                        overlap=np.sum(mask&real)/max(1,np.sum(mask|real))
                        if overlap<.80:
                            raise ValueError(f'Heading label {h} missing or wrong for {scene}, frame {k}: {string} / {overlap}')
                        label_score.append(round(float(overlap),3))
                    checks.append(dict(scene=scene,mode=trace.path.parent.name,frame=k,sim_s=t,
                                       picture_psnr_db=round(psnr,1),heading_text_iou=label_score))
        cap.release()
    return checks


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--save',type=Path)
    a=parser.parse_args()
    result=verify(a.root)
    if a.save:
        a.save.write_text(json.dumps(result,indent=2)+'\n')
    print('verified view samples:',len(result),'minimum picture PSNR:',min(x['picture_psnr_db'] for x in result),
          'minimum heading label IoU:',min(min(x['heading_text_iou']) for x in result))
