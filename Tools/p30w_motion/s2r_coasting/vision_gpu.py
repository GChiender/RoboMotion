"""Wall-clock tap on the original paired model; no forecasts or annotations loaded."""
from pathlib import Path
from unittest.mock import patch
import sys
from s2r_coast import fresh as base
from s2r_rgb.inputs import lines,require,sha,write


def stamp(seq,side,at,shift,alarm,person):
    require(side in (0,1) and at>=shift and type(alarm) is bool and type(person) is bool,'tap')
    return seq,side,at-shift,int(alarm),int(person)


def gpu(out):
    schedule=base.schedule
    run_arm=base.run_arm
    def capture(arm,net,warm,pairs,anchors,out):
        offset=None
        stamps=[]
        def sched(rx,start):
            nonlocal offset
            offset=start-min(min(a) for a in rx)
            return schedule(rx,start)

        class Log:
            def fresh(self):net.fresh()
            def eval(self,frames):
                if offset is None:return net.eval(frames)
                seq=frames[0][1]['sequence']
                require(len(frames)==2 and seq==frames[1][1]['sequence'],'complete')
                start=len(stamps)
                original=net.lane.one
                def tap(frame,other):
                    result=original(frame,other)
                    j=len(stamps)-start
                    require(j in (0,1) and frame[1]==frames[j][1]['camera'],'side')
                    v=base.f.anonymous(result['tuned'])
                    stamps.append(stamp(seq,j,base.now(),offset,v['alarm'],bool(v['near'] or v['uncertain'])))
                    return result
                net.lane.one=tap
                try:answers=net.eval(frames)
                finally:net.lane.one=original
                require(len(stamps)==start+2,'tap count')
                return answers
        with patch.object(base,'schedule',sched):
            run_arm(arm,Log(),warm,pairs,anchors,out)
        lines(out/(arm+'_tap.jsonl'),stamps)
    with patch.object(base,'run_arm',capture):
        base.gpu(out)
    write(out/'instrument.json',dict(script=sha(Path(__file__)),base=sha(Path(base.__file__)),
                                     fields=['sequence','side','delivered_ns','alarm','person_risk']))


if __name__=='__main__':gpu(Path(sys.argv[1]))
