from s2r_vision.build import *
cv2.setNumThreads(1)
s,a=map(Path,sys.argv[1:])
rows=frame_table(s,a)
for cam in CAMERAS:
    for fit,score in [TURNS[:2],TURNS[:2][::-1]]:
        own=[r for r in rows if r["camera"]==cam and r["turn"] in [fit,score]]
        bank=ViewBank((decode(jpeg(s,r)),r["orientation_deg"]) for r in own if r['turn']==fit)
        out=[]
        for row in own:
            if row["turn"]==score:
                out.append({**row,**bank.recognize(decode(jpeg(s,row)))})
        print(cam,fit,score,metrics(out),flush=True)
        print("signed errors p10/50/90",np.percentile([(r["estimate_deg"]-r["orientation_deg"]+180)%360-180 for r in out if r["valid"]],[10,50,90]))
        print(np.percentile([r['top_similarity'] for r in out],[0,10,50,90]),np.percentile([r['margin'] for r in out],[0,10,50,90]))
