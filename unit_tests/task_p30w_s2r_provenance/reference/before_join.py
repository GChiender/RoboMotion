def join(receipt,frame,error,packets):
    rows=[p for p in packets if p['rx']<=receipt]
    return (rows[-1]['seq'],None) if rows else (None,'missing')
def gap_bound(rows,ppm):return 0,None,None
