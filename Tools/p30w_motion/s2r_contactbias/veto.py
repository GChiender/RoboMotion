"""Lock simulation fault releases to the original double-camera observation clock."""
POLICY={'second_close':(10,40,'occupied'),'late_close':(10,40,'late'),
        'pause':(0,20,'missing'),'frozen':(0,20,'frozen')}
def trigger(t,row):
    commit,move,onset,solid,capture,stop=map(int,(row[x] for x in
      ['commit_ms','move_ms','onset_ms','solid_ms','capture_ms','stop_ms']))
    if (any(x%20 for x in [t,commit,move,onset,stop]) or not 0<=commit<=move<onset
       or solid!=onset or POLICY.get(row['case'])!=(capture-onset,stop-onset,row['reason'])):
        raise ValueError('invalid observation')
    return row['reason'] if t>=stop else ''
