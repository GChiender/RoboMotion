"""Audit the stop point against the frozen, per-site records."""
EXPECTED=dict(pauseC='complete',drive='board_imu',imuGap='board_imu',mitGap='board_target',rxGap='rx_imu',native='image_deadline')

def audit(row,sites,evidence):
    n=int(row['position'])
    k=row['profile']
    normal=k=='pauseC'
    if (not 1<=n<=len(sites) or len(set(sites))!=len(sites) or k not in EXPECTED or
            row['first']!=sites[0] or row['last']!=sites[n-1] or row['invoked']!=','.join(sites[:n]) or
            row['held']!=','.join(sites[n:]) or int(row['pending'])!=len(sites)-n or
            int(row['approved'])!=3*(n if normal else n-1) or (normal and n!=len(sites)) or
            row['state']!=('COMPLETED' if normal else 'REVIEW') or row['reason']!=EXPECTED[k] or
            evidence.get((sites[n-1],k))!=(row['trace'],row['reason'])):
        raise ValueError('unverified queue')
    return True
