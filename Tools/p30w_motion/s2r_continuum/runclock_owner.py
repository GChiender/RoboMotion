def ownership(row,cut,last_warm):
    """Assign by the exposure interval, not by whichever room is running upon delivery."""
    _,f,r,_,end,margin=row
    if r<=cut:
        return ('V702','pending' if end>cut else 'active')
    if f-margin<cut:
        return ('','quarantined')
    return ('V703','warm' if r<=last_warm else 'active')
