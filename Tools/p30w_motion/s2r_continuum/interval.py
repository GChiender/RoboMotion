def check(row,parallel,affinity):
    def t(name):return int(row[name+'_ns'])
    try:
        if row['affinity']!=affinity or int(row['parallel'])!=parallel:return False
        if not parallel:return all(row[k+'_ns']=='' for k in ('copied','prepared','regions','released'))
        return (t('resume')<=t('native')<=t('prepared')<=t('released')<=t('regions')<=t('feature')
            and t('resume')<=t('copied')<=min(t('released'),t('primary')))
    except (KeyError,ValueError,TypeError):
        return False
