def source_faults(current,last,gap):
    return ['sequence'] if last is not None and current!=last+1 else []
