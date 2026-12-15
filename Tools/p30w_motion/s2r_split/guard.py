from s2r_isolation.factor import HERE as PRIOR,sha,require,read,save
HERE=PRIOR.parents[1]/'task_p30w_s2r_split/main'
PIN='ef13c9a7807aefbbbe19ed12a47eaaa03c7c245455b91da648f7fd8f65bd33ad'
def wait(i,ages,events,on):
    if not i:return False
    prev=ages[i-1]
    require(type(prev)==int and prev>=0,'invalid capture age')
    if not on or prev<150000000:return False
    if not events[i-1].wait(timeout=5):raise TimeoutError('previous features unavailable')
    return True
