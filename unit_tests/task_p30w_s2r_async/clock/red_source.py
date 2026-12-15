from bisect import bisect_right

def adjacent(ts,h,t,r):return bisect_right(ts,t)-1
def nearest(ts,t):return bisect_right(ts,t)-1
def common(a,b,ea,eb,cap):return abs(a-b)<=cap
def latency(z):return [a-b for a,b in zip(z[1:],z)]
def kind(flags):return 'unknown'
