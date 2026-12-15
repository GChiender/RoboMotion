from bisect import bisect_left

def wrap(x):return (x+180)%360-180
def blend(a,b,s):return wrap(a+s*wrap(b-a))
def available(t,h,rx,target):
    i=bisect_left(t,target)
    return i if i<len(t) and t[0]<=target and h[i]<=rx else -1
def oriented(q,x,scale):return wrap(q+x*360/scale)
def accept(s,n,x):return s>=.55 and n>=4 and abs(x)<=36
