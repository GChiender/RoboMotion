from bisect import bisect_left
def wrap(x):return x%360
def blend(a,b,s):return a+s*(b-a)
def available(t,h,rx,target):return bisect_left(t,target)
def oriented(q,x,scale):return wrap(q+x*360/scale)
def accept(s,n,x):return s>=.55
