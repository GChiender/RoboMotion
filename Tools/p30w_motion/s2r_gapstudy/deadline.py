"""Event times are integer ns. Never subtract timestamps from different domains."""
TICK=20_000_000
LIMIT={'imu':10_000_000,'state':4_000_000,'target':4_000_000}
class Receiver:
    """First violation stays latched. Only streams with a first packet are monitored."""
    def __init__(self):
        self.fault=None
        self.time=-1
        self.last={}

    def accept(self,topic,board,host):
        prev=self.last.get(topic)
        if (topic not in LIMIT or type(board) is not int or board<0
            or (prev is not None and board<=prev[0])):
            raise ValueError('invalid board sample')
        self.check(host)
        if self.fault is None and prev and board-prev[0]>LIMIT[topic]:
            self.fault=('board',topic,host)
        self.last[topic]=(board,host)

    def check(self,now):
        if type(now) is not int or now<0 or now<self.time:raise ValueError('invalid host time')
        self.time=now
        if self.fault is None and self.last:
            first,stream=min((host+TICK+1,name) for name,(_,host) in self.last.items())
            if now>=first:self.fault=('rx',stream,first)
        return self.fault

def polled(before,after,tick=TICK):
    """A packet arriving on a decision boundary is processed before that decision."""
    return ((before+TICK)//tick+1)*tick < after
