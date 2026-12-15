"""Per simulated inspection run. Evidence can veto, never grant movement or resolve a review."""
import json
import os
from pathlib import Path

MAX_MS=3000


class Guard:
    def __init__(self,path):
        self.path=Path(path)
        self.reason='panel_no_session'
        self.current=None
        self.seen=set()
        self.last=-1

    @classmethod
    def start(cls,path):
        g=cls(path)
        with g.path.open('x',encoding='utf-8') as f:
            f.write('{"kind":"started","version":1}\n')
            f.flush()
            os.fsync(f.fileno())
        g.reason=None
        return g

    @classmethod
    def restore(cls,path):
        """Never restart unattended, including after missing or damaged evidence."""
        g=cls(path)
        g.reason='panel_restart_review'
        try:
            records=[json.loads(line) for line in g.path.read_text().splitlines()]
            if not records or records[0]!={'kind':'started','version':1}:raise ValueError()
            for r in records[1:]:
                if r['kind']=='review':
                    why=r.get('reason')
                    if isinstance(why,str) and why.startswith('panel_'):g.reason=why
                    break
        except (TypeError,OSError,ValueError,KeyError,UnicodeError):
            g.reason='panel_journal_fault'
        return g

    def _write(self,**event):
        try:
            raw=(json.dumps(event,separators=(',',':'))+'\n').encode()
            fd=os.open(self.path,os.O_APPEND|os.O_WRONLY|os.O_NOFOLLOW)
            try:
                if os.write(fd,raw)!=len(raw):raise OSError('short write')
                os.fsync(fd)
            finally:os.close(fd)
        except OSError:
            self.current=None
            self.reason='panel_journal_fault'
            return False
        return True

    def reject(self,why,ms,step,action):
        if self.reason is None:
            self.reason=why
            self.current=None
            self._write(kind='review',ms=ms if type(ms) is int else None,
                step=step if type(step) is int else None,
                action=action if type(action) is str else None,reason=why)
        return False

    def observe(self,ms,step,action,result):
        if self.reason:return False
        if not (type(ms) is int and ms>self.last and type(step) is int and step>=0
                and type(action) is str and action.strip() and action not in self.seen
                and self.current is None):
            return self.reject('panel_unbound',ms,step,action)
        if type(result) is not str or result!='normal':
            alarm=type(result) is str and result=='alarm'
            return self.reject('panel_alarm' if alarm else 'panel_unreadable',ms,step,action)
        self.last=ms
        self.seen.add(action)
        self.current=(ms,step,action)
        return self._write(kind='normal',ms=ms,step=step,action=action)

    def consume(self,ms,step,action):
        if self.reason:return False
        if self.current is None or type(step) is not int or type(action) is not str or self.current[1:]!=(step,action):
            return self.reject('panel_missing_or_mismatched',ms,step,action)
        if type(ms) is not int or not 0<=ms-self.current[0]<=MAX_MS:
            return self.reject('panel_stale',ms,step,action)
        self.last=ms
        self.current=None
        return self._write(kind='consumed',ms=ms,step=step,action=action)
