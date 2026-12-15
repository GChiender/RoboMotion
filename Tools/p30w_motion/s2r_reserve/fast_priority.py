"""Hold secondary GPU work until the primary graph is queued, preserving every V10 operation."""
from pathlib import Path
from copy import copy
from contextlib import contextmanager
import json, sys
from . import fast_pair as bench


class AfterFirst:
    def __init__(self, net, pool, stream, trace):
        self.model=net.dense
        self.pool=pool
        self.stream=stream
        self.trace=trace

    def launch(self, images):
        import torch
        # Called by Paired.eval immediately after the first-branch output transfer event.
        self.stream.wait_stream(torch.cuda.current_stream())
        def aux():
            with torch.inference_mode(),torch.cuda.stream(self.stream):
                self.model.launch(images)
                values=self.model.finish()
                self.trace['native']=bench.now()
                return values
        self.job=self.pool.submit(aux)

    def finish(self):
        return self.job.result()


def priority(net, pair, pool, stream, trace):
    engine=copy(net)
    engine.dense=AfterFirst(net,pool,stream,trace)
    return engine.eval(pair)


@contextmanager
def strategy():
    # Change the experiment's dispatch only, never a model, threshold or on-disk asset.
    original=bench.split
    try:
        bench.split=priority
        yield
    finally:
        bench.split=original


def run(out):
    with strategy():
        bench.run(out,['base','splitPriority','splitPriority2','base2'])
    (out/'版本.json').write_text(json.dumps(dict(priority=bench.digest(Path(__file__)))))


if __name__=='__main__':
    run(Path(sys.argv[1]))
