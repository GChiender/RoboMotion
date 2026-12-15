MS=1000000
class Fresh:
    def tick(self,t,full=(),alerts=(),faults=(),clear=True):
        return dict(valid=bool(full),new=bool(full),alarm=False,unknown=False,age=None,
                    serial=None,fault='no_new_full' if not full else None)
