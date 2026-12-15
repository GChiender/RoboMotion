class Source:
    def __init__(self,max_age_ns=150_000_000,max_error_ns=4_000_000):pass
    def step(self,now_ns,seq,sample_ns,generated_ns,received_ns,uncertainty_ns):
        return None if received_ns<=now_ns and now_ns-received_ns<=150_000_000 else 'stale'
    def tick(self,now_ns):return None
