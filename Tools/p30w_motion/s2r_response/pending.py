"""Display a reconciled simulation record without opening a dispatcher or granting motion."""
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[3] / 'unit_tests/task_p30w_s2r_response/main/巡检.sqlite3'
SHA256 = '74d719005f565b47562fcf6272577e8b8f4e03b2bafce03b2583a0fc021d1908'


def read(site, phase, duration):
    with CATALOG.open('rb') as data:
        if hashlib.file_digest(data, 'sha256').hexdigest() != SHA256:
            raise ValueError('巡检库校验失败')
    with closing(sqlite3.connect(CATALOG.as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT site, family, phase, duration_ms, stop_ms, pending, cursor,
            status, permits, new_receipts, executions, device, trace
            FROM response_reconciled WHERE site=? AND phase=? AND duration_ms=?
            AND status='REVIEW' AND id_matches=16 AND review_frames=id_matches
            AND cursor=duplicate_cursor AND permits=0 AND executions=0 AND new_receipts=0 AND device=0""",
            (site, phase, int(duration))).fetchall()
    if len(rows) != 1 or rows[0]['pending'] != f"{site}-{phase}:P30W:1:0:{rows[0]['cursor']}":
        raise ValueError('待核动作记录缺失或有冲突')
    return dict(rows[0], simulation_only=True, resume=False)


if __name__ == '__main__':
    if (len(sys.argv) != 4 or sys.argv[1] not in {f'U{i}' for i in range(801, 833)}
            or sys.argv[2] not in ('outbound','pivot','home') or sys.argv[3] not in ('200','6000')):
        print('pending U801..U832 outbound|pivot|home 200|6000', file=sys.stderr)
        sys.exit(2)
    print(json.dumps(read(*sys.argv[1:]), ensure_ascii=False))
    sys.exit(3)
