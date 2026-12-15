"""Hash a completed ordinary P30W recording. Never opens a robot, video or decoder."""
from contextlib import ExitStack, contextmanager
import argparse
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat
import sys
import uuid

ROOT = Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集'
REQUIRED = {'latentos/imu', 'latentos/joint_state', 'latentos/joint_command_mit'}
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
READ = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
BLOCK = 1024 * 1024


def require(condition):
    if not condition:
        raise ValueError('integrity check failed')


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs))
    return data


def positive(value):
    return type(value) is int and value > 0


def owned(s):
    require(s.st_uid == os.getuid() and not s.st_mode & 0o022)


def signature(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size, s.st_ctime_ns, s.st_mtime_ns)


def directory(stack, path):
    """Pin every path component, including the output directory, without following links."""
    path = Path(path).absolute()
    require(path.anchor == '/' and '..' not in path.parts)
    fd = os.open('/', DIRECTORY)
    stack.callback(os.close, fd)
    for name in path.parts[1:]:
        fd = os.open(name, DIRECTORY, dir_fd=fd)
        stack.callback(os.close, fd)
    owned(os.fstat(fd))
    return fd


def regular(folder, name):
    before = os.stat(name, dir_fd=folder, follow_symlinks=False)
    require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1)
    # Private capture directories can contain files created under a group-writable umask.
    require(before.st_uid == os.getuid() and not before.st_mode & 0o002)
    stream = os.fdopen(os.open(name, READ, dir_fd=folder), 'rb')
    if signature(before) != signature(os.fstat(stream.fileno())):
        stream.close()
        raise ValueError('changed file')
    return stream


def read_stop(events):
    # Metadata only. Require a single matching lifecycle with a terminal newline.
    first = last = None
    for line in events:
        require(line.endswith(b'\n'))
        event = json.loads(line, object_pairs_hook=unique)
        if first is None:
            require(event['event'] == 'capture_start' and set(event['required_topics']) == REQUIRED)
            first = event
        else:
            require(event['event'] != 'capture_start' and last['event'] != 'capture_stop')
        last = event
    require(first and last['event'] == 'capture_stop' and last['state'] == 'completed')
    return first, last


def check_meta(meta, status, events):
    require(meta['event'] == 'session_start' and meta['source_kind'] == 'real'
            and meta['device'] == 'P30W-C0-HW0D3' and meta['transport'] == 'pinned_ssh')
    # Directed telemetry is a child of a session and cannot be sealed as another run.
    require('parent_capture_id' not in meta and 'parent_session' not in meta)
    require(re.fullmatch('[0-9a-f]{32}', meta['capture_id']))
    require(str(uuid.UUID(meta['boot_id'])) == meta['boot_id'])
    model = Path(meta['urdf'])
    require(model.is_absolute() and '..' not in model.parts and model.suffix == '.urdf'
            and re.fullmatch('[0-9a-f]{64}', meta['urdf_sha256']))
    start, stop = events
    require(status['schema_version'] == 1 and status['state'] == 'completed'
            and status['ready'] is False and status['queue_loss_by_topic'] == {}
            and status['reason'] in ('SIGINT', 'SIGTERM', 'time_limit')
            and stop['reason'] == status['reason'] and status['transport_up'] is True)
    require(positive(status['closed_segments']) and status['closed_segments'] <= 999999)
    require(status['updated_mono_ns'] == status['stop_mono_ns'])
    for clock in ('mono_ns', 'unix_ns'):
        key = 'host_' + clock
        require(all(positive(row[key]) for row in (meta, start, stop)))
        require(start[key] == status['start_' + clock] and stop[key] == status['stop_' + clock])
    require(meta['host_mono_ns'] <= start['host_mono_ns'] < stop['host_mono_ns'])
    require(not REQUIRED.intersection(status['missing_topics'] + status['silent_topics']))
    for topic in REQUIRED:
        seen = status['last_seen_mono_ns'][topic]
        require(positive(status['frames'][topic]) and positive(seen)
                and start['host_mono_ns'] <= seen <= stop['host_mono_ns'])


@contextmanager
def inventory(root, name):
    """Hold both producer locks through publication. Opaque bytes stay in their source."""
    require(re.fullmatch(r'步控_[0-9]{8}T[0-9]{6}_[0-9]{9}Z', name))
    with ExitStack() as stack:
        parent = directory(stack, root)
        session = directory(stack, root / name)
        raw = directory(stack, root / name / 'raw')
        for folder in (session, raw):
            require(not os.fstat(folder).st_mode & 0o077)
        watched = {}

        def watch(folder, filename, info):
            watched[folder, filename] = signature(info)

        watch(parent, name, os.fstat(session))
        watch(session, 'raw', os.fstat(raw))
        for lock in ('record.lock', 'capture-writer.lock'):
            f = stack.enter_context(regular(session, lock))
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            watch(session, lock, os.fstat(f.fileno()))

        files = {}

        def add(folder, filename, parser=None):
            with regular(folder, filename) as f:
                info = os.fstat(f.fileno())
                watch(folder, filename, info)
                require(info.st_size > 0)
                digest = hashlib.sha256()
                for chunk in iter(lambda: f.read(BLOCK), b''):
                    digest.update(chunk)
                require(f.tell() == info.st_size)
                key = ('raw/' if folder == raw else '') + filename
                files[key] = dict(size=info.st_size, sha256=digest.hexdigest())
                if parser:
                    f.seek(0)
                    return parser(f)

        def metadata(f):
            require(os.fstat(f.fileno()).st_size <= BLOCK)
            return json.load(f, object_pairs_hook=unique)

        meta = add(session, 'session.json', metadata)
        status = add(session, 'capture.json', metadata)
        events = add(session, 'events.jsonl', read_stop)
        check_meta(meta, status, events)
        add(session, 'tunnel.jsonl')
        for optional in ('markers.jsonl', 'frozen-input.json', 'capture.tmp'):
            try:
                os.stat(optional, dir_fd=session, follow_symlinks=False)
            except FileNotFoundError:
                continue
            require(optional != 'capture.tmp')
            add(session, optional)
        frozen = files.get('frozen-input.json', {}).get('sha256')
        require(frozen == meta.get('frozen_input_sha256'))
        shards = sorted(os.listdir(raw))
        require(len(shards) == status['closed_segments'])
        for i, shard in enumerate(shards, 1):
            require(shard == f'{i:06d}.jsonl.gz')
            add(raw, shard)

        for (folder, filename), expected in watched.items():
            require(signature(os.stat(filename, dir_fd=folder, follow_symlinks=False)) == expected)
        result = dict(schema='p30w-byte-seal/v1', scope='integrity_only',
                      capture_id=meta['capture_id'], device=meta['device'],
                      urdf_sha256=meta['urdf_sha256'], files=files)
        yield (json.dumps(result, sort_keys=True, separators=(',', ':')) + '\n').encode()


def process(root, name, manifest, digest):
    path = Path(manifest).expanduser().absolute()
    require(path.is_relative_to(Path.home()) and not path.is_relative_to(root.absolute()))
    require('..' not in path.parts and path.suffix == '.json')
    with ExitStack() as stack:
        dest = directory(stack, path.parent)
        if digest is not None:
            require(re.fullmatch('[0-9a-f]{64}', digest))
            with regular(dest, path.name) as f:
                # Do not parse or dereference any names in an untrusted manifest.
                check = hashlib.sha256()
                for chunk in iter(lambda: f.read(BLOCK), b''):
                    check.update(chunk)
                require(hmac.compare_digest(check.hexdigest(), digest))
        with inventory(root, name) as body:
            actual = hashlib.sha256(body).hexdigest()
            if digest is not None:
                require(hmac.compare_digest(digest, actual))
                return 'OK'
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW
            with os.fdopen(os.open(path.name, flags, 0o600, dir_fd=dest), 'wb') as output:
                output.write(body)
                output.flush()
                os.fsync(output.fileno())
            os.fsync(dest)
            return actual


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for action in ('seal', 'verify'):
        sub = commands.add_parser(action)
        sub.add_argument('session', help='普通步控母场次的目录名')
        sub.add_argument('manifest', help='采集树以外的本机清单路径，后缀 .json')
        if action == 'verify':
            sub.add_argument('--sha256', required=True, help='在清单外保管的可信摘要')
    args = parser.parse_args(argv)
    try:
        print(process(root, args.session, args.manifest, getattr(args, 'sha256', None)))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError):
        print('拒绝操作。请核对母场次身份、私有路径、收尾、锁、分片和外部摘要。', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
