"""Select one validated JSON proposal. No network, actuator or file operations."""
import asyncio
import json
from queue import Empty, Queue
import re
from threading import BoundedSemaphore, Thread
from time import monotonic


# Even if a faulty provider never yields, it cannot block the caller or grow
# the number of live workers without bound. Providers and validators must be pure.
_SLOTS = BoundedSemaphore(8)
_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9.:_/-]{0,63}')


def _ms(value, minimum=1):
    if type(value) is not int or not minimum <= value <= 60000:
        raise ValueError("invalid millisecond budget")
    return value


def _check_providers(providers):
    if not isinstance(providers, list) or len(providers) > 8:
        raise ValueError("expected at most eight providers")
    names = set()
    for name, fn in providers:
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in names or not callable(fn):
            raise ValueError("invalid or duplicate provider")
        names.add(name)
    return providers


def _script(spec):
    if not isinstance(spec, dict) or set(spec) - {'name', 'delay_ms', 'reply', 'error'}:
        raise ValueError("invalid scripted provider")
    delay = _ms(spec.get('delay_ms', 0), minimum=0)
    failed = spec.get('error') is True
    if failed and 'reply' not in spec:
        raw = None
    elif 'error' not in spec and isinstance(spec.get('reply'), (dict, str)):
        reply = spec['reply']
        raw = reply if isinstance(reply, str) else json.dumps(reply, allow_nan=False)
    else:
        raise ValueError("provide either a JSON reply or error=true")

    async def run(_request):
        await asyncio.sleep(delay / 1000)
        if failed:
            raise ConnectionError("simulated disconnect")
        return raw

    return spec.get('name'), run


def scripted_providers(specs):
    """Build offline models from JSON. A string reply may intentionally be malformed."""
    if not isinstance(specs, list) or len(specs) > 8:
        raise ValueError("expected at most eight scripted providers")
    return _check_providers([_script(spec) for spec in specs])


def _worker(fn, payload, validate, deadline, output):
    async def infer():
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError
        return await asyncio.wait_for(fn(json.loads(payload)), timeout=remaining)

    status, command = 'ERROR', None
    try:
        raw = asyncio.run(infer())
        if monotonic() >= deadline:
            status = 'TIMEOUT'
        elif isinstance(raw, str):
            try:
                parsed = validate(raw)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                status, command = 'OK', parsed
            else:
                status = 'INVALID'
        else:
            status = 'INVALID'
    except asyncio.TimeoutError:
        status = 'TIMEOUT'
    except (Exception, asyncio.CancelledError):
        # Keep model content, credentials and exception messages out of audit records.
        status = 'ERROR'
    finally:
        _SLOTS.release()
        output.put_nowait((status, command))


def _attempt(fn, payload, validate, deadline):
    # A fresh mailbox per attempt makes stale replies unreachable after timeout.
    if not _SLOTS.acquire(blocking=False):
        return 'ERROR', None
    output = Queue(maxsize=1)
    try:
        Thread(target=_worker, args=(fn, payload, validate, deadline, output), daemon=True).start()
    except RuntimeError:
        _SLOTS.release()
        return 'ERROR', None
    try:
        result = output.get(timeout=max(0, deadline - monotonic()))
    except Empty:
        return 'TIMEOUT', None
    return result if monotonic() < deadline else ('TIMEOUT', None)


def route(request, providers, validate, *, per_model_ms=400, total_ms=900):
    """Synchronous boundary. Only a validated JSON object can win, including refusals.

    Adapters are async callables with no device privileges. The caller owns the
    schema, freshness checks, permission checks and any downstream execution.
    """
    start = monotonic()
    end = start + _ms(total_ms) / 1000
    limit = _ms(per_model_ms) / 1000
    attempts = []

    def finish(reason, selected=None, command=None):
        return dict(status='OK' if selected is not None else 'HOLD', reason=reason,
                    selected=selected, command=command, attempts=attempts,
                    elapsed_ms=round((monotonic() - start) * 1000, 3))

    if not _check_providers(providers):
        return finish('NO_PROVIDERS')
    if not isinstance(request, dict):
        return finish('INVALID_REQUEST')
    try:
        payload = json.dumps(request, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return finish('INVALID_REQUEST')
    for name, fn in providers:
        before = monotonic()
        if before >= end:
            return finish('DEADLINE')
        deadline = min(end, before + limit)
        status, command = _attempt(fn, payload, validate, deadline)
        after = monotonic()
        if after >= deadline:
            status, command = 'TIMEOUT', None
        attempts.append(dict(name=name, status=status, elapsed_ms=round((after-before)*1000, 3)))
        if after >= end:
            return finish('DEADLINE')
        if status == 'OK':
            return finish('VALIDATED', name, command)
    return finish('EXHAUSTED')
