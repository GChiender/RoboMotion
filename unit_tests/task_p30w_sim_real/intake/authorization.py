"""Bind the earlier calibration session to a verified pair. Never decode or expose blind data."""
from contextlib import ExitStack
import hashlib
import hmac
import json
from pathlib import Path
import re
import sys

_SEAL = Path(__file__).resolve().parents[1] / "seal"
sys.path.insert(0, str(_SEAL))
try:
    import pair
    import seal_session as seal
finally:
    sys.path.pop(0)

# Existing development inputs are excluded in either role, even under a new directory name.
_DEVELOPMENT = {
    "步控_20261211T092739_087264209Z": "30296c7b8cda44bfb0418b586a2fd281",
    "步控_20261212T020144_818778464Z": "9568ad8d6962449f965d3e1b2a1836e9",
    "步控_20261212T022002_376950376Z": "2de55b108fce4a01a1c92836c11f00aa",
}


def _spec(spec):
    seal.require(isinstance(spec, (tuple, list)) and len(spec) == 3)
    name, path, trusted = spec
    # Missing digests select seal creation in seal.process. Reject both specs before any I/O.
    seal.require(isinstance(name, str) and name not in _DEVELOPMENT)
    seal.require(isinstance(trusted, str) and re.fullmatch("[0-9a-f]{64}", trusted))
    return name, Path(path).expanduser().absolute(), trusted


def _manifest(spec):
    _, path, trusted = spec
    # Pin the same non-linked file type used by pair and recheck bytes before consuming fields.
    with ExitStack() as stack:
        folder = seal.directory(stack, path.parent)
        with seal.regular(folder, path.name) as stream:
            blob = stream.read()
    seal.require(hmac.compare_digest(hashlib.sha256(blob).hexdigest(), trusted))
    record = json.loads(blob, object_pairs_hook=seal.unique)
    seal.require(record["capture_id"] not in _DEVELOPMENT.values())
    return record


def verify_pair(calibration, blind):
    """Call before AND after calibration ingestion. Compare both results and decoded provenance."""
    try:
        a, b = _spec(calibration), _spec(blind)
        seal.require(a[0] != b[0])
        # check_pair enforces capture_only, distinct identities and shard sets, ordered nonoverlap,
        # matching device and URDF, and the full byte inventory of both sources.
        seal.require(pair.check_pair(seal.ROOT, a, b) == "integrity_only")
        record = _manifest(a)
        _manifest(b)
        return dict(session=str(seal.ROOT / a[0]), capture_id=record["capture_id"],
                    sha256={name: row["sha256"] for name, row in record["files"].items()},
                    calibration_sha256=a[2], blind_sha256=b[2])
    except (OSError, ValueError, KeyError, AttributeError, TypeError, RecursionError):
        raise ValueError("两场验封未通过，请核对母场身份、先后顺序和独立保管的摘要。") from None
