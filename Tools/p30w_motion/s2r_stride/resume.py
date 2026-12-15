"""Renew a reviewed checkpoint only on new evidence, never reactivate the command."""
from contextlib import closing
import sqlite3
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from s2r_response import renew
from s2r_response.renew import require


def reseal(review,path):
    """Caller supplies a live review-only session created from a trusted proof."""
    dispatch,proof=review._dispatch,review._proof
    graph=dispatch._graph
    require(graph.last_ms>proof.last_ms,'new observation required')
    require(graph.proof==proof and dispatch._active is None and dispatch._index==proof.cursor,'identity')
    next_proof=replace(proof,last_ms=graph.last_ms)
    renew._restore_identity(graph._graph,next_proof)
    review.snapshot(path)
    return replace(next_proof,digest=sha256(Path(path).read_bytes()).hexdigest())


def advance(review,previous,path):
    """Single writer, immutable images. Keep the latest proof separately across restarts."""
    old=Path(previous)
    require(old.is_file() and not old.is_symlink(),'previous snapshot')
    data=old.read_bytes()
    require(sha256(data).hexdigest()==review._proof.digest,'previous digest')
    with closing(sqlite3.connect(':memory:')) as src:
        src.deserialize(data)
        query='SELECT mission,event,digest,answer FROM events ORDER BY rowid'
        past=src.execute(query).fetchall()
    current=review._dispatch._graph.db.execute(query).fetchmany(len(past))
    require(current==past,'event prefix changed')
    return reseal(review,path)
