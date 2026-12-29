"""Audit fixed G05 development identifiers and KL boundaries. No observations or optimizer."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import isfinite, nextafter, inf
import json
from kl_rule import proposed_rate
from preflight import BEFORE, contract
from review import BASE, ROOT, check, rows

G04 = ROOT.parent / "task_p30w_core_v03" / "g04"
proposal = json.loads((BEFORE / "design.json").read_text())
P = proposal["proposed"]
R = P["rounds_max"]
E = P["epochs"]
PER = P["profiles_per_round"]
ACTIVE = P["slowdown_ticks"]
WIDTH = P["minibatch"]
N = P["batch"] // WIDTH
STOP = P["sample_kl_hard"]
POINT = P["fixed_checkpoint"]


@dataclass(frozen=True)
class Window:
    block: int
    case: int
    total: int
    start: int
    history: str
    gap: int
    side: int


@dataclass(frozen=True)
class Slot:
    slot: int
    block: int
    epoch: int
    piece: int
    ids: tuple = ()


def windows(source):
    check(
        not proposal["training_authorized"] and proposal["decision"] == "defer",
        "not a preflight",
    )
    check(
        PER * R == len(contract.PLAN) == 200
        and (PER, ACTIVE, WIDTH, E) == (50, 18, 150, 3),
        "frozen size",
    )
    by_key = {(int(r["case"]), float(r["mu"])): r for r in source}
    keys = set(product(range(PER * R), P["diagnostic_mu"]))
    check(
        set(by_key) == keys and len(source) == len(keys),
        "missing or repeated reference",
    )
    listed = []
    hashes = set()
    for i, c in enumerate(contract.PLAN):
        sig = contract.source(c)
        raw = sha256(sig.tobytes()).hexdigest()
        hashes.add(raw)
        # Reconstruct the end-exclusive range independently of the saved labels.
        start = P["warmup"] + c["n"]
        if c["history"] != "none":
            start += P["prelude"] + ACTIVE + c["gap"]
        total = P["warmup"] + len(sig)
        check(
            total == start + ACTIVE + P["zero_tail_ticks"]
            and c["block"] == i // PER + 1,
            "range",
        )
        for mu in P["diagnostic_mu"]:
            r = by_key[i, mu]
            check(all(str(v) == r[f] for f, v in c.items()), "input metadata")
            for f, v in dict(
                raw_sha=raw,
                steps=total,
                active=ACTIVE,
                physical_steps=40 * total,
                phase_start=0,
                phase_end=ACTIVE - 1,
                width=P["network"][0],
                stop_ok=1,
                quiet500=1,
                clips=0,
                limits=0,
                zero_exact=1,
            ).items():
                check(str(v) == r[f], "trajectory field " + f)
        listed.append(
            Window(
                c["block"],
                i,
                total,
                start,
                c["history"],
                c["gap"],
                int(c["rate"] > 0) * 2 - 1,
            )
        )
    check(
        len(hashes) == len(listed)
        and sum(v.total for v in listed) == P["max_forward_ticks_per_nominal_pass"],
        "unbound positions",
    )
    return listed


def tokens(v):
    return tuple((v.case, t) for t in range(v.start, v.start + ACTIVE))


def positions():
    return [
        Slot(i + 1, *k)
        for i, k in enumerate(
            product(range(1, R + 1), range(1, E + 1), range(1, N + 1))
        )
    ]


def miniatures(entries):
    """Fixed arithmetic permutations stress order independence. Never generate a training shuffle."""
    out = []
    for item in positions():
        keys = [t for v in entries if v.block == item.block for t in tokens(v)]
        begin = (item.piece - 1) * WIDTH
        # Row-major, reversed and column-major order. Deterministic test fixtures only.
        choices = (
            keys,
            keys[::-1],
            [t for col in range(ACTIVE) for t in keys[col::ACTIVE]],
        )
        group = tuple(choices[item.epoch - 1][begin : begin + WIDTH])
        out.append(Slot(item.slot, item.block, item.epoch, item.piece, group))
    return out


def validate_map(entries, parts):
    expected = positions()
    check(len(parts) == len(expected) == P["max_updates"], "schedule length")
    check(
        [v.case for v in entries] == list(range(PER * R))
        and all(
            v.block == v.case // PER + 1
            and 0 < v.start
            and v.start + ACTIVE + P["zero_tail_ticks"] == v.total
            for v in entries
        ),
        "profile order",
    )
    ids = {
        r: {k for v in entries if v.block == r for k in tokens(v)}
        for r in range(1, R + 1)
    }
    check(
        all(len(k) == P["batch"] for k in ids.values())
        and len(set.union(*ids.values())) == P["max_samples"],
        "eligibility",
    )
    seen = {}
    for ref, part in zip(expected, parts, strict=True):
        check(
            (part.slot, part.block, part.epoch, part.piece)
            == (ref.slot, ref.block, ref.epoch, ref.piece),
            "position mismatch",
        )
        taken = seen.setdefault((part.block, part.epoch), set())
        group = set(part.ids)
        check(
            len(group) == len(part.ids) == WIDTH
            and group <= ids[ref.block]
            and taken.isdisjoint(group),
            "invalid or duplicate position",
        )
        taken.update(group)
    check(all(v == ids[b] for (b, _), v in seen.items()), "partial coverage")
    check(
        parts[POINT - 1].block == 2
        and parts[POINT - 1].epoch == E
        and parts[POINT - 1].piece == N,
        "checkpoint position",
    )
    return dict(
        slots=len(parts),
        checkpoint=POINT,
        unique_positions=sum(map(len, ids.values())),
        appearances=sum(map(len, seen.values())),
    )


def simulate(faults):
    """Only exercise the order of validations. There is no accept/train method."""
    events = [
        (k, t.slot)
        for t in positions()
        for k in (("before", "end") if t.piece == N and t.epoch == E else ("before",))
    ]
    check(set(faults) <= set(events), "unknown event")
    state = dict(
        status="arithmetic_only", validated_slots=0, complete_blocks=0, checkpoint=False
    )
    for stage, i in events:
        val = faults.get((stage, i), 0.0)
        try:
            if stage == "before":
                proposed_rate(P["adam_lr_initial"], 0.0, val)
            elif not isfinite(val) or val > STOP:
                raise FloatingPointError
        except FloatingPointError:
            return dict(state, status="rejected", at=stage, slot=i)
        if stage == "before":
            state["validated_slots"] += 1
        else:
            state["complete_blocks"] += 1
            if i == POINT:
                state["checkpoint"] = True
    return state


def replay():
    """Reapply only the previous recorded G04 rate decisions, no policy deserialization."""
    d = json.loads((G04 / "audit_final.json").read_text())
    for file in ("start.json", "events.jsonl", "end.json"):
        check(
            sha256((G04 / file).read_bytes()).hexdigest() == d["pins"][file],
            "G04 identity",
        )
    end = json.loads((G04 / "end.json").read_text())
    check(
        d["verified_steps"] == end["updates"] == len(d["rates"]) == 47
        and end["status"] == "halted",
        "G04 stop",
    )
    lr = P["adam_lr_initial"]
    for j, r in enumerate(d["rates"], 1):
        lr = proposed_rate(lr, r["analytic_kl"], r["sample_kl"])
        check(r["step"] == j and lr == r["lr"], "rate mismatch")
    q = d["rejected"]
    check(
        lr == q["lr_before"]
        and q["updates"] == 47
        and q["n"] == WIDTH
        and not q["full"]
        and q["sample_kl"] > STOP,
        "rejection point",
    )
    try:
        proposed_rate(lr, q["analytic_kl"], q["sample_kl"])
    except FloatingPointError:
        return dict(
            stopped_before=q["updates"] + 1,
            prior=q["updates"],
            analytic=q["analytic_kl"],
            sample=q["sample_kl"],
        )
    raise ValueError("G04 did not stop")


def inspect():
    plan = windows(rows(BASE / "preflight/mid.csv"))
    blocks = []
    for block in range(1, R + 1):
        part = [v for v in plan if v.block == block]
        c = Counter((v.history, v.gap, v.side) for v in part)
        check(len(c) == 10 and set(c.values()) == {5}, "history or direction balance")
        blocks.append(
            dict(
                block=block,
                profiles=len(part),
                control_steps=sum(r.total for r in part),
                inactive_prior=sum(r.start for r in part),
                positions=sum(len(tokens(r)) for r in part),
                inactive_tail=sum(r.total - r.start - ACTIVE for r in part),
                checks=N * E,
            )
        )
    layout = validate_map(plan, miniatures(plan))
    s = simulate({})
    check(
        s["checkpoint"]
        and s["complete_blocks"] == R
        and s["validated_slots"] == len(positions()),
        "complete order",
    )
    halts = []
    for t in positions():
        for stage in ("before", "end") if t.slot % (N * E) == 0 else ("before",):
            z = simulate({(stage, t.slot): nextafter(STOP, inf)})
            check(
                z["status"] == "rejected"
                and z["at"] == stage
                and z["slot"] == t.slot
                and z["validated_slots"] == t.slot - int(stage == "before")
                and z["checkpoint"] == (t.slot > POINT)
                and z["complete_blocks"] == t.block - 1,
                "fault not contained",
            )
            halts.append(z)
    return dict(
        **layout,
        ever_trained_here=False,
        new_samples=0,
        updates=0,
        training=False,
        hardware=False,
        holdout=False,
        blocked_faults=len(halts),
        historical=replay(),
    ), dict(schedule_blocks=blocks, schedule_halts=halts)


if __name__ == "__main__":
    print(json.dumps(inspect()[0], allow_nan=False))
