"""Decompose G01/G02 raw policy shifts and compare saved-batch derivatives. No optimizer."""

from pathlib import Path
import json
import torch
from core_v02 import residual_ppo as p
from protocol import predict, gaussian_kl, verify, AUDIT_SHA
from group02.run import SNAP, G01, read, digest, ensure, validate

ROOT = Path(__file__).resolve().parent


def split(a, b, c, d):
    """Old, new trunk only, new head only, new both. Symmetric attribution in mean space."""
    trunk = ((b - a) + (d - c)) / 2
    head = ((c - a) + (d - b)) / 2

    def energy(x, y):
        return float(((x / 0.2) * (y / 0.2)).sum(-1).mean() / 2)

    out = dict(
        trunk=energy(trunk, trunk),
        head=energy(head, head),
        cross=2 * energy(trunk, head),
        total=float(gaussian_kl(a, d).mean()),
    )
    ensure(
        abs(out["trunk"] + out["head"] + out["cross"] - out["total"]) < 1e-10,
        "KL reconstruction",
    )
    return out


def geometry(a, b):
    a, b = a.double(), b.double()
    x, y = a.norm(), b.norm()
    return dict(
        actor_norm=float(x),
        critic_norm=float(y),
        cosine=float(a @ b / (x * y)) if x * y else None,
    )


def gradients(state, batch):
    clone = {k: w.detach().clone().requires_grad_() for k, w in state.items()}
    obs, raw, logp, adv, target = batch
    mu, v = predict(clone, obs)
    logratio = torch.distributions.Normal(mu, 0.2).log_prob(raw).sum(-1) - logp
    ratio = logratio.exp()
    actor = -p.surrogate(ratio, adv).mean()
    critic = 0.5 * (v - target).square().mean()

    def flat(loss):
        return [
            g.detach().flatten()
            for g in torch.autograd.grad(loss, tuple(clone.values()), retain_graph=True)
        ]

    ag, cg = flat(actor), flat(critic)
    shared = [i for i, k in enumerate(clone) if not k.startswith("4.")]
    a, b = torch.cat(ag), torch.cat(cg)
    shared_geometry = geometry(
        torch.cat([ag[i] for i in shared]), torch.cat([cg[i] for i in shared])
    )
    norm = float((a + b).double().norm())
    return dict(
        shared=shared_geometry,
        all_parameters=geometry(a, b),
        combined_norm=norm,
        hypothetical_global_scale=min(1.0, 0.5 / (norm + 1e-6)),
        loss=float((actor + critic).detach()),
        sample_kl=float((ratio - 1 - logratio).mean().detach()),
    )


def old_permutation(before):
    # Replay only the archived behavior noise and its two epoch permutations in an isolated RNG.
    gen = torch.Generator().set_state(before["rng"])
    d = before["data"]
    sigma = torch.full((16,), 0.2)
    for x, u in zip(d["observation"].view(-1, 265), d["raw"].view(-1, 16), strict=True):
        mean, _ = predict(before["net"], x)
        ensure(torch.equal(torch.normal(mean, sigma, generator=gen), u), "replay drift")
    torch.randperm(900, generator=gen)
    return torch.randperm(900, generator=gen).split(150)[2]


def measure(folder):
    index = json.loads((folder / "audit.json").read_text())
    events = [json.loads(e) for e in (folder / "events.jsonl").read_text().splitlines()]
    last = [e for e in events if e["kind"] == "loss"][-1]
    ensure(last["updates"] == 44 and last["kl"] > 0.03, "different stop")
    summaries = []
    for i in range(3):

        def snapshot(name):
            path = folder / "snapshots" / (name + ".pt")
            if folder == G01:
                code = index["snapshots"][path.name]
            else:
                code = next(e["sha256"] for e in events if e.get("file") == path.name)
            verify(path, code)
            return read(path)

        before = snapshot(f"behavior-{i}")
        after = snapshot(f"candidate-{i}" if i < 2 else "halted")
        batch = p._samples(before["data"])

        def swap(trunk, head):
            state = {k: head[k] if k.startswith("4.") else v for k, v in trunk.items()}
            return predict(state, batch[0])[0].double()

        a, b = before["net"], after["net"]
        mus = swap(a, a), swap(b, a), swap(a, b), swap(b, b)
        stats = dict(
            round=i + 1,
            mean_shift_kl=split(*mus),
            before=gradients(a, batch),
            after=gradients(b, batch),
        )
        ref = (
            index["updates"][i]["full_kl"]
            if folder == G01
            else index["rounds"][i]["full_sample_kl"]
        )
        ensure(abs(stats["after"]["sample_kl"] - ref) < 1e-7, "whole batch KL")
        if i == 2:
            idx = old_permutation(before)
            rejected = gradients(b, tuple(x[idx] for x in batch))
            ensure(
                rejected["loss"] == last["objective"]
                and rejected["sample_kl"] == last["kl"],
                "stop not reproduced",
            )
            stats.update(
                rejected=rejected, rejected_kl_split=split(*(x[idx] for x in mus))
            )
        summaries.append(stats)
    return summaries


def report():
    validate()
    verify(G01 / "audit.json", AUDIT_SHA)
    verify(
        SNAP.parent / "events.jsonl",
        "972efb721fbec8816e4c854411deae831166eb33ac0fac0b056f5f1e15e58ebd",
    )
    state = torch.get_rng_state()
    result = {
        name: measure(folder) for name, folder in (("G01", G01), ("G02", SNAP.parent))
    }
    ensure(torch.equal(state, torch.get_rng_state()), "global RNG changed")
    return dict(
        **result, script_sha256=digest(Path(__file__)), new_samples=0, updates=0
    )


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2, allow_nan=False))
