"""Training by winning and losing (PPO). The only reward is 1 for beating Ante 8.

    python -m training.learn START TAG SEED [--updates 33] [--pool NAME] …    # 33 updates take about 45 minutes on an RTX 5060 Laptop

Training continues from the network START; from zero this reward alone would teach nothing, because a beginner never wins.
Each update waits until another ~2,400 games have ended, while games that are still running carry on into the next one:
- `games` usual games and `gift` games with a changed starting deck (decks.py);
- `drill`, practice games from the middle of saved games (pool.py). Most are short: they stop after a Boss and count the value of the next shop as their result.

All decisions of a game, in blinds and in shops, form one line in the order they were made (chain). What comes after winning a blind is the first decision in
the shop, so spending a consumable to win is weighed against what it could have done there. Blind and shop decisions are then learned together.

The value head learns the chance of beating every Ante, but only the last one counts as reward."""

import argparse
import itertools
import json
import subprocess
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils._pytree import tree_map
from torch.utils.checkpoint import checkpoint

from . import DATA, ROOT, network
from .crew import Crew, Start, drive
from .decks import random_start
from .encoding import DEVICE, rows, width
from .network import decide, together, what
from .pool import Pool
from .splits import branch_seed, train_root
from .tables import TICKETS

GOAL = 8
WORTH = np.eye(GOAL, dtype=np.float32)[-1]  # what beating each Ante is worth
CAP = {"play": 0.009, "shop": 0.014}  # largest change of behaviour (KL) in one update; beyond it the learning rate is halved for good


@dataclass(frozen=True)
class Train:
    start: str
    tag: str
    seed: int  # number of the training run; decides which openings it plays, so never use one twice
    pool: str = "pool"  # where practice positions come from
    updates: int = 33
    warm: int = 4  # first updates of the value head only
    ramp: int = 5  # then this many updates to reach the full learning rate
    games: int = 200
    gift: int = 40
    drill: str = "door:1600,ante:400,blue:60,scope:80"
    lr: float = 1e-3
    epochs: int = 3
    minibatch: int = 2048
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad: float = 0.5
    lam: float = 0.95
    heat: float = 0.0025  # how random the choice of target cards is, see lookahead.search. At 0.01 a choice would waste more than half of what the best target gains
    flow: int = 1024  # games running at the same time
    crew: int = 8  # processes
    save: int = 11
    resume: int = 0  # continue after this update, which must have been saved


# ---------------------------------------------------------------- playing


_TICK = itertools.count()


class Track:
    """Samples of one side (blinds, or shops) in the order they were made. Keeps one block of graphics memory and uses it again."""

    def __init__(self, room=60_000):
        self.room, self.store = room, None
        self.clear()

    def clear(self):
        self.n, self.who, self.rows, self.when = 0, [], [], []

    def add(self, x, out, who):
        """Draw an action for every row and remember everything needed to learn from it. who: numbers of the games."""
        joint, free = out.joint(), torch.ones(len(who), device=DEVICE)
        if hasattr(x, "wide"):
            x = x.wide()
        else:
            free = (x.valid.sum(1) > 1).float()  # nothing can be learned from a decision with a single option
        act, end = torch.multinomial(joint.exp(), 1)[:, 0], self.n + len(who)
        if self.store is None or end > self.room:
            self.room, old = max(self.room, int(end * 1.3)), self.store
            self.store = type(x)(*(f.new_empty((self.room, *f.shape[1:])) for f in x))
            for whole, part in zip(self.store, old or ()):
                whole[: self.n] = part[: self.n]
        for whole, part in zip(self.store, x):
            whole[self.n : end] = part
        self.n = end
        self.who.append(np.array(who))
        self.when.append(next(_TICK))
        self.rows.append((act, joint.gather(1, act[:, None])[:, 0], out.view.chance, free))
        return act

    def states(self):
        return rows(self.store, slice(self.n))


def launcher(cfg, skip=0):
    """launch(i) says how the i-th game begins. Games come in blocks: usual ones, gifts, practice. skip: blocks already played, when continuing."""
    drills = [kind for kind, n in (x.split(":") for x in cfg.drill.split(",") if x) for _ in range(int(n))]
    fresh, block = cfg.games + cfg.gift, cfg.games + cfg.gift + len(drills)
    pool = Pool(cfg.pool) if drills else None

    def launch(i):
        i += skip * block
        place, rng = i % block, np.random.default_rng((cfg.seed, i))
        if place >= fresh:
            return pool.start(drills[place - fresh], rng, branch_seed(cfg.seed, i))
        return Start(train_root(cfg.seed, i), random_start(rng) if place >= cfg.games else None)

    return launch, block


def roll_on(net, crew, tracks, heat, games):
    """Carry on until `games` more games have ended. Samples go to tracks. Returns the numbers of all games that have samples and the Antes each beat, -1 if
    it is still running; in the samples, games are then numbered by their place in this list."""
    crew.over = {}
    for track in tracks.values():
        track.clear()
    fight = lambda x, who: what(tracks["play"].add(x, decide(x, net), who))
    drive(net, crew, lambda x, who: tracks["shop"].add(x, net(x), who), fight, heat, lambda: len(crew.over) >= games)
    ids = np.unique(np.concatenate([w for track in tracks.values() for w in track.who]))
    for track in tracks.values():
        track.who = [np.searchsorted(ids, w) for w in track.who]
    return ids, np.array([crew.over[i]["stage"] // 3 if i in crew.over else -1 for i in ids.tolist()])


# ---------------------------------------------------------------- what each decision was worth


def credit(who, value, outcome, lam, waiting):
    """Generalized advantage estimation without discounting. who: for each moment, the games that decided something; value: in the same order, one row per
    decision; outcome: result of each game. waiting marks games without a result yet: their last decision only serves as what came after the one before, and
    its own advantage is 0. Several columns are treated separately."""
    after, acc = np.array(outcome, np.float32), np.zeros(np.shape(outcome), np.float32)
    adv, end, open_ = np.empty(np.shape(value), np.float32), len(value), np.array(waiting)
    for games in reversed(who):
        now = slice(end - len(games), end)
        end -= len(games)
        if (last := open_[games]).any():
            after[games[last]], open_[games[last]] = value[now][last], False
        acc[games] = after[games] - value[now] + lam * acc[games]
        adv[now], after[games] = acc[games], value[now]
    return adv


def chain(tracks, outcome, lam, waiting):
    """Put the decisions of both sides in one line per game, work out advantages, and split them again: {side: batch}."""
    calls = sorted((when, side, k) for side, track in tracks.items() for k, when in enumerate(track.when))
    who = [tracks[side].who[k] for _, side, k in calls]
    line = torch.cat([tracks[side].rows[k][2] for _, side, k in calls])
    adv = torch.from_numpy(credit(who, line.cpu().numpy(), outcome, lam, waiting)).to(DEVICE)
    whole, sizes = np.concatenate(who), [len(w) for w in who]
    last = len(whole) - 1 - np.unique(whole[::-1], return_index=True)[1]  # each game's last decision
    cut = np.zeros(len(whole), bool)
    cut[last[np.asarray(waiting)[whole[last]]]] = True
    parts = {side: [] for side in tracks}
    for (_, side, _), a, c in zip(calls, adv.split(sizes), torch.from_numpy(cut).to(DEVICE).split(sizes)):
        parts[side].append((a, c))
    out = {}
    for side, track in tracks.items():
        act, logp, told, free = (torch.cat(c) for c in zip(*track.rows))
        mine, stop = (torch.cat(c) for c in zip(*parts[side]))
        out[side] = {"x": track.states(), "act": act, "logp": logp, "adv": mine[:, -1], "ret": mine + told, "value": told[:, -1], "free": free * ~stop}
    return out


# ---------------------------------------------------------------- learning


def plainly(x, net):
    """Run the network with gradients. Blinds are opened first, and large hands are computed separately."""
    if not hasattr(x, "parts"):
        return net(x)
    return together([(i, _few(part, net) if width(part.cards) > 12 else net(part.open())) for i, part in x.parts()])


def _few(x, net, size=8):
    """Hands of 13 cards or more: a few at a time, without keeping what is needed for the gradient; it is computed again later."""
    some = [rows(x, slice(i, i + size)) for i in range(0, len(x.cards), size)]
    outs = [checkpoint(lambda part: net(part.open()), part, use_reentrant=False) if torch.is_grad_enabled() else net(part.open()) for part in some]
    return tree_map(lambda *xs: torch.cat(xs), *outs)


def pick(batch, i):
    return {k: rows(v, i) if k == "x" else v[i] for k, v in batch.items()}


@torch.no_grad()
def ratio_error(net, batch, sizes):
    """Before learning, the probabilities computed again must be those from playing. Returns the largest deviation."""
    worst = 0.0
    for i in torch.arange(len(batch["act"]), device=DEVICE).split(sizes):
        b = pick(batch, i)
        logp = plainly(b["x"], net).joint().gather(1, b["act"][:, None])[:, 0]
        worst = max(worst, ((logp - b["logp"]).exp() - 1).abs().max().item())
    return worst


def update(net, opt, batches, cfg, actor_on):
    """One PPO update over both sides together. actor_on: False trains the value head only. Returns statistics for each side."""
    sizes, logs = [len(b["act"]) for b in batches.values()], {side: [] for side in batches}
    for b in batches.values():
        real = b["adv"][b["free"] > 0]
        b["norm"] = (b["adv"] - real.mean()) / (real.std() + 1e-8) * b["free"]
    still = [] if actor_on else [p for name, p in net.named_parameters() if not name.startswith("far.")]
    for _ in range(cfg.epochs):
        for i in torch.randperm(sum(sizes), device=DEVICE).split(cfg.minibatch):
            opt.zero_grad()
            for (side, batch), some in zip(batches.items(), (i[i < sizes[0]], i[i >= sizes[0]] - sizes[0])):
                if not len(some):
                    continue
                b = pick(batch, some)
                out = plainly(b["x"], net)
                log_ratio = out.joint().gather(1, b["act"][:, None])[:, 0] - b["logp"]
                ratio = log_ratio.exp()
                actor = -torch.min(ratio * b["norm"], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b["norm"]).sum() / b["free"].sum().clamp(min=1)
                wrong = nn.functional.binary_cross_entropy_with_logits(out.view.logit, b["ret"], reduction="none")
                critic, entropy = (wrong * out.view.ahead).sum(1).mean(), out.entropy().mean()
                loss = actor + cfg.value_coef * critic - cfg.entropy_coef * entropy if actor_on else critic
                (loss * len(some) / len(i)).backward()
                logs[side].append(torch.stack([(ratio - 1 - log_ratio).mean(), entropy, critic]).detach())
            for p in still:
                p.grad = None
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad)
            opt.step()
    told = {}
    for side, b in batches.items():
        kl, entropy, critic = torch.stack(logs[side]).mean(0).tolist()
        assert np.isfinite([kl, entropy, critic]).all(), "the loss is not finite"
        ret = b["ret"][:, -1]
        told[side] = {"rows": len(b["act"]), "kl": kl, "entropy": entropy, "critic": critic, "explained": (1 - (ret - b["value"]).var() / ret.var().clamp(min=1e-8)).item()}
    return told


# ---------------------------------------------------------------- runs


PLAYER = Path(__file__).with_name("player.pt")  # the trained player that comes with this code. It can be used like a run named "player"


def last(run):
    """Number of the latest saved update of a run, 0 if there is none."""
    return max((int(p.stem.split("_")[1]) for p in (DATA / run).glob("policy_*.pt")), default=int(run == PLAYER.stem and PLAYER.exists()))


def saved(run, update=None):
    """What a run saved: {"net": parameters, …}."""
    file = DATA / run / f"policy_{update or last(run)}.pt"
    return torch.load(PLAYER if run == PLAYER.stem and not file.exists() else file, map_location=DEVICE)


def name(cfg):
    return f"{cfg.tag}-{cfg.seed}"


def clock():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def train(cfg):
    out = DATA / name(cfg)
    if not cfg.resume:
        out.mkdir(parents=True)
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        (out / "config.json").write_text(json.dumps(asdict(cfg) | {"commit": git}, indent=1))
    torch.manual_seed(cfg.seed + 1_000 * cfg.resume)
    kept = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()][: cfg.resume] if cfg.resume else []
    if kept:
        (out / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in kept))
    _, block = launcher(cfg)
    skip = (kept[-1]["launched"] + cfg.flow) // block + 2 if kept else 0  # beyond every game that was started before the break
    crew = Crew(cfg.crew, launcher(cfg, skip)[0]).flow(cfg.flow)
    start = saved(name(cfg), cfg.resume) if cfg.resume else saved(cfg.start)
    net = network.load(start["net"])
    net.far.worth.copy_(torch.from_numpy(WORTH))
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, fused=DEVICE.type == "cuda")
    if "adam" in start:
        opt.load_state_dict(start["adam"])
    slow, begun = (kept[-1]["slow"], clock() - kept[-1]["seconds"]) if kept else (1.0, clock())
    tracks = {"play": Track(), "shop": Track()}
    if kept:
        roll_on(net, crew, tracks, cfg.heat, block)  # right after a restart the short games end first; this batch is not used
    for u in range(cfg.resume + 1, cfg.updates + 1):
        t = clock()
        ids, passed = roll_on(net, crew, tracks, cfg.heat, block)
        t1, over, usual = clock(), passed >= 0, ids % block < cfg.games
        stopped = np.array([i in crew.over and crew.over[i]["stopped"] for i in ids.tolist()])
        outcome = (passed[:, None] > np.arange(GOAL)).astype(np.float32)
        batches = chain(tracks, outcome, cfg.lam, ~over | stopped)
        row = {"update": u, "launched": int(ids[-1]) + 1 + skip * block, "won": float((passed[over & usual] == GOAL).mean()), "antes": outcome[over & usual].mean(0).round(4).tolist()}
        if u == cfg.resume + 1 or u % cfg.save == 1:
            row["ratio error"] = max(ratio_error(net, batches[side], [len(w) for w in track.who]) for side, track in tracks.items())
            assert row["ratio error"] < 1e-2, f"update {u}: the probabilities differ from those while playing by {row['ratio error']:.1e}"
        torch.cuda.empty_cache()
        rise = min(1.0, (u - cfg.warm) / cfg.ramp) if u > cfg.warm else 1.0
        for group in opt.param_groups:
            group["lr"] = cfg.lr * slow * rise * (1 - (u - 1) / cfg.updates)
        row |= update(net, opt, batches, cfg, u > cfg.warm)
        if u > cfg.warm and any(row[side]["kl"] > CAP[side] for side in CAP):
            slow /= 2
        done = [r["count"] for i, r in crew.over.items() if i % block < cfg.games]
        row |= {"slow": slow, "count": {k: round(float(np.mean([c[k] for c in done])), 3) for k in (*COUNTED, *TICKETS)}, "seconds": round(clock() - begun, 1), "playing": round(t1 - t, 1)}
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"update {u}: usual games won {row['won']:.1%} | KL {row['play']['kl']:.4f} {row['shop']['kl']:.4f} | explained {row['play']['explained']:.1%} {row['shop']['explained']:.1%} | rate ×{slow} | {row['seconds']:.0f} s", flush=True)
        if u % cfg.save == 0 or u == cfg.updates:
            torch.save({"net": net.state_dict(), "update": u} | ({"adam": opt.state_dict()} if u < cfg.updates else {}), out / f"policy_{u}.pt")
    crew.close()


COUNTED = ("used", "used_planet", "sell", "sell_planet", "use_in_pack", "tarot", "planet", "hold_planet", "card", "celestial", "arcana", "standard", "spectral", "reroll", "skip_blind", "reroll_boss")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Train):
        needed = f.name in ("start", "tag", "seed")
        parser.add_argument(f.name if needed else f"--{f.name}", type=f.type, **({} if needed else {"default": f.default}))
    train(Train(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
