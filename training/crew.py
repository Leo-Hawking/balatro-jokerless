"""Many games at once: several processes move the games forward, the main process runs the network.

Two thirds of the time goes into plain Python: taking a step, listing the options, turning positions into numbers. Games do not depend on each other, so
several processes can do that side by side. They are forks of the main process, take a few dozen MB each and never touch the graphics card. The main process
puts their numbers together in the order of the games, so the result is the same as with a single process.

Crew.flow keeps the number of running games constant by starting a new game whenever one ends. Otherwise most steps would be spent on the last few games."""

import gc
import itertools
import multiprocessing
import traceback
import warnings
from collections import Counter
from typing import NamedTuple

import numpy as np
import torch
from balatro_jokerless import Env

from .encoding import DEVICE, ITEM, LOOKED, N_CHOICES, N_HAND, digits, reshaped, shop_digits, upload, width
from .consumables import AIMS
from .game import Game, options, progress
from .lookahead import N_TRY, aim, choose, dealt, scout, to_aim, to_try, trials
from .network import Stop, decide, pack
from .tables import CHOSEN


class Start(NamedTuple):
    """How a game begins."""

    seed: int | str  # a string is a seed of the original game
    state: dict | None = None  # deck, levels, money, vouchers … to start with; None for the usual start
    actions: tuple = ()  # moves to repeat first
    reseed: int | None = None  # then redraw everything the player has not seen
    boss: str = ""  # replace the Boss of this Ante
    until: int = 0  # stop in the first shop after the Boss of this Ante; 0 plays to the end


def begin(start):
    env = Env(start.seed, start.state)
    for action in start.actions:
        env.step(action)
    if start.boss:
        env.set_boss(start.boss)
    if start.reseed is not None:
        env.resample_hidden(start.reseed)
    return Game(env, start.until)


class Now(NamedTuple):
    """The running games as numbers, split by the kind of decision. Everything is numpy; games are sorted by number."""

    shops: np.ndarray  # numbers of the games in a shop, in a pack or before a blind
    visit: tuple  # encoding.shop_digits, one row per game in shops
    packs: np.ndarray  # those with Tarots that need targets
    opening: tuple  # the cards dealt there, as the start of a blind
    tries: np.ndarray  # see lookahead.to_aim
    more: np.ndarray  # can more than one card be taken
    owners: np.ndarray  # games with cards that have to be tried one by one (lookahead.to_try), one row per trial
    tried: tuple  # the position each trial leads to
    spots: np.ndarray  # see lookahead.trials
    hands: np.ndarray  # numbers of the games in a blind
    raw: tuple  # encoding.digits, one row per game in hands
    over: dict  # results of the games that just ended and were replaced


def together(parts):
    """Several Now as one, sorted by game."""

    def join(ids, *fields):
        order = np.concatenate([getattr(p, ids) for p in parts]).argsort(kind="stable")
        pick = lambda xs: tuple(map(pick, zip(*xs))) if isinstance(xs[0], tuple) else np.concatenate(xs)[order]
        return [pick(even([getattr(p, f) for p in parts]) if f in ("opening", "tried", "raw") else [getattr(p, f) for p in parts]) for f in (ids, *fields)]

    def even(xs):
        """Give all parts as many places in hand as the widest."""
        w = max(width(cards) for cards, *_ in xs)
        return [(cards, nums, maybe) for (_, nums, _), (cards, maybe) in zip(xs, (reshaped(x[0], x[2], w) for x in xs))]

    return Now(*join("shops", "visit"), *join("packs", "opening", "tries", "more"), *join("owners", "tried", "spots"), *join("hands", "raw"), {i: r for p in parts for i, r in p.over.items()})


WAIT, CROWD = 6, 12  # positions that need separate work are handed over only every few turns, or as soon as this many have gathered


def odd(o):
    """Needs separate work: more than 8 cards in hand, or hidden cards. Only a few percent, so gathering them for a few turns saves much time. The order in which
    games move does not matter."""
    return o["phase"] == "hand" and (len(o["hand"]) > N_HAND or None in o["hand"])


class Squad:
    """Some games in one process. look turns them into numbers, act takes one step in each.
    more: an endless supply of (number, new game) that replaces every game that ends."""

    def __init__(self, games, index=None, more=None):
        self.games, self.done, self.more, self.turn = {}, {}, more, 0
        for i, g in zip(range(len(games)) if index is None else index, games):
            self.add(i, g)

    def add(self, i, g):
        self.games[i], self.done[i] = g, {"stage": 3 * (g.obs["ante"] - 1) if g.obs else 0, "stopped": False}  # Antes before the start count as beaten

    def look(self):
        """None when all games are over."""
        over = {}
        if self.more:
            for i in [i for i, g in self.games.items() if not g.obs]:
                over[i] = self.result(i)
                del self.games[i], self.done[i]
                self.add(*next(self.more))
        live = sorted(((i, g) for i, g in self.games.items() if g.obs), key=lambda x: x[0])
        self.shops, self.slots, self.hands = [], [], []
        if not live:
            return None
        usual = [(i, g) for i, g in live if not odd(g.obs)]
        if self.turn % WAIT and usual and len(live) - len(usual) < CROWD:
            live = usual
        self.turn += 1
        self.shops, self.hands = ([(i, g) for i, g in live if (g.obs["phase"] == "hand") == at] for at in (False, True))
        self.slots = [options(g.obs, g.env) for _, g in self.shops]
        packs = [(i, g.obs, x) for i, g in self.shops if (x := to_aim(g.obs))]
        tried = [(i, *trials(g.obs)) for i, g in self.shops if to_try(g.obs)]
        ids = lambda some: np.array([i for i, *_ in some], int)
        return Now(
            ids(self.shops), shop_digits([g.obs for _, g in self.shops], self.slots),
            ids(packs), digits([dealt(o) for _, o, _ in packs]), np.array([x for *_, x in packs], int).reshape(-1, len(LOOKED), 3), np.array([o["pack_choices"] > 1 for _, o, _ in packs], bool),
            np.array([i for i, spots, _ in tried for _ in spots], int), digits([o for *_, after in tried for o in after]), np.array([x for _, spots, _ in tried for x in spots], float).reshape(-1, 3),
            ids(self.hands), digits([g.obs for _, g in self.hands]), over,
        )  # fmt: skip

    def act(self, shops, hands):
        """shops: for each shop the option taken and its targets (place in AIMS, -1 for none); hands: for each blind (kind, sub), see Game.play."""
        for (i, g), row, (a, target) in zip(self.shops, self.slots, shops, strict=True):
            if g.until and g.obs["ante"] > g.until:  # practice ends here: this shop is only looked at to see what the position is worth
                g.obs, self.done[i]["stopped"] = None, True
            else:
                g.shop((*row[a][:2], AIMS[target]) if target >= 0 else row[a])
        for (i, g), (kind, sub) in zip(self.hands, hands, strict=True):
            before = g.obs
            self.done[i]["stage"] = progress(before, g.play(kind, sub))  # counted anew each time, because Hieroglyph goes back an Ante

    def result(self, i):
        """stage: blinds beaten, 24 is a win; stopped: ended by until; count: what was done how often."""
        return {**self.done[i], "count": Counter(self.games[i].count)}

    def results(self):
        return {i: self.result(i) for i in self.games}


def _work(pipe, k, n, launch):
    """Process k of n: receives new games or one step each and sends back the new positions."""
    squad, more = None, ((i, begin(launch(i))) for i in itertools.count(k, n))
    while (job := pipe.recv()) is not None:
        try:
            if job == "results":
                pipe.send(squad.results())
                continue
            if job == "logs":
                pipe.send({i: g.log for i, g in squad.games.items()})
                continue
            if job[0] == "start":
                squad = Squad([begin(x) for x in job[2]], job[1])
            elif job[0] == "flow":
                index, games = zip(*itertools.islice(more, job[1]))
                squad = Squad(games, index, more)
            else:
                squad.act(*job[1:])
            pipe.send(squad.look())
        except Exception:
            pipe.send(traceback.format_exc())


class Crew:
    """The same as Squad with n processes. start plays a batch of games to the end; flow keeps `size` games running, the i-th begins with launch(i)."""

    def __init__(self, n=8, launch=None):
        fork = multiprocessing.get_context("fork")
        gc.collect(), gc.freeze()  # so that the processes do not copy shared memory when they clean up
        self.pipes, self.now, self.over = [], None, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # about forks and threads; these processes use Python and numpy only
            for k in range(n):
                mine, theirs = fork.Pipe()
                fork.Process(target=_work, args=(theirs, k, n, launch), daemon=True).start()
                self.pipes.append(mine)

    def start(self, starts):
        for k, pipe in enumerate(self.pipes):
            pipe.send(("start", range(k, len(starts), len(self.pipes)), starts[k :: len(self.pipes)]))
        self.now, self.over = None, {}
        return self

    def flow(self, size):
        for k, pipe in enumerate(self.pipes):
            pipe.send(("flow", len(range(k, size, len(self.pipes)))))
        return self

    def _hear(self):
        heard = [pipe.recv() for pipe in self.pipes]
        if wrong := [x for x in heard if isinstance(x, str)]:
            raise RuntimeError(f"error in a game process:\n{wrong[0]}")
        return heard

    def look(self):
        """Without a step in between, this is still the same position."""
        if self.now is None and (parts := [x for x in self._hear() if x is not None]):
            self.now = together(parts)
            self.over |= self.now.over
        return self.now

    def act(self, shops, hands):
        turn = lambda ids, k, xs: [x for i, x in zip(ids.tolist(), xs, strict=True) if i % len(self.pipes) == k]
        for k, pipe in enumerate(self.pipes):
            pipe.send(("act", turn(self.now.shops, k, shops), turn(self.now.hands, k, hands)))
        self.now = None

    def _ask(self, what):
        for pipe in self.pipes:
            pipe.send(what)
        return {i: r for part in self._hear() for i, r in part.items()}

    def results(self):
        return self._ask("results")

    def logs(self):
        """Every action of each game so far."""
        return self._ask("logs")

    def close(self):
        for pipe in self.pipes:
            pipe.send(None)


_AIMED_GHOST = slice(ITEM["ghost"].start, ITEM["ghost"].start + len(CHOSEN))


@torch.no_grad()
def priced(net, now, heat=0.0):
    """The shop positions as input for the network, and the targets of each option (places in AIMS, -1 for none). Everything that has to be looked at one step
    ahead is: consumables in open packs, and playing cards that could join the deck."""
    x = Stop(*(torch.from_numpy(f).to(DEVICE) for f in now.visit))
    target = torch.full((len(now.shops), N_CHOICES), -1, device=DEVICE)
    if len(now.packs):
        at = torch.from_numpy(np.searchsorted(now.shops, now.packs)).to(DEVICE)[:, None], torch.tensor(LOOKED, device=DEVICE)
        target[at], gain, can = scout(net, upload(*now.opening), now.tries, now.more, heat)
        x.item[(*at, ITEM["gain"].start)] = (gain.double() * 10).float()
        x.valid[at] &= can
    if len(now.owners):
        games, owner = np.unique(now.owners, return_inverse=True)
        aims, gain = choose(net, upload(*now.tried), owner, now.spots, len(games), heat)
        row, place, on = torch.from_numpy(np.searchsorted(now.shops, games)).to(DEVICE), now.spots[:, 0].astype(int), np.zeros(aims.shape, bool)
        on[owner[place >= 0], place[place >= 0]] = True  # only what was tried: an Arcana Pack can hold Tarots and Spectral cards
        on, aims, gain = torch.from_numpy(on).to(DEVICE), torch.from_numpy(aims).to(DEVICE), torch.from_numpy((gain * 10).astype(np.float32)).to(DEVICE)
        item = x.item[row, :N_TRY]
        cards = item[..., ITEM["card"].start] > 0
        target[row, :N_TRY] = torch.where(on, aims, target[row, :N_TRY])
        for name, which in (("gain", on & ~cards), ("price", on & cards)):
            x.item[row, :N_TRY, ITEM[name].start] = torch.where(which, gain, item[..., ITEM[name].start])
        x.valid[row, :N_TRY] &= (item[..., _AIMED_GHOST] == 0).all(-1) | (target[row, :N_TRY] >= 0)
    return x._replace(item=x.item * x.valid[..., None]), target


@torch.no_grad()
def drive(net, squad, buy, fight, heat=0.0, enough=lambda: False):
    """Move the games forward until all are over or enough() says so. buy(Stop, game numbers) returns the option taken in each shop, fight(Packed, game numbers)
    (kind, sub) for each blind."""
    while (now := squad.look()) and not enough():
        shops, hands = [], []
        if len(now.shops):
            x, target = priced(net, now, heat)
            a = buy(x, now.shops)
            shops = list(zip(a.tolist(), target.gather(1, a[:, None])[:, 0].tolist()))
        if len(now.hands):
            raw = upload(*now.raw)
            kind, sub = fight(pack(raw), now.hands)
            hands = list(zip(kind.tolist(), aim(net, raw, kind, sub, heat).tolist()))
        squad.act(shops, hands)


def play_out(net, roots, workers=8, block=4096):
    """Play every opening to the end, always taking the most likely action. Returns the actions of each game and how many blinds it beat, 24 for a win."""
    crew, logs, stage = Crew(workers), [], []
    for i in range(0, len(roots), block):
        some = roots[i : i + block]
        crew.start([Start(r) for r in some])
        drive(net, crew, lambda x, _: net(x).logp.argmax(1), lambda x, _: decide(x, net).greedy())
        done, moves = crew.results(), crew.logs()
        logs += [moves[j] for j in range(len(some))]
        stage += [done[j]["stage"] for j in range(len(some))]
    crew.close()
    return logs, np.array(stage)
