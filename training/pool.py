"""Practice games that start in the middle: positions taken from games that were saved.

    python -m training.pool NAME RUN [RUN …]    # from the exam games of these runs, about 20 seconds for 10,000 games. rounds.py does this by itself if NAME is missing

A position is stored as "opening + actions so far" and takes a few milliseconds to replay; what the player has not seen is then redrawn. Every game gives two
positions per Ante: its first shop, and the moment before the Boss.

Kinds of practice, as used by learn.Train.drill:
door   starts right before a Boss and stops after it. Trains handling: which hand first, what to discard, when to use a Tarot.
ante   starts in the first shop of an Ante and stops after its Boss. Trains preparation: the Boss is known from the start of the Ante.
blue   the first shop of an Ante, with a Blue Seal added to 1 to 4 cards; plays to the end. By itself a player seldom has a Blue Seal in hand.
scope  the first shop of an Ante, with Telescope and Observatory owned and Planet cards of the main hand held; plays to the end. An Observatory is on offer in
       only 4% of games.

In door and ante the Boss is replaced, so that hard ones are met more often. When they stop, nothing is won or lost yet; the value of the next shop counts as the
result, so spending every Tarot just to beat this Boss does not pay."""

import multiprocessing
import pickle
import sys
import zlib

import numpy as np
from balatro_jokerless import Env

from . import DATA
from .crew import Start
from .tables import BOSS_ANTE, OBSERVATORY, PLANET_HAND

# How often each Boss is met, relative to the others. ante: the square root of how many percentage points of wins it costs compared with a Boss without a
# restriction. door: how much can still be gained by playing it differently. Both were measured with an earlier version
HARD = {
    "bl_final_vessel": 1.7, "bl_flint": 1.45, "bl_water": 1.0, "bl_wall": 0.95, "bl_eye": 0.8, "bl_hook": 0.7, "bl_serpent": 0.7, "bl_manacle": 0.65,
    "bl_mouth": 0.65, "bl_needle": 0.6, "bl_arm": 0.6, "bl_fish": 0.6,
}  # fmt: skip
DOOR = {
    "bl_flint": 2.0, "bl_eye": 2.0, "bl_final_vessel": 1.2, "bl_water": 1.2, "bl_serpent": 1.2, "bl_manacle": 0.6, "bl_mouth": 0.6, "bl_wall": 0.6,
    "bl_hook": 0.5, "bl_arm": 0.5, "bl_needle": 0.4, "bl_fish": 0.4,
}  # fmt: skip
OTHER = 0.15
FINAL = [b for b in BOSS_ANTE if "final" in b]  # these show up in Ante 8 only


def path(name):
    return DATA / "pool" / f"{name}.pkl"


def spots(job):
    """The positions of one game: (game, number of actions before it, Ante, is it the moment before a Boss). Ante 1 begins without a shop."""
    game, root, log = job
    env, out, seen = Env(root), [], set()
    for step, action in enumerate(log):
        o = env.observe()
        door = action == ("play_blind",) and o["next_blind"] == "Boss"
        if (key := (o["ante"], door)) not in seen and (door or o["phase"] == "shop" and o["next_blind"] == "Small" and o["ante"] > 1):
            seen.add(key)
            out.append((game, step, o["ante"], int(door)))
        env.step(action)
    return out


def build(name, games, workers=16):
    """games: [(opening, actions)]."""
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        found = np.array([x for part in pool.imap(spots, [(i, *g) for i, g in enumerate(games)], chunksize=64) for x in part])
    path(name).parent.mkdir(parents=True, exist_ok=True)
    path(name).write_bytes(pickle.dumps({"roots": [r for r, _ in games], "logs": [zlib.compress(pickle.dumps(log), 1) for _, log in games], "spots": found}))
    count = lambda door: [int(((found[:, 2] == a) & (found[:, 3] == door)).sum()) for a in range(1, 9)]
    print(f"{name}: {len(games):,} games; first shops of Antes 1 to 8: {count(0)}; before their Bosses: {count(1)}")


def _as_start(o, **new):
    """A position as a start for Env: from the Small Blind of this Ante with the same deck, levels, money, vouchers and consumables, apart from what new says."""
    deck = [c[:5] for zone in ("hand", "unseen", "discard") for c in o[zone] if c]
    return {"deck": deck, "levels": dict(o["levels"]), "dollars": o["dollars"], "vouchers": list(o["vouchers"]), "consumables": [k for k, _ in o["consumables"]], "ante": o["ante"]} | new


def blue_start(o, rng):
    """1 to 4 more Blue Seals, and in 3 of 10 cases a Death to copy one, if there is room."""
    start = _as_start(o)
    deck, held = start["deck"], start["consumables"]
    for i in rng.permutation([i for i, c in enumerate(deck) if c[4] is None])[: 1 + rng.binomial(3, 0.5)].tolist():
        deck[i] = (*deck[i][:4], "Blue")
    held += ["c_death"] * int(rng.random() < 0.3 and len(held) < o["consumable_slots"])
    return start


def scope_start(o, rng):
    """Telescope and Observatory, and any number of slots filled with the Planet card of the highest hand type."""
    start = _as_start(o)
    main, most = max(o["levels"], key=lambda h: (o["levels"][h], o["times_played"][h])), o["consumable_slots"]
    held = [next(k for k, h in PLANET_HAND.items() if h == main)] * int(rng.integers(most + 1)) + start["consumables"]
    return start | {"vouchers": list(dict.fromkeys([*start["vouchers"], "v_telescope", OBSERVATORY])), "consumables": held[:most]}


MADE = {"blue": blue_start, "scope": scope_start}
SHORT = {"door": DOOR, "ante": HARD}  # these stop after the Boss


class Pool:
    def __init__(self, name):
        x = pickle.loads(path(name).read_bytes())
        self.roots, self.logs, self.spots = x["roots"], x["logs"], x["spots"]
        ante, door = self.spots[:, 2], self.spots[:, 3] == 1
        rows = {at: {a: np.flatnonzero((door == at) & (ante == a)) for a in range(2, 9)} for at in (False, True)}
        self.rows = {at: {a: r for a, r in by.items() if len(r) >= 20} for at, by in rows.items()}

    def start(self, kind, rng, reseed) -> Start:
        """A practice game of this kind. The same rng gives the same game."""
        ready, boss = self.rows[kind == "door"], ""
        antes = [a for a in ready if a < (6 if kind == "blue" else 8)]  # Blue Seals need time to pay off
        if kind in SHORT:  # first the Boss, then an Ante it can show up in
            meets = {b: [a for a in ([8] if b in FINAL else range(max(2, BOSS_ANTE[b]), 8)) if a in ready] for b in BOSS_ANTE}
            names = [b for b in meets if meets[b]]
            odds = np.array([SHORT[kind].get(b, OTHER) for b in names])
            boss = names[rng.choice(len(names), p=odds / odds.sum())]
            antes = meets[boss]
        ante = int(antes[rng.integers(len(antes))])
        game, step = self.spots[ready[ante][rng.integers(len(ready[ante]))]][:2].tolist()
        root, actions = int(self.roots[game]), pickle.loads(zlib.decompress(self.logs[game]))[:step]
        if kind in SHORT:
            return Start(root, None, tuple(actions), reseed, boss, ante)
        env = Env(root)
        for action in actions:
            env.step(action)
        return Start(reseed, MADE[kind](env.observe(), rng))


if __name__ == "__main__":
    from .rounds import games_of

    build(sys.argv[1], [g for run in sys.argv[2:] for g in games_of(run)])
