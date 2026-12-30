"""Starting decks for training: the standard deck, changed at random in some direction.

A player seldom gets to positions such as "nearly one suit" or "several Blue Seals" by itself. Its value head has then never seen them and cannot know that they
are worth going for. Some training games therefore start with a changed deck, from hardly changed to extreme. Only the deck, and sometimes the money or a held
Death, is a gift; levels and everything else have to be earned from Ante 1 as usual."""

import numpy as np
from balatro_jokerless import EDITIONS, SEALS, SUITS

PLAIN = [(s, r, None, None, None) for s in SUITS for r in range(2, 15)]  # suit, rank, enhancement, edition, seal
FIELDS = ("suit", "rank", "enhancement", "edition", "seal")
# what is changed → (cards at most, or dollars for cash; how often it is picked). Small changes are more frequent than large ones
THEMES = {"suit": (26, 3), "blue": (4, 3), "seal": (4, 2), "forge": (8, 3), "trim": (6, 2), "rank": (10, 1), "thin": (14, 1), "cash": (30, 1), "star": (4, 5)}
FORGE = ("m_glass", "m_steel") * 3 + ("m_mult", "m_bonus", "m_lucky", "m_wild", "m_gold")


def random_start(rng):
    """A start for Env with 1 to 3 kinds of change. rng: a numpy generator."""
    deck, extra = list(PLAIN), {}
    pick = lambda xs: xs[rng.integers(len(xs))]

    def change(some, **new):
        for i in some:
            deck[i] = tuple(new[k]() if k in new else x for k, x in zip(FIELDS, deck[i]))

    def group():
        """Cards of one suit, or of 1, 3 or 5 neighbouring ranks."""
        if rng.random() < 0.3:
            suit = pick(SUITS)
            return lambda c: c[0] == suit
        low, wide = rng.integers(2, 15), pick((1, 3, 5))
        return lambda c: low <= c[1] < low + wide

    odds = np.array([share for _, share in THEMES.values()], float)
    for name in rng.choice(list(THEMES), rng.integers(1, 4), replace=False, p=odds / odds.sum()):
        n = int(np.ceil(THEMES[name][0] * rng.random() ** 1.5))
        some = lambda ok=lambda c: True: rng.permutation([i for i, c in enumerate(deck) if ok(c)])[:n]
        if name in ("blue", "seal", "forge", "trim") and rng.random() < 0.7:  # all on one group, so that the value head can compare where they do most good
            some = lambda one=group(): rng.permutation([i for i, c in enumerate(deck) if one(c)])[:n]
        if name == "suit":
            suit = pick(SUITS)
            change(some(lambda c: c[0] != suit), suit=lambda: suit)
        elif name == "rank":
            rank = int(rng.integers(2, 15))
            change(some(lambda c: c[1] != rank), rank=lambda: rank)
        elif name == "blue":
            change(some(), seal=lambda: "Blue")
        elif name == "seal":
            change(some(), seal=lambda: pick(("Gold", "Red", "Purple")))
        elif name == "forge":
            change(some(), enhancement=lambda: pick(FORGE))
        elif name == "trim":
            change(some(), edition=lambda: pick(EDITIONS))
        elif name == "star":  # one card with two or three upgrades, and n - 1 copies of it
            first, *others = some()
            new = {"enhancement": pick(FORGE), "edition": pick(EDITIONS), "seal": pick(SEALS)}
            for skip in rng.permutation(list(new))[: rng.integers(0, 2)]:
                del new[skip]
            change([first], **{k: lambda v=v: v for k, v in new.items()})
            for i in others:
                deck[i] = deck[first]
        elif name == "thin":  # remove cards that are not of the most frequent suit
            most = max(SUITS, key=lambda s: sum(c[0] == s for c in deck))
            gone = set(some(lambda c: c[0] != most).tolist())
            deck = [c for i, c in enumerate(deck) if i not in gone]
        else:
            extra["dollars"] = 4 + n
    if any(c[4] == "Blue" or sum(x is not None for x in c[2:]) > 1 for c in deck) and rng.random() < 0.5:  # a card worth copying
        extra["consumables"] = ["c_death"] * int(rng.integers(1, 3))
    return {"deck": deck, **extra}
