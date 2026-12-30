"""What the networks need to know about the rules, read from tables/: cards, hand types, Bosses, consumables, packs, vouchers, tags."""

import itertools
import json

import numpy as np
from balatro_jokerless import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS

from . import ROOT


def table(name):
    return json.loads((ROOT / "tables" / f"{name}.json").read_text())


# ---------------------------------------------------------------- cards

# A card as observe() gives it, (suit, rank, enhancement, edition, seal, played this Ante, debuffed) → its code. Hidden cards and empty places have codes of their own
FIELDS = (SUITS, range(2, 15), (None, *ENHANCEMENTS), (None, *EDITIONS), (None, *SEALS), (False, True), (False, True))
CODE = {card: i for i, card in enumerate(itertools.product(*FIELDS))}
HIDDEN, PAD = len(CODE), len(CODE) + 1
PER_SUIT = HIDDEN // len(SUITS)
CHIPS = [next(c["chips"] for c in table("cards") if c["rank"] == r) for r in range(2, 15)]

# ---------------------------------------------------------------- hand types and Bosses

H = {h: i for i, h in enumerate(HANDS)}
N_LEVELS = len(HANDS)
SLOTS = {"Small": 0, "Big": 1, "Boss": 2}

_banned = set(table("challenge")["banned_keys"])
BOSS_ANTE = {b["key"]: b["boss"]["min"] for b in table("blinds") if "boss" in b and b["key"] not in _banned}  # the first Ante a Boss can show up in
_suit = {b["key"]: SUITS.index(b["debuff"]["suit"]) for b in table("blinds") if "suit" in b.get("debuff", {})}
_FIRST = ["bl_hook", "bl_manacle", "bl_psychic", "bl_pillar", "suit"]  # trained networks depend on this order
BOSS_KINDS = _FIRST + [k for k in BOSS_ANTE if k not in _FIRST and k not in _suit]  # the four Bosses that debuff a suit are one kind
BOSS = {k: (BOSS_KINDS.index("suit"), _suit[k]) if k in _suit else (BOSS_KINDS.index(k), -1) for k in BOSS_ANTE}  # → (kind, debuffed suit or -1)
REROLL_BOSS = 10  # price, a constant in engine/src/game.rs

# ---------------------------------------------------------------- consumables

_config = {t["key"]: t["config"] for t in table("tarots")}
TAROTS = list(_config)
T = {t: i for i, t in enumerate(TAROTS)}


def _effect(key):
    """(what it does, detail, fewest cards, most cards)."""
    c = _config[key]
    most, least = c.get("max_highlighted", 0), c.get("min_highlighted", 1)
    if "suit_conv" in c:
        return "suit", SUITS.index(c["suit_conv"]), least, most
    if c.get("remove_card"):
        return "destroy", None, least, most
    if (way := c.get("mod_conv")) in ENHANCEMENTS:
        return "enhance", ENHANCEMENTS.index(way), least, most
    return ({"up_rank": "strength", "card": "death"}[way], None, least, most) if way else ("free", None, 0, 0)


EFFECT = {t: _effect(t) for t in TAROTS}
AIMED = [t for t in TAROTS if EFFECT[t][3]]  # needs target cards
USELESS = ("c_wheel_of_fortune", "c_temperance", "c_judgement")  # these work on Jokers only

PLANET_HAND = {p["key"]: p["config"]["hand_type"] for p in table("planets")}
PLANETS = list(PLANET_HAND)
KEYS = [*TAROTS, *PLANETS]  # everything a consumable slot can hold

_config = {t["key"]: t["config"] for t in table("spectrals")}
SEAL = {k: c["extra"] for k, c in _config.items() if c.get("extra") in SEALS}  # Spectral card → the seal it adds
CHOSEN = [*SEAL, "c_aura", "c_cryptid"]  # needs one target card
GHOSTS = [*CHOSEN, "c_sigil", "c_ouija", "c_immolate", "c_familiar", "c_grim", "c_incantation"]  # all that work without Jokers
GROW = {"c_cryptid": 2, "c_familiar": 2, "c_grim": 1, "c_incantation": 3}  # how many cards the deck grows by
AURA = dict(zip(EDITIONS, (0.5, 0.35, 0.15)))  # chance of each edition: poll_edition in common_events.lua, guaranteed and without negative
assert list(AURA) == ["foil", "holo", "polychrome"]

# ---------------------------------------------------------------- shop

PACKS = {kind: {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == kind} for kind in ("Celestial", "Arcana", "Standard", "Spectral")}  # → (cards, how many to take)
TICKETS = [v["key"] for v in table("vouchers")]
OBSERVATORY, STAR_POWER = "v_observatory", next(v["config"]["extra"] for v in table("vouchers") if v["key"] == "v_observatory")  # each Planet card held multiplies the mult of its hand type
BIGGER = ("v_paint_brush", "v_palette")  # hand size +1
POINTLESS = ("v_blank", "v_antimatter", *USELESS)  # buying or using these changes nothing in this challenge
TAGS = [t["key"] for t in table("tags")]
JUGGLE = next(t["config"]["h_size"] for t in table("tags") if t["key"] == "tag_juggle")


def one_of(i, n):
    """n numbers, 1 at place i and 0 elsewhere. -1 gives all zeros."""
    return tuple(float(i == j) for j in range(n))


def layout(*parts):
    """Columns of a row of numbers: (name, how many), … → ({name: slice}, total)."""
    out, at = {}, 0
    for name, n in parts:
        out[name], at = slice(at, at + n), at + n
    return out, at


_SUIT, _RANK, _ENH, _ED, _SEAL, *_ = np.unravel_index(np.arange(HIDDEN), [len(f) for f in FIELDS])
_PLAIN = _ENH != 1 + ENHANCEMENTS.index("m_stone")  # Stone Cards have no suit and no rank


def decks(obs):
    """What each player's whole deck is made of, one row per position: cards per suit, rank, enhancement, then edition and seal, and the total. The player may always look this up."""
    flat = [[CODE[c] for zone in ("hand", "unseen", "discard") for c in o[zone] if c] for o in obs]
    sizes = np.array([len(x) for x in flat], int)
    code, row = np.fromiter(itertools.chain.from_iterable(flat), int, sizes.sum()), np.repeat(np.arange(len(obs)), sizes)
    count = lambda which, on, n: np.bincount(row[on] * n + which[on], minlength=len(obs) * n).reshape(-1, n)
    plain, marks = _PLAIN[code], [count(x[code] - 1, x[code] > 0, n) for x, n in ((_ENH, len(ENHANCEMENTS)), (_ED, len(EDITIONS)), (_SEAL, len(SEALS)))]
    return count(_SUIT[code], plain, len(SUITS)), count(_RANK[code], plain, 13), marks[0], np.concatenate(marks[1:], 1), sizes


def by_count(suits):
    """Place of each suit when sorted by number of cards, most first."""
    return [sum(n > m or (n == m and i < k) for i, n in enumerate(suits)) for k, m in enumerate(suits)]
