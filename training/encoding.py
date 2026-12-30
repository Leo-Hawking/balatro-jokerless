"""Positions as numbers: what a blind, a shop or an open pack looks like to the network.

Everything comes from observe(), and every value of the rules from tables/. The first half runs on the CPU, also in the game processes. The second half
runs on the graphics card and works out, for each of the possible plays and discards, what it scores now and what it leaves a chance for.

Trained networks depend on the order of the columns. Columns were added over time, so related ones are not always next to each other."""

import math
from functools import cache
from typing import NamedTuple

import numpy as np
import torch
from balatro_jokerless import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS
from torch import Tensor
from torch.nn.functional import one_hot
from torch.utils._pytree import tree_map

from .tables import (
    AIMED, BOSS, BOSS_KINDS, CHIPS, CODE, EFFECT, FIELDS, GHOSTS, H, HIDDEN, KEYS, N_LEVELS, OBSERVATORY, PACKS, PAD, PER_SUIT, PLANET_HAND, REROLL_BOSS,
    SLOTS, STAR_POWER, T, TAGS, TAROTS, TICKETS, USELESS, by_count, decks, layout, one_of, table,
)  # fmt: skip

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def const(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=DEVICE)


N_HAND, WIDE = 8, 16  # cards in hand: usually at most 8, never more than 16
N_DECK = 90  # largest deck
N_GUESS = 12  # how many guesses observe() gives for hidden cards, VERSIONS in engine/src/observe.rs
N_HOLD, SLOT_F = 3, 6  # most consumable slots (3 with Crystal Ball), and numbers per slot

# ---------------------------------------------------------------- the whole situation, the same in blinds, shops and packs

GLOB, GLOB_F = layout(
    ("levels", N_LEVELS), ("times", N_LEVELS),  # level and times played of each hand type
    ("next", 3), ("ante", 8), ("boss", len(BOSS_KINDS)), ("money", 6), ("targets", 3),
    ("held", len(TAROTS)), ("room", 1), ("last", len(KEYS)),  # consumables held, empty slots, the one used last
    ("suits", 4), ("ranks", 13), ("marks", len(ENHANCEMENTS)), ("size", 1), ("scale", 1), ("trims", len(EDITIONS) + len(SEALS)),  # the whole deck
    ("named", 4),  # where the suit debuffed by the Boss ranks in the deck
    ("owned", len(TICKETS)), ("tags", len(TAGS)), ("limits", 4), ("door", 1), ("rerolled", 1), ("ante0", 1), ("ante8", 1),
    ("unused", 3),  # always 0; an experiment that is gone, kept because trained networks have these columns
    ("offers", 2 * (len(TAGS) + len(HANDS))),  # what skipping the Small and the Big Blind would give
)  # fmt: skip
AWAY = GLOB["money"].start + 4  # not in the shop: a pack is open, or a blind is being chosen
_FLUSH = next(h for h in table("hands") if h["key"] == "Flush")


def _offers(o):
    """The Tags for skipping the Small and the Big Blind of this Ante, 0 once they are over. An Orbital Tag also says which hand type it upgrades,
    which the game settles at the first blind choice of the Ante."""
    open_ = [i >= SLOTS[o["next_blind"]] for i in range(2)]
    tags = [one_of(TAGS.index(t) if on else -1, len(TAGS)) for t, on in zip(o["skip_tags"], open_)]
    return *tags[0], *tags[1], *(x for h, t, on in zip(o["orbital"], o["skip_tags"], open_) for x in one_of(H[h] if on and h and t == "tag_orbital" else -1, len(HANDS)))


def outlook(o, suits, ranks, marks, trims, size):
    """The GLOB_F numbers of a position. The last five arguments are its row of tables.decks."""
    money, up = o["dollars"], [level - 1 for level in o["levels"].values()]
    f = up[H["Flush"]]
    flush = (_FLUSH["s_chips"] + _FLUSH["l_chips"] * f + 40) * (_FLUSH["s_mult"] + _FLUSH["l_mult"] * f)  # rough score of one flush
    held, (boss, boss_suit), last = [k for k, _ in o["consumables"]], BOSS[o["blinds"][2]], o["last_used"]
    return [
        *(u / 3 for u in up), *(min(n / 10, 2) for n in o["times_played"].values()),
        *one_of(SLOTS[o["next_blind"]], 3), *one_of(min(max(o["ante"], 1), 8) - 1, 8), *one_of(boss, len(BOSS_KINDS)),
        money / 25, min(max(money, 0) // 5, 5) / 5, money % 5 / 5, o["reroll_cost"] / 10, float(o["phase"] != "shop"), o["pack_choices"] / 2,
        *(math.log1p(t / flush) / 3 for t in o["targets"]),
        *map(held.count, TAROTS), (o["consumable_slots"] - len(held)) / 2, *one_of(KEYS.index(last) if last in KEYS else -1, len(KEYS)),
        *(s / 13 - 1 for s in sorted(suits, reverse=True)), *(r / 4 - 1 for r in ranks), *(m / 4 for m in marks), size / 52 - 1,
        math.log2(o["score_scale"]) / 4, *(x / 4 for x in trims), *one_of(by_count(suits)[boss_suit] if boss_suit >= 0 else -1, 4),
        *(float(v in o["vouchers"]) for v in TICKETS), *(sum(k == t for k, _ in o["tags"]) for t in TAGS),
        o["round_hands"] / 4 - 1, o["round_discards"] / 3 - 1, o["hand_size"] / 8 - 1, o["consumable_slots"] / 2 - 1,
        float(o["phase"] == "blind_select"), float(o["boss_rerolled"]), float(o["ante"] < 1), o["ante"] / 8, 0, 0, 0, *_offers(o),
    ]  # fmt: skip


def slot_facts(o, suits):
    """What each consumable slot holds, N_HOLD × SLOT_F numbers: which card (place in KEYS + 1, 0 is empty) and what it sells for; for a Tarot that changes
    suits, the share of that suit in the deck, whether the Boss debuffs it, and its place by count; whether a card without targets can be used now."""
    out, place, boss_suit = [0.0] * (N_HOLD * SLOT_F), by_count(suits), BOSS[o["blinds"][2]][1]
    if len(o["consumables"]) > N_HOLD:
        raise NotImplementedError(f"{len(o['consumables'])} consumables held, at most {N_HOLD} can be shown to the network")
    for i, (key, price) in enumerate(o["consumables"]):
        what, suit = EFFECT[key][:2] if key in T else ("planet", None)
        turns = what == "suit"
        free = key not in AIMED and key not in USELESS and not (key == "c_fool" and o["last_used"] in (None, "c_fool"))
        out[i * SLOT_F : (i + 1) * SLOT_F] = (
            KEYS.index(key) + 1, price, suits[suit] / 13 - 1 if turns else 0, float(turns and suit == boss_suit), place[suit] if turns else -1, float(free),
        )  # fmt: skip
    return out


# ---------------------------------------------------------------- shops, packs and blind choices

# Shop: buy and use at once ×4, packs ×2, reroll, leave; buy and keep ×4; use a held card ×2, sell one ×2, use and sell for the third slot; vouchers ×2.
# Pack: its cards ×5, take nothing. Blind choice: play, skip, reroll the Boss. Held cards keep their places in all of them
N_SHELF, N_PACKS, N_PICKS = 4, 2, 5
BUY_AT, USE_AT, SELL_AT, TICKET_AT = (8, 9, 10, 11), (12, 13, 16), (14, 15, 17), (18, 19)
N_CHOICES = 20
KINDS = {"buy_and_use": 0, "open_pack": 1, "reroll": 2, "leave_shop": 3, "pick": 4}
MORE_KINDS = {"buy_card": 0, "use": 1, "sell": 2, "skip_pack": 3}
LAST_KINDS = {"buy_voucher": 0, "play_blind": 1, "skip_blind": 2, "reroll_boss": 3}
LOOKED = (*range(N_PICKS), *USE_AT)  # what may need target cards while a pack is open: its cards, then the held ones

ITEM, ITEM_F = layout(
    ("kind", len(KINDS)), ("planet", N_LEVELS), ("unused", 1),
    ("money", 4),  # level of that hand type, price, money left, interest left
    ("pack", 2),  # cards in the pack, how many to take
    ("fresh", 1), ("more", len(MORE_KINDS)), ("tarot", len(TAROTS)), ("arcana", 1), ("turns", 1),
    ("suit", 2), ("gain", 1),  # share of the suit it changes cards to and whether the Boss debuffs it; how much the look-ahead says a consumable is worth
    ("standard", 1), ("card", 1), ("rank", 13), ("enhancement", len(ENHANCEMENTS)), ("edition", len(EDITIONS)), ("seal", len(SEALS)),
    ("match", 6),  # a playing card: place of its suit in the deck, how many of its suit and of its rank there are
    ("aim", 4),  # place of the suit a Tarot changes cards to
    ("spectral", 1), ("ghost", len(GHOSTS)), ("price", 1),  # price: how much the look-ahead says a playing card is worth
    ("last", len(LAST_KINDS)), ("ticket", len(TICKETS)), ("tag", len(TAGS)),
)  # fmt: skip


@cache
def _fixed(kind, key):
    """The columns of an option that depend only on what is done to what. key: a consumable, pack, voucher or Tag, a playing card (tuple), or None."""
    tarot, hand, card = T.get(key, -1), PLANET_HAND.get(key), key if isinstance(key, tuple) else None
    size = next((pack[key] for pack in PACKS.values() if key in pack), (0, 0))
    _, rank, enhancement, edition, seal = card[:5] if card else (None,) * 5
    which = lambda names, x: one_of(names.index(x) if x else -1, len(names))
    more = tarot >= 0 or card is not None or kind in MORE_KINDS or kind in LAST_KINDS or key in GHOSTS or any(key in PACKS[k] for k in ("Arcana", "Standard", "Spectral"))
    return np.array([
        *one_of(KINDS.get(kind, -1), len(KINDS)), *one_of(H.get(hand, -1), N_LEVELS), 0, 0, 0, 0, 0, size[0] / 5, size[1] / 2,
        float(more), *one_of(MORE_KINDS.get(kind, -1), len(MORE_KINDS)), *one_of(tarot, len(TAROTS)),
        float(key in PACKS["Arcana"]), float(tarot >= 0 and EFFECT[key][0] == "suit"), 0, 0, 0,
        float(key in PACKS["Standard"]), float(card is not None), *one_of(rank - 2 if card and enhancement != "m_stone" else -1, 13),
        *which(ENHANCEMENTS, enhancement), *which(EDITIONS, edition), *which(SEALS, seal), *(0,) * 10,
        float(key in PACKS["Spectral"]), *one_of(GHOSTS.index(key) if key in GHOSTS else -1, len(GHOSTS)), 0,
        *one_of(LAST_KINDS.get(kind, -1), len(LAST_KINDS)), *which(TICKETS, key if kind == "buy_voucher" else None), *which(TAGS, key if kind == "skip_blind" else None),
    ], np.float32)  # fmt: skip


def item_of(o, action):
    """What an action is about, and its price: a card, pack, voucher or Tag; (None, 0) if nothing."""
    kind = action[0]
    if kind == "pick":
        return o["pack"][action[1]], 0
    if kind == "skip_blind":
        return o["skip_tags"][SLOTS[o["next_blind"]]], 0
    zone = {"buy_and_use": "shop", "buy_card": "shop", "open_pack": "shop_packs", "buy_voucher": "shop_vouchers", "use": "consumables", "sell": "consumables"}.get(kind)
    if not zone:
        return None, {"reroll": o["reroll_cost"], "reroll_boss": REROLL_BOSS}.get(kind, 0)
    key, price = o[zone][action[1]]
    return key, {"use": 0, "sell": -price}.get(kind, price)


def shop_digits(obs, slots):
    """Shop, pack and blind-choice positions as five arrays, see network.Stop. slots gives the options of each position, see game.options."""
    glob = np.zeros((len(obs), GLOB_F), np.float32)
    item = np.zeros((len(obs), N_CHOICES, ITEM_F), np.float32)
    valid = np.array([[a is not None for a in row] for row in slots], bool).reshape(-1, N_CHOICES)
    cards = np.full((len(obs), N_DECK), PAD, np.int32)
    held = np.zeros((len(obs), N_HOLD * SLOT_F + 1), np.float32)
    for j, (o, row, suits, ranks, *rest) in enumerate(zip(obs, slots, *(x.tolist() for x in decks(obs)))):
        money, up, boss_suit, place = o["dollars"], [level - 1 for level in o["levels"].values()], BOSS[o["blinds"][2]][1], by_count(suits)
        whole = [CODE[c] for zone in ("hand", "unseen", "discard") for c in o[zone] if c][:N_DECK]
        cards[j, : len(whole)] = [place[c // PER_SUIT] * PER_SUIT + c % PER_SUIT for c in whole]
        glob[j] = outlook(o, suits, ranks, *rest)
        held[j] = *slot_facts(o, suits), len(o["hand"])  # dealt cards come first in cards
        for k, a in enumerate(row):
            if a is None:
                continue
            key, cost = item_of(o, a)
            cell, left, hand = item[j, k], money - cost, PLANET_HAND.get(key)
            cell[:] = _fixed(a[0], key)
            if key == "tag_orbital":
                cell[ITEM["planet"].start + H[o["orbital"][SLOTS[o["next_blind"]]]]] = 1
            cell[ITEM["money"]] = up[H[hand]] / 3 if hand else 0, cost / 10, left / 25, min(max(left, 0) // 5, 5) / 5
            if key in T and EFFECT[key][0] == "suit":
                suit = EFFECT[key][1]
                cell[ITEM["suit"]], cell[ITEM["aim"]] = (suits[suit] / 13 - 1, suit == boss_suit), one_of(place[suit], 4)
            if isinstance(key, tuple) and key[2] != "m_stone":
                suit = SUITS.index(key[0])
                cell[ITEM["match"]] = *one_of(place[suit], 4), suits[suit] / 13 - 1, ranks[key[1] - 2] / 4 - 1
    return glob, item, valid, cards, held


# ---------------------------------------------------------------- blinds

NUMS = (
    "chips", "target", "hands", "discards", "size", "n_deck", "n_hand", "slot", "boss", "boss_suit", "n_unseen", "gone_hidden", "forced", "ox", "room",
)  # fmt: skip
LEVELS = slice(len(NUMS), len(NUMS) + N_LEVELS)
OPEN = slice(LEVELS.stop, LEVELS.stop + N_LEVELS)  # can this hand type still score; if so, what the mult is multiplied by at the end (Observatory)
HOLD = slice(OPEN.stop, OPEN.stop + N_HOLD * SLOT_F)  # see slot_facts
LAST_USED, OUTLOOK = HOLD.stop, slice(HOLD.stop + 1, None)


class Raw(NamedTuple):
    """Blind positions in short form."""

    cards: Tensor  # n × (hand + N_DECK cards not seen yet + N_DECK discarded), as codes. The hand has 8 places, or more if some hand in this batch needs them
    nums: Tensor  # n × (NUMS, LEVELS, OPEN, HOLD, LAST_USED, OUTLOOK)
    maybe: Tensor | None = None  # n × N_GUESS × places in hand: what the 1st, 2nd … hidden card is in each guess, -1 for none


def digits(obs):
    """Blind positions as the three arrays of Raw."""
    w = N_HAND if max((len(o["hand"]) for o in obs), default=0) <= N_HAND else WIDE
    cards, maybe = np.full((len(obs), w + 2 * N_DECK), PAD, np.int32), np.full((len(obs), N_GUESS, w), -1, np.int32)
    nums = np.empty((len(obs), OUTLOOK.start + GLOB_F), np.float32)
    for j, (o, suits, *rest) in enumerate(zip(obs, *(x.tolist() for x in decks(obs)))):
        hand, unseen, gone, last = o["hand"], o["unseen"], o["discard"], o["last_used"]
        if len(hand) > w or max(len(unseen), len(gone)) > N_DECK:
            raise NotImplementedError(f"{len(hand)} cards in hand and {len(unseen)} not seen: more than the network can be shown")
        cards[j, : len(hand)] = [HIDDEN if c is None else CODE[c] for c in hand]
        if o.get("maybe"):
            maybe[j, :, : len(o["maybe"][0])] = [[CODE[c] for c in v] for v in o["maybe"]]
        cards[j, w : w + len(unseen)] = [CODE[c] for c in unseen]
        cards[j, w + N_DECK : w + N_DECK + len(gone)] = [CODE[c] for c in gone]
        locked, used = o["mouth_hand"], o["eye_used"]
        nums[j] = (
            o["chips"], o["target"], o["hands_left"], o["discards_left"], o["hand_size"], o["deck_count"], len(hand), SLOTS[o["next_blind"]], *BOSS[o["blinds"][2]],
            len(unseen), o["discard_hidden"], sum(1 << i for i in o["forced"]), H[o["most_played"]], o["consumable_slots"] - len(o["consumables"]),
            *o["levels"].values(), *(locked in (None, h) and h not in used for h in HANDS),
            *slot_facts(o, suits), KEYS.index(last) + 1 if last in KEYS else 0, *outlook(o, suits, *rest),
        )  # fmt: skip
        if OBSERVATORY in o["vouchers"]:
            for k, _ in o["consumables"]:
                if k in PLANET_HAND:
                    nums[j, OPEN.start + H[PLANET_HAND[k]]] *= STAR_POWER
    return cards, nums, maybe


def upload(cards, nums, maybe) -> Raw:
    return Raw(torch.from_numpy(cards).to(DEVICE).long(), torch.from_numpy(nums).to(DEVICE), torch.from_numpy(maybe).to(DEVICE))


def encode(obs) -> Raw:
    return upload(*digits(obs))


def num(raw, name):
    return raw.nums[:, NUMS.index(name)]


def rows(x, i):
    """Some rows of a batch, whatever kind of batch it is."""
    return type(x)(*(None if f is None else f[i] for f in x))


# ---------------------------------------------------------------- hands of different sizes


class Grid(NamedTuple):
    """Every way to select 1 to 5 cards from a hand of `width` places, by rising bit mask. The same for plays and discards."""

    width: int
    n: int
    masks: Tensor
    subs: Tensor  # n × width, which cards are selected
    size: Tensor
    five: Tensor  # exactly 5 cards


def _grid(width):
    masks = [m for m in range(1, 1 << width) if m.bit_count() <= 5]
    subs = const([[m >> i & 1 for i in range(width)] for m in masks])
    return Grid(width, len(masks), const(masks, torch.long), subs, subs.sum(1), subs.sum(1) == 5)


GRID = {w: _grid(w) for w in (N_HAND, 10, 12, 14, WIDE)}  # 218, 637, 1,585, 3,472, 6,884 ways
PICKS = GRID[WIDE].masks.tolist()  # way → bit mask. A smaller hand uses the first part of the same list
N_SUB = GRID[N_HAND].n


def width(cards):
    """Places in hand of a batch. cards may be whole rows of Raw.cards or only the hand."""
    return cards.shape[1] - 2 * N_DECK if cards.shape[1] > WIDE else cards.shape[1]


def reshaped(cards, maybe, w):
    """The same positions with w places in hand, numpy or torch. Only empty places are added or removed."""
    now = width(cards)
    if now == w:
        return cards, maybe
    if now > w:
        join = np.concatenate if isinstance(cards, np.ndarray) else torch.cat
        return join([cards[:, :w], cards[:, now:]], 1), None if maybe is None else maybe[:, :, :w]
    more = lambda x, at, fill: np.insert(x, [at] * (w - now), fill, -1) if isinstance(x, np.ndarray) else torch.cat([x[..., :at], x.new_full((*x.shape[:-1], w - now), fill), x[..., at:]], -1)
    return more(cards, now, PAD), None if maybe is None else more(maybe, now, -1)


def by_width(raw):
    """Split by hand size, each part with the smallest grid that fits: [(row numbers, part)]. A batch with 8 places stays whole, with None for the row numbers."""
    if width(raw.cards) == N_HAND:
        return [(None, raw)]
    n, out, low = num(raw, "n_hand"), [], 0
    for w in GRID:
        if len(i := ((n > low) & (n <= w) if low else n <= w).nonzero()[:, 0]):
            some = rows(raw, i)
            cards, maybe = reshaped(some.cards, some.maybe, w)
            out.append((i, Raw(cards, some.nums, maybe)))
        low = w
    return out


# ---------------------------------------------------------------- what each card is worth

RUNS = [[12, 0, 1, 2, 3]] + [list(range(low, low + 5)) for low in range(9)]  # the 10 straights, as places in the list of ranks. An ace also counts as 1
_even = lambda x: (x - np.mean(x)) / np.std(x)
REACH = _even(np.bincount(np.ravel(RUNS)))  # in how many straights each rank fits: 5 for 5 to 10, 2 for 2, K and A
HIGH = _even(CHIPS)
DARK = 4 + 13 + 3 + len(ENHANCEMENTS) + len(EDITIONS) + len(SEALS)  # column of a card's face that says it is hidden


def _card_tables():
    """Numbers for every card, by code. Hidden cards and empty places get those of nothing. Rules: the scoring section of docs/MECHANICS.md."""
    suit, rank, enh, ed, seal, played, dead = np.unravel_index(np.arange(HIDDEN), [len(f) for f in FIELDS])
    enhancements = {e["key"]: e["config"] for e in table("enhancements")}
    editions = {e["key"].removeprefix("e_"): e["config"].get("extra") for e in table("editions")}
    of = lambda key, default: np.array([default] + [enhancements[k].get(key, default) for k in ENHANCEMENTS], float)[enh]
    is_ed = lambda k: ed == 1 + EDITIONS.index(k)
    stone, wild, lucky = (enh == 1 + ENHANCEMENTS.index(k) for k in ("m_stone", "m_wild", "m_lucky"))
    twice = 1 + (seal == 1 + SEALS.index("Red"))
    foil, holo = is_ed("foil") * editions["foil"], is_ed("holo") * editions["holo"]
    poly = np.where(is_ed("polychrome"), editions["polychrome"], 1)

    def scale(chance):
        """A scoring card turns the mult m into a × m + b. chance: how often a Lucky Card adds its mult."""
        a, b = np.ones(HIDDEN), np.zeros(HIDDEN)
        for turn in (1, 2):
            go = ~dead.astype(bool) & (twice >= turn)
            b = np.where(go, ((b + of("mult", 0) * np.where(lucky, chance, 1)) * of("Xmult", 1) + holo) * poly, b)
            a = np.where(go, a * of("Xmult", 1) * poly, a)
        return a, b

    a, b = scale(1 / 5)  # a constant in the original code, see engine/src/score.rs
    order = np.full(HIDDEN, np.inf)
    order[a > 1] = b[a > 1] / (a[a > 1] - 1)  # best order to play cards in: by b / (a - 1), largest first; cards with a = 1 come first of all
    suits = np.eye(4)[suit] * ~stone[:, None]
    ranks = np.eye(13)[rank] * ~stone[:, None]
    chips = ((np.array(CHIPS)[rank] * ~stone) + of("bonus", 0) + foil) * twice * (1 - dead)
    pad = lambda x, fill=0.0: const(np.concatenate([x, np.full((2, *x.shape[1:]), fill)]))
    marks = np.concatenate([np.eye(n + 1)[x][:, 1:] for n, x in ((len(ENHANCEMENTS), enh), (len(EDITIONS), ed), (len(SEALS), seal))], 1)
    sealed = lambda name: (seal == 1 + SEALS.index(name)) * (1 - dead)
    plain = [suits, ranks, np.stack([chips / 11, played, dead], 1), marks]
    # The last two groups say on which rank an enhancement sits. Without them the network cannot learn that glass is worth far more on an 8 than on a 2
    where = [marks * (x[rank] * ~stone)[:, None] for x in (REACH, HIGH)]
    look = pad(np.concatenate([*plain, np.zeros((HIDDEN, 1)), *where], 1))
    look[HIDDEN, DARK] = 1
    return {
        "look": look,  # the face as the network sees it
        "fits": pad(np.where((wild & (dead == 0))[:, None], 1.0, suits)),  # suits it counts as in a flush
        "ranks": pad(ranks), "rank": pad(rank * ~stone).long(), "stone": pad(stone * 1.0), "suit": pad(suit).long(),
        "chips": pad(chips), "times": pad(a, 1), "plus": pad(b), "sure_plus": pad(scale(0)[1]),
        "held": pad(np.where((dead == 0), of("h_x_mult", 1) ** twice, 1.0), 1),  # Steel Cards kept in hand
        "order": pad(np.unique(order, return_inverse=True)[1] * 1.0, 1e9), "dead": pad(dead * 1.0), "played": pad(played * 1.0),
        "blue": pad(sealed("Blue") * 1.0), "purple": pad(sealed("Purple") * 1.0),
        "pay": pad(sealed("Gold") * 3.0), "rent": pad(of("h_dollars", 0) * twice * (1 - dead)),  # $3 per Gold Seal that scores, a constant in engine/src/score.rs; Gold Cards pay when held at the end
    }  # fmt: skip


C = _card_tables()
CARDS = C["look"]
MARKS = slice(4 + 13 + 3, 4 + 13 + 3 + len(ENHANCEMENTS))
GLASS = MARKS.start + ENHANCEMENTS.index("m_glass")
MARK_OF, TRIM_OF = CARDS[:, MARKS], CARDS[:, MARKS.stop : MARKS.stop + len(EDITIONS) + len(SEALS)]  # enhancement; edition and seal

# ---------------------------------------------------------------- what a play scores

_hands = {h["key"]: h for h in table("hands")}
S_CHIPS, L_CHIPS, S_MULT, L_MULT = (const([_hands[h][k] for h in HANDS]) for k in ("s_chips", "l_chips", "s_mult", "l_mult"))
# Which cards score: those whose rank occurs exactly this often; 0 means all five. High Card is a case of its own
NEED = const([{"Four of a Kind": 4, "Three of a Kind": 3, "Two Pair": 2, "Pair": 2, "High Card": 1}.get(h, 0) for h in HANDS])
WINDOW = const(RUNS, torch.long)
WINDOWS = one_hot(WINDOW, 13).sum(1).float()


class Rule(NamedTuple):
    """The scoring rules in force in this blind."""

    chips: Tensor  # n × 12, base chips of each hand type, with levels, The Arm and The Flint
    mult: Tensor
    open: Tensor  # n × 12, hand types that can still score (The Mouth, The Eye)
    five: Tensor  # n, five cards must be played (The Psychic)
    hook: Tensor  # n, two random cards are discarded after a play
    times: Tensor  # n × 12, what the mult is multiplied by at the end: Observatory and the Planet cards held, else 1


def at_boss(raw, key):
    """Is this Boss being fought right now."""
    return (num(raw, "slot") == SLOTS["Boss"]) & (num(raw, "boss") == BOSS_KINDS.index(key))


def rules(raw) -> Rule:
    up = (raw.nums[:, LEVELS] - at_boss(raw, "bl_arm")[:, None].float()).clamp(min=1) - 1  # The Arm lowers the level before scoring
    chips, mult = S_CHIPS + L_CHIPS * up, S_MULT + L_MULT * up
    flint, half = at_boss(raw, "bl_flint")[:, None], lambda x: (x * 0.5 + 0.5).floor()
    return Rule(
        torch.where(flint, half(chips), chips), torch.where(flint, half(mult).clamp(min=1), mult),
        raw.nums[:, OPEN] > 0, at_boss(raw, "bl_psychic"), at_boss(raw, "bl_hook"), raw.nums[:, OPEN].clamp(min=1),
    )  # fmt: skip


class Preview(NamedTuple):
    """Every play, n × ways to select. Of a selected hidden card only what is visible counts."""

    mean: Tensor  # expected score. Only Lucky Cards and Steel Cards thrown out by The Hook are random; otherwise this is exact
    sure: Tensor  # at least this much
    kind: Tensor
    scoring: Tensor  # how many cards score
    scores: Tensor  # n × ways × places, which cards score


def preview(hand, n_hand, rule) -> Preview:
    """Debuffed cards still count towards the hand type; they only add nothing themselves."""
    w, n_sub, _, SUBS, _, FIVE = GRID[hand.shape[1]]
    of = lambda name: C[name][hand]
    rank, ranks, stone = of("rank"), of("ranks"), of("stone")
    counts = SUBS @ ranks  # how many of each rank are selected
    flush = FIVE & ((SUBS @ of("fits")).amax(-1) == 5)
    straight = FIVE & (counts.amax(-1) == 1) & ((counts @ WINDOWS.T) == 5).any(-1)
    pairs, trips, quads, fives = ((counts == n).sum(-1) for n in (2, 3, 4, 5))
    house = (trips == 1) & (pairs == 1)
    kind = torch.full_like(pairs, H["High Card"])
    for found, name in [
        (pairs == 1, "Pair"), (pairs == 2, "Two Pair"), (trips == 1, "Three of a Kind"), (straight, "Straight"), (flush, "Flush"),
        (house, "Full House"), (quads == 1, "Four of a Kind"), (straight & flush, "Straight Flush"), (house & flush, "Flush House"),
        (fives == 1, "Five of a Kind"), ((fives == 1) & flush, "Flush Five"),
    ]:  # fmt: skip
        kind[found] = H[name]
    need = NEED[kind][..., None]
    ranked = ranks.sum(-1)  # Stone Cards and hidden cards have no rank
    same = counts.gather(2, rank[:, None].expand(-1, n_sub, -1))  # how often each card's rank occurs in this play
    height = ((rank + 1) * ranked)[:, None]
    top = (SUBS * height).amax(-1, keepdim=True)
    counted = torch.where(need == 1, height == top, (need == 0) | (same == need)) & (ranked[:, None] > 0)
    scoring = SUBS * (counted | (stone[:, None] > 0))  # Stone Cards always score

    chips = rule.chips.gather(1, kind) + (scoring * of("chips")[:, None]).sum(-1)
    mean = sure = rule.mult.gather(1, kind)
    # The mult is built up card by card. The best order of a play is the best order of the whole hand without the cards left out
    order = of("order").argsort(dim=1, descending=True, stable=True)
    by_turn = lambda x: x.gather(1, order).unbind(1)
    turns = scoring.gather(2, order[:, None].expand(-1, n_sub, -1)).unbind(2)
    for on, a, b, low in zip(turns, by_turn(of("times")), by_turn(of("plus")), by_turn(of("sure_plus"))):
        a = 1 + on * (a[:, None] - 1)
        mean, sure = a * mean + on * b[:, None], a * sure + on * low[:, None]

    # Steel Cards kept in hand. The Hook first throws out 2 cards: the expected score is the average over all pairs, the sure score assumes none are left
    spot = torch.arange(w, device=DEVICE)
    stay = (1 - SUBS) * (spot < n_hand[:, None])[:, None]
    held = 1 + stay * (of("held")[:, None] - 1)
    steel, m = held.prod(-1), stay.sum(-1)
    inverse = stay / held
    pairs_left = (inverse.sum(-1) ** 2 - (inverse**2).sum(-1)) / (m * (m - 1)).clamp(min=1)
    hook = rule.hook[:, None]
    mean = mean * torch.where(hook, torch.where(m > 2, steel * pairs_left, 1.0), steel)
    sure = sure * torch.where(hook, 1.0, steel)

    ok, times = rule.open.gather(1, kind) & (FIVE | ~rule.five[:, None]), rule.times.gather(1, kind)
    total = lambda x: torch.where(ok, (chips * (x * times) + 1e-3).floor(), 0.0)  # a little is added so that rounding errors never cost a point
    return Preview(total(mean), total(sure), kind, scoring.sum(-1), scoring)


# ---------------------------------------------------------------- what the next draw can bring


def _draw_table(n=N_DECK, draws=WIDE + 3, need=5):
    """TAIL[N, K, k, m]: chance of at least m wanted cards when k cards are drawn from N of which K are wanted."""
    comb = np.zeros((n + 1, n + 1))
    comb[:, 0] = 1
    for i in range(1, n + 1):
        comb[i, 1:] = comb[i - 1, 1:] + comb[i - 1, :-1]
    N, K, k = np.meshgrid(np.arange(n + 1), np.arange(n + 1), np.arange(draws + 1), indexing="ij")
    ok = (K <= N) & (k <= N)
    out, below = np.zeros((n + 1, n + 1, draws + 1, need + 1)), np.zeros(N.shape)
    for m in range(need + 1):
        out[..., m] = np.where(ok, np.clip(1 - below, 0, 1), 0)
        hit = ok & (m <= K) & (m <= k) & (k - m <= N - K)
        below += np.where(hit, comb[K, np.minimum(m, K)] * comb[np.maximum(N - K, 0), np.maximum(k - m, 0)] / np.maximum(comb[N, k], 1), 0)
    return const(out)


TAIL = _draw_table()
# P(all missing ranks p are drawn) = Σ over subsets t of p of (-1)^|t| × P(none of t is drawn)
_BITS = const([[t >> i & 1 for i in range(5)] for t in range(32)])
_SIGN = const([[(-1.0) ** t.bit_count() if t & ~p == 0 else 0.0 for t in range(32)] for p in range(32)])


def top_two(x):
    """The two largest of the 4 numbers in the last dimension. Much faster than topk."""
    a, b = torch.maximum(x[..., 0], x[..., 1]), torch.maximum(x[..., 2], x[..., 3])
    low = torch.maximum(torch.minimum(x[..., 0], x[..., 1]), torch.minimum(x[..., 2], x[..., 3]))
    return torch.maximum(a, b), torch.maximum(torch.minimum(a, b), low)


def tail(N, K, k, m):
    N, K, k, m = torch.broadcast_tensors(N, K, k, m)
    return TAIL[N, K, k, m]


def potentials(hand, unseen, rule, size, n_hand, n_deck, n_unseen, three):
    """What the cards kept after an action can become with the cards drawn next. The same for playing and for discarding a selection.

    Each chance is exact for one route, such as "a flush in this suit", and the best route counts; overlapping routes are never added up. Scores are rough:
    kept cards count what they are worth, missing ones the average of the deck. three: The Serpent always draws 3 cards.
    Hidden cards kept in hand also come from the unseen cards, so they count as cards still to be drawn."""
    w, n_sub, _, SUBS, *_ = GRID[hand.shape[1]]
    suits, ranks, active = C["fits"][hand], C["ranks"][hand], C["chips"][hand]
    keep = (n_hand[:, None] > torch.arange(w, device=DEVICE)).float()[:, None] * (1 - SUBS)
    kept_suits, kept_ranks = keep @ suits, keep @ ranks  # n × ways × 4 / 13
    deck_suits, deck_ranks = C["fits"][unseen].sum(1).long(), C["ranks"][unseen].sum(1).long()
    drawn = torch.where(three[:, None], 3.0, (size[:, None] - keep.sum(-1)).clamp(min=0)).minimum(n_deck[:, None])
    k = (drawn + (keep * (hand == HIDDEN)[:, None]).sum(-1)).long()
    N = n_unseen.long()[:, None, None]
    k3, rank_chips = k[..., None], const(CHIPS)
    est = lambda name, points: (rule.chips[:, H[name], None, None] + points) * (rule.mult * rule.times)[:, H[name], None, None]

    # flush: five cards of one suit
    need = (5 - kept_suits).clamp(0, 5)
    p_flush = tail(N, deck_suits[:, None], k3, need.long())
    mean = (C["fits"][unseen] * C["chips"][unseen][..., None]).sum(1) / deck_suits.clamp(min=1)
    s_flush = est("Flush", keep @ (suits * active[..., None]) + need * mean[:, None])

    # straight: at least one card of every rank missing in one of the 10 windows
    sums = (deck_ranks[:, WINDOW].float() @ _BITS.T).long()  # n × 10 × 32, cards in the deck whose rank is in t
    miss_all = TAIL[N, sums][..., 0] - TAIL[N, sums][..., 1]  # n × 10 × 32 × k, none of them drawn
    p_window = torch.einsum("pt,nwtk->nwpk", _SIGN, miss_all).clamp(0, 1)
    pattern = ((kept_ranks[..., WINDOW] == 0) * const([1, 2, 4, 8, 16])).sum(-1).long()  # n × ways × 10
    row = torch.arange(len(hand), device=DEVICE)[:, None, None]
    p_straight = p_window[row, torch.arange(10, device=DEVICE), pattern, k3]
    s_straight = est("Straight", rank_chips[WINDOW].sum(-1)).expand(-1, n_sub, -1)

    # three and four of a kind
    p_trips, p_quads = (tail(N, deck_ranks[:, None], k3, (m - kept_ranks).clamp(0, 5).long()) for m in (3, 4))
    s_trips, s_quads = est("Three of a Kind", 3 * rank_chips), est("Four of a Kind", 4 * rank_chips)

    # full house: the best single route from the pairs and triples kept
    singles, twos, threes = (kept_ranks == 1), (kept_ranks == 2), (kept_ranks >= 3)
    outs = lambda which: (which * deck_ranks[:, None]).sum(-1)
    hit = lambda K: tail(N[..., 0], K, k, torch.ones_like(k))
    pair_outs, best_single = outs(twos), (singles * deck_ranks[:, None]).amax(-1)
    one_pair = (hit(pair_outs) + hit(best_single) - hit(pair_outs + best_single)).clamp(0, 1)  # one card for the pair and one for a single
    n2, n3 = twos.sum(-1), threes.sum(-1)
    p_house = torch.where(n2 == 1, one_pair, torch.where(n2 >= 2, hit(pair_outs), 0.0))
    p_house = torch.where(n3 >= 1, torch.where(n2 + n3 >= 2, 1.0, hit(outs(singles))), p_house)
    grouped = kept_ranks * (kept_ranks >= 2)
    s_house = est("Full House", ((grouped * rank_chips).sum(-1) + 7 * (5 - grouped.sum(-1)).clamp(min=0))[..., None])

    return {
        "k": k, "drawn": drawn, "kept_suits": kept_suits, "kept_ranks": kept_ranks,
        "flush": (p_flush, s_flush), "straight": (p_straight, s_straight), "trips": (p_trips, s_trips.expand_as(p_trips)),
        "quads": (p_quads, s_quads.expand_as(p_quads)), "house": (p_house[..., None], s_house),
    }  # fmt: skip


LINES = {"flush": "Flush", "straight": "Straight", "trips": "Three of a Kind", "quads": "Four of a Kind", "house": "Full House"}

# ---------------------------------------------------------------- features of a blind


class Features(NamedTuple):
    cards: Tensor  # like Raw.cards, with the suits renumbered, see relabel_suits
    glob: Tensor  # n × FIGHT_F, what matters only during a blind
    cand: Tensor  # n × 2 (play, discard) × ways × CAND_F, in half precision because it is by far the largest part
    valid: Tensor  # n × ways
    can_discard: Tensor
    score: Tensor  # expected score of each play
    kind: Tensor
    hand: Tensor  # n × places × face. A hidden card shows the average of all guesses, and one column says that it is hidden


CAND_F, FIGHT_F = 55, 74


def suit_order(cards):
    """How much each suit counts in this position: cards in hand first, then their chips, then cards in the deck. n × 4, higher is better."""
    w = width(cards)
    hand, unseen = cards[:, :w], cards[:, w : w + N_DECK]
    suits = C["fits"][hand]
    return suits.sum(1) * 1000 + (suits * C["chips"][hand][..., None]).sum(1) + C["fits"][unseen].sum(1) / 100


def places(order):
    """Scores → the place of each when sorted, 0 for the highest."""
    return order.argsort(dim=1, descending=True, stable=True).argsort(dim=1)


def relabel_suits(cards, place=None):
    """Replace each suit by its place in suit_order. Apart from Bosses that name a suit the four suits are alike, so the network need not learn everything four times.
    Returns the new codes and the place of each suit."""
    if place is None:
        place = places(suit_order(cards))
    return torch.where(cards < HIDDEN, place.gather(1, C["suit"][cards]) * PER_SUIT + cards % PER_SUIT, cards), place


def masks_within(n_hand, forced, w=N_HAND):
    """n × ways: only cards that are there are selected, and every card the player is forced to select is."""
    forced, masks = forced.long()[:, None], GRID[w].masks
    return (masks < (1 << n_hand.long())[:, None]) & ((masks & forced) == forced)


def small_enough(raw):
    """n × ways: against The Serpent 3 cards are drawn after every action, so the hand grows when fewer are used. Only ways that would leave more than
    WIDE cards are closed."""
    return ~at_boss(raw, "bl_serpent")[:, None] | (num(raw, "n_hand")[:, None] - GRID[width(raw.cards)].size + 3 <= WIDE)


def features(raw: Raw, down=None, place=None) -> Features:
    """down and place are given when hidden cards have been turned over according to a guess, see guesses."""
    n, (w, n_sub, masks, SUBS, SIZE, _) = len(raw.cards), GRID[width(raw.cards)]
    chips, target, hands, discards, size, n_deck, n_hand, slot, boss, boss_suit, n_unseen, gone_hidden, forced, ox, room = raw.nums[:, : len(NUMS)].unbind(1)
    levels, rule = raw.nums[:, LEVELS], rules(raw)
    cards, place = relabel_suits(raw.cards, place)
    hand, unseen = cards[:, :w], cards[:, w : w + N_DECK]
    down = (hand == HIDDEN if down is None else down).float()
    gap = target - chips
    valid = masks_within(n_hand, forced, w) & small_enough(raw)
    # Scores are measured in flushes, so they keep the same size when levels and Antes go up. At level 1 a flush is about 300
    unit = (rule.chips[:, H["Flush"]] + 40) * rule.mult[:, H["Flush"]]

    seen = preview(hand, n_hand, rule)
    kind = seen.kind
    score, sure = torch.where(valid, seen.mean, 0.0), torch.where(valid, seen.sure, 0.0)
    # best play among the cards kept: a maximum over all subsets
    best = torch.zeros(n, 1 << w, device=DEVICE)
    best[:, masks] = score
    for i in range(w):
        b = best.view(n, -1, 2, 1 << i)
        b[:, :, 1] = torch.maximum(b[:, :, 0], b[:, :, 1])
    kept_best = best[:, (1 << w) - 1 ^ masks]

    pot = potentials(hand, unseen, rule, size, n_hand, n_deck, n_unseen, at_boss(raw, "bl_serpent"))
    both = lambda play, discard: torch.stack(torch.broadcast_tensors(play, discard), 1)
    zero, g, per = torch.zeros_like(score), gap[:, None], unit[:, None, None]
    left = both((g - score).clamp(min=0), g + zero)  # still missing after the action
    hands_after = both(hands[:, None] - 1 + zero, hands[:, None] + zero)
    discards_after = both(discards[:, None] + zero, discards[:, None] - 1 + zero)
    clears = both(sure >= g, zero.bool())
    live = (~clears & (hands_after > 0)).float()  # the blind goes on, so the next draw matters
    known = live * both((~rule.hook)[:, None].float() + zero, zero + 1)  # The Hook throws out 2 cards after a play, so what is kept is not known
    # The Mouth fixes the hand type at the first play, The Eye allows each only once: a play changes what can still score
    first, eye = at_boss(raw, "bl_mouth") & rule.open.all(1), at_boss(raw, "bl_eye")
    kept_best = kept_best[:, None] * both((~first)[:, None].float() + zero, zero + 1)

    def still_open(name):
        now, mine = rule.open[:, H[name], None], kind == H[name]
        return both(torch.where(first[:, None], mine, now & ~(eye[:, None] & mine)), now).float()

    need = left.clamp(min=1)
    ratio = lambda s: (s / need).clamp(max=1.5)
    soft = lambda s: ((s - left) / (per * 80 / 300) + 0.5).clamp(0, 1)  # is a rough score enough to close the gap

    most, second = top_two(pot["kept_suits"] / 5)
    kept = pot["kept_ranks"]
    shape = [most, second, *(((kept == c).sum(-1) / m) for c, m in ((1, 7), (2, 3), (3, 2)))]
    lines, finish, worth = [], soft(kept_best) * known, ratio(kept_best) * known
    for name, full in LINES.items():
        p, s = pot[name]
        i = (p * s).argmax(-1, keepdim=True)
        p, s = p.gather(-1, i)[..., 0][:, None] * still_open(full), s.gather(-1, i)[..., 0][:, None]
        lines += [p * known, ratio(s) * known]
        finish = torch.maximum(finish, p * soft(s) * known)
        worth = torch.maximum(worth, ((p * s + (1 - p) * kept_best) / need).clamp(max=1.5) * known)
    lines += [top_two(pot["flush"][0])[1][:, None] * still_open("Flush") * known, finish, worth]

    pick_sum = lambda x: (SUBS @ x[..., None])[..., 0]
    fresh = pick_sum(1 - C["played"][hand])  # cards The Pillar would debuff from now on
    pillar_next = ((boss == BOSS_KINDS.index("bl_pillar")) & (slot != SLOTS["Boss"]))[:, None].float()
    play_only = [
        torch.log1p(score) / 6, (score / g.clamp(min=1)).clamp(max=1.5), *one_hot(kind, N_LEVELS).float().unbind(-1),
        (SIZE - seen.scoring) / 5, fresh * pillar_next / 5, pick_sum(C["chips"][hand]) * pillar_next / 50,
    ]  # fmt: skip
    columns = [both(x, zero) for x in play_only] + [x[:, None].expand(-1, 2, -1) for x in shape + [pot["k"] / 5]] + lines
    columns += [
        clears.float(), live, known, (hands_after == 0).float() * ~clears, hands_after / 4, discards_after / 3,
        (left / per).clamp(max=10), (left / per).clamp(max=10) / hands_after.clamp(min=1), (SIZE / 5).expand_as(live), ratio(kept_best) * live,
    ]  # fmt: skip
    faces = C["ranks"][unseen][..., 9:12].sum((1, 2)) / n_unseen.clamp(min=1)
    blind_draw = at_boss(raw, "bl_wheel") / 7 + at_boss(raw, "bl_mark") * faces  # share of the next draw that is face down. 1/7 is a constant in the engine
    dark = both((blind_draw + at_boss(raw, "bl_fish"))[:, None] + zero, blind_draw[:, None] + zero) * pot["drawn"][:, None] / 5
    lowers = at_boss(raw, "bl_arm")[:, None] & (levels.gather(1, kind) > 1)
    columns += [pick_sum(down)[:, None].expand_as(live) / 5, dark, both(lowers.float(), zero), torch.log1p(left / per)]
    # does The Ox take all the money; how many scoring Glass Cards risk breaking
    broke = at_boss(raw, "bl_ox")[:, None] & (kind == ox[:, None])
    glass = C["look"][hand][..., GLASS] * (1 - C["dead"][hand])
    columns += [both(broke.float(), zero), both((seen.scores @ glass[..., None])[..., 0] / 5, zero)]
    # Blue Seals about to be in hand (each gives a Planet card at the end if there is room), Purple Seals discarded (each gives a Tarot), money earned
    in_hand = lambda name: C[name][hand]
    kept_of = lambda name: in_hand(name).sum(1, keepdim=True) - pick_sum(in_hand(name))
    fresh_blue = pot["drawn"] * (C["blue"][unseen].sum(1) / n_unseen.clamp(min=1))[:, None]  # nothing is drawn after the play that wins
    blue = kept_of("blue")[:, None] + fresh_blue[:, None] * ~clears
    cash = (seen.scores @ in_hand("pay")[..., None])[..., 0] + kept_of("rent") * clears[:, 0]
    columns += [blue.minimum(room[:, None, None]) / 2, both(zero, pick_sum(in_hand("purple")).minimum(room[:, None])) / 2, both(cash / 10, zero)]
    cand = torch.stack([(c * valid[:, None]).expand(n, 2, n_sub) for c in columns]).permute(1, 2, 3, 0).half()  # stacking in front and turning is much faster

    now = sure.amax(1)
    two = torch.where(valid & (hands[:, None] > 1), score + kept_best[:, 0], score).amax(1)  # score of two plays in a row
    deck_dead = C["dead"][unseen].sum(1) / n_unseen.clamp(min=1)
    named = torch.where(boss_suit >= 0, place.gather(1, boss_suit.clamp(min=0).long()[:, None])[:, 0], 4)
    count = lambda name, zone: C[name][zone].sum(1)
    glob = torch.cat([
        torch.stack([chips / target, (gap / unit).clamp(max=10), (target / unit / 2).clamp(max=10), size / 8, n_deck / 52, deck_dead,
                     (now / gap).clamp(max=1.5), (now >= gap).float(), (two / gap).clamp(max=1.5)], 1),
        one_hot(hands.long().clamp(1, 5) - 1, 5), one_hot(discards.long().clamp(0, 4), 5), one_hot(named, 5)[:, :4],
        count("fits", unseen) / 13, count("ranks", unseen) / 4, count("fits", hand) / 5, count("ranks", hand) / 4, 1 - rule.open.float(),
        torch.stack([down.sum(1) / 8, gone_hidden / 8, torch.log1p(gap / unit), hands / 4, discards / 3], 1),
    ], 1)  # fmt: skip
    look = torch.cat([CARDS[hand][..., :DARK], down[..., None], CARDS[hand][..., DARK + 1 :]], -1)
    return Features(cards, glob, cand, valid, discards > 0, score, kind, look)


# ---------------------------------------------------------------- compiled for the graphics card

CHUNKS = 256, 512, 1024
# The compiler would skip the round trip through half precision and round divisions differently. The probabilities would then differ by a few percent from the
# ones computed step by step during learning, so it is told not to
FAITHFUL = {"emulate_precision_casts": True, "eager_numerics.division_rounding": True}


def compiled(f, chunks=CHUNKS):
    """Compile f(batch, …) for the graphics card, about 3 times as fast with the same result up to rounding. Without a graphics card f is returned as it is.
    The batch is a NamedTuple with one row per game. It is computed in pieces of a few fixed sizes, filled up with copies of the first row."""
    if DEVICE.type != "cuda":
        return f
    quick = torch.compile(f, dynamic=False, options=FAITHFUL)

    def run(x, *rest):
        n, at, parts = len(x[0]), 0, []
        while at < n:
            size = next((c for c in chunks if n - at <= c), chunks[-1])
            part = [v[at : at + size] for v in x if v is not None]
            if (short := size - len(part[0])) > 0:
                part = [torch.cat([v, v[:1].expand(short, *v.shape[1:])]) for v in part]
            else:  # a slice must be copied: the compiler's cache depends on the size of the memory block behind it and would almost never be found again
                part = [v.clone() for v in part]
            parts.append(quick(type(x)(*part), *rest))
            at += size
        return tree_map(lambda *xs: xs[0] if xs[0] is None else torch.cat(xs)[:n] if len(xs) > 1 else xs[0][:n], *parts)

    return run


_quick_features = compiled(features)
_wide_features = compiled(features, (64, 256))  # hands of 9 to 12 cards are rare, but uncompiled a few of them cost as much as a thousand usual ones


def bit_by_bit(f, x, size=32):
    """Hands of 13 cards or more, a few at a time. A single one with 16 cards takes 13 MB. Only The Serpent leads to them, so they are not compiled."""
    parts = [f(rows(x, slice(i, i + size))) for i in range(0, len(x[0]), size)]
    return parts[0] if len(parts) == 1 else tree_map(lambda *xs: None if xs[0] is None else torch.cat(xs), *parts)


@torch.no_grad()  # the compiler keeps separate versions with and without gradients, and only 8 in all
def quick_features(raw):
    w, raw = width(raw.cards), Raw(raw.cards, raw.nums)
    return _quick_features(raw) if w == N_HAND else _wide_features(raw) if w <= 12 else bit_by_bit(features, raw)


# ---------------------------------------------------------------- hidden cards


class Guess(NamedTuple):
    """Positions with the hidden cards turned over according to a guess, one row per guess."""

    cards: Tensor
    nums: Tensor
    down: Tensor  # n × places, which cards are really hidden
    place: Tensor  # places of the suits, the same for all guesses of a position


def dark_rows(raw):
    """Which positions have hidden cards in hand, and guesses for them."""
    if raw.maybe is None:
        return raw.cards.new_zeros(0)
    return ((raw.cards[:, : width(raw.cards)] == HIDDEN).any(1) & (raw.maybe[:, 0, 0] >= 0)).nonzero()[:, 0]


def turn_over(raw, guess):
    """Replace the hidden cards by the guessed ones and take those out of the unseen cards. guess: n × places, the 1st, 2nd … hidden card."""
    hand, unseen, gone = raw.cards.split([width(raw.cards), N_DECK, N_DECK], 1)
    down = hand == HIDDEN
    nth = (down.long().cumsum(1) - 1).clamp(min=0)
    hand, unseen = torch.where(down, guess.long().gather(1, nth), hand), unseen.clone()
    for j in range(int(down.sum(1).max())):
        same = unseen == guess[:, j, None]
        at = same.long().argmax(1, keepdim=True)
        unseen.scatter_(1, at, torch.where(same.gather(1, at), PAD, unseen.gather(1, at)))
    nums = raw.nums.clone()
    nums[:, NUMS.index("n_unseen")] -= down.sum(1)
    return Raw(torch.cat([hand, unseen, gone], 1), nums), down


def settled(raw):
    """Turn hidden cards over according to the middle guess, for work that is repeated very often, such as choosing targets."""
    if not len(i := dark_rows(raw)):
        return Raw(raw.cards, raw.nums)
    open_, _ = turn_over(rows(raw, i), raw.maybe[i, N_GUESS // 2])
    return Raw(raw.cards.index_copy(0, i, open_.cards), raw.nums.index_copy(0, i, open_.nums))


def guesses(raw):
    """One row per different guess: (Guess, which position it belongs to, its share of the N_GUESS guesses)."""
    n, up = len(raw.cards), raw.maybe
    new = torch.cat([up.new_ones(n, 1) > 0, (up[:, 1:] != up[:, :-1]).any(-1)], 1)  # guesses are sorted, so equal ones are neighbours
    row, which = new.nonzero().unbind(1)
    share = torch.bincount(new.flatten().long().cumsum(0) - 1, minlength=len(row)).float() / N_GUESS
    open_, down = turn_over(rows(raw, row), up[row, which])
    (order,) = blend([suit_order(open_.cards)], row, share, n)
    return Guess(open_.cards, open_.nums, down, places(order)[row]), row, share


def blend(xs, row, share, n):
    """Average the rows of each position by share. They are laid out as position × guess first, because adding rows into the same place on a graphics card
    happens in no fixed order and gives a slightly different result every time."""
    here = torch.arange(len(row), device=row.device)
    at, much = row.new_zeros(n, N_GUESS), share.new_zeros(n, N_GUESS)
    spot = row, here - torch.searchsorted(row, row)
    at[spot], much[spot] = here, share
    out = []
    for x in xs:
        size = max(1, (1 << 24) // (N_GUESS * x[0].numel()))  # positions at a time, to save memory
        out.append(torch.cat([(x[a].float() * m.view(-1, N_GUESS, *(1,) * (x.dim() - 1))).sum(1) for a, m in zip(at.split(size), much.split(size))]))
    return out


_open = lambda g: features(Raw(g.cards, g.nums), g.down, g.place)
_opened, _wide_opened = compiled(_open), compiled(_open, (64, 256))


@torch.no_grad()
def guessed(raw):
    """Features of positions with hidden cards: computed for every guess and averaged. "Is it a flush" becomes "how likely is a flush"."""
    g, row, share = guesses(raw)
    first = torch.cat([row.new_ones(1) > 0, row[1:] != row[:-1]]).nonzero()[:, 0]
    parts, n, w = [], len(raw.cards), width(raw.cards)
    for at in range(0, len(row), CHUNKS[-1]):
        s = slice(at, at + CHUNKS[-1])
        part = rows(g, s)
        x = _opened(part) if w == N_HAND else _wide_opened(part) if w <= 12 else bit_by_bit(_open, part)
        parts.append((x, blend([x.glob, x.cand, x.score, x.hand], row[s], share[s], n)))
    glob, cand, score, hand = (sum(p[1][i] for p in parts) for i in range(4))
    same = lambda name: torch.cat([getattr(p[0], name) for p in parts])[first]
    return Features(relabel_suits(raw.cards, g.place[first])[0], glob, cand.half(), same("valid"), same("can_discard"), score, same("kind"), hand)


def sense(raw):
    """Features of any batch, hidden cards included."""
    out = quick_features(raw)
    return out if not len(i := dark_rows(raw)) else Features(*(a.index_copy(0, i, b) for a, b in zip(out, guessed(rows(raw, i)))))
