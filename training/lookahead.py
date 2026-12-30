"""Looking one step ahead: what is a card worth, and where is it best used?

Every way to use a card is tried on the position itself, and the value head says how much better the result is. That gives the best targets for Tarot and
Spectral cards. It also gives a price for playing cards from a Standard Pack or the shelf: a few hands are dealt from the deck with and without the new card.

A pack may offer two cards that work together, such as Justice (makes a Glass Card) and Death (copies it). For pairs with Death the look-ahead takes two steps;
a single step would call the first card a loss."""

import numpy as np
import torch

from .consumables import AIMS, allowed, apply, held_tarots, join, nothing
from .encoding import BUY_AT, DEVICE, LOOKED, N_HAND, N_PICKS, USE_AT, WIDE, by_width, compiled, features, num, quick_features, rows, settled, width
from .network import SELL, USE, scene
from .tables import AIMED, AURA, CHOSEN, PACKS, SEAL, SLOTS, T

# ---------------------------------------------------------------- the value of positions

_value = compiled(lambda raw, net: net(scene(raw, features(raw), *nothing(raw))).value)


@torch.no_grad()
def worth(net, raw, size=1 << 12):
    """What the network thinks of blind positions. Hidden cards are turned over according to the middle guess."""
    room = lambda w: 512 if w <= 10 else 128 if w <= 12 else 24  # larger hands have more ways to play and need more memory
    split = lambda x, n: (rows(x, slice(i, i + n)) for i in range(0, len(x.cards), n))
    fast = lambda x: [_value(r, net) for r in split(settled(x), size)]
    wide = lambda x: [net(scene(r, quick_features(r), *nothing(r))).value for r in split(settled(x), room(width(x.cards)))]
    parts = [(i, torch.cat(fast(x) if width(x.cards) == N_HAND else wide(x))) for i, x in by_width(raw)]
    return parts[0][1] if parts[0][0] is None else torch.cat([v for _, v in parts])[torch.cat([i for i, _ in parts]).argsort()]


# ---------------------------------------------------------------- targets for Tarot cards

CHAIN = 8  # with two steps, only the most promising targets of the first card are followed up


def _onward(net, raw, tarot, gain, slot, pairs, size=2048):
    """Two steps: use card k, then the best card that pairs allows after it. What both gain together is written to the target of the first."""
    i, k = (pairs.any(-1) & (gain > -1e8).any(-1)).nonzero().unbind(1)
    if not len(i):
        return gain
    first, aim = gain[i, k].topk(min(CHAIN, gain.shape[-1]), -1)
    m, j = (first > -1e8).nonzero().unbind(1)
    i, k, aim, best = i[m], k[m], aim[m, j], []
    for r, q, a in zip(i.split(size), k.split(size), aim.split(size)):
        mid = apply(rows(raw, r), tarot[r, q], a, slot[r, q])
        then, more = search(net, mid, torch.where(pairs[r, q], tarot[r], -1), slot[r])
        best.append(torch.where(then >= 0, more, 0.0).amax(1).clamp(min=0))
    gain[i, k, aim] += torch.cat(best)
    return gain


@torch.no_grad()
def search(net, raw, tarot, slot, heat=0.0, pairs=None):
    """Targets for every Tarot of every position. tarot: n × k, -1 for none; slot: n × k, the consumable slot each one leaves, -1 for cards from a pack.
    Returns the targets as places in AIMS, -1 if there are none, and how much the value rises.

    heat makes the choice random during training: targets are drawn with probability ∝ exp(gain / heat). 0 takes the best.
    pairs: n × k × k, may the second card be used after the first. If given, the look-ahead takes two steps for those."""
    parts = by_width(raw)
    if len(parts) > 1 or width(parts[0][1].cards) < width(raw.cards):
        aim, gain = torch.full(tarot.shape, -1, device=DEVICE), torch.zeros(tarot.shape, device=DEVICE)
        for i, part in parts:
            aim[i], gain[i] = search(net, part, tarot[i], slot[i], heat, None if pairs is None else pairs[i])
        return aim, gain
    ok, raw = allowed(raw.cards[:, : width(raw.cards)], tarot, num(raw, "forced")), settled(raw)
    row, k, aim = ok.nonzero().unbind(1)
    gain = torch.full(ok.shape, -1e9, device=DEVICE)
    value = worth(net, join(apply(rows(raw, row), tarot[row, k], aim, slot[row, k]), raw))
    gain[row, k, aim] = value[: len(row)] - value[len(row) :][row]
    if pairs is not None:
        gain = _onward(net, raw, tarot, gain, slot, pairs)
    noise = -torch.empty_like(gain).exponential_().log() * heat if heat else 0.0
    best, can = (gain + noise).argmax(-1), ok.any(-1)
    return torch.where(can, best, -1), torch.where(can, gain.gather(-1, best[..., None])[..., 0], 0.0)


@torch.no_grad()
def aim(net, raw, kind, sub, heat=0.0):
    """Fill in the targets of the held Tarots that are about to be used in a blind. kind, sub: see game.Game.play. Rows that play or discard stay as they are."""
    act = (kind >= USE).nonzero()[:, 0]
    if len(act):
        slot = kind[act] % USE
        tarot, sub = held_tarots(rows(raw, act)).gather(1, slot[:, None]), sub.clone()
        sub[act], go = -1, (tarot[:, 0] >= 0) & (kind[act] < SELL)
        if go.any():
            sub[act[go]] = search(net, rows(raw, act[go]), tarot[go], slot[go][:, None], heat)[0][:, 0]
    return sub


# ---------------------------------------------------------------- an open pack as the start of a blind


def as_opening(o):
    """The cards dealt with a pack, seen as the first hand of the next blind. Counts as a Big Blind, so no Boss is in the way."""
    return {**o, "phase": "hand", "next_blind": "Big", "chips": 0, "target": dict(zip(SLOTS, o["targets"]))[o["next_blind"]], "hands_left": o["round_hands"],
            "discards_left": o["round_discards"], "discard": [], "discard_hidden": 0, "mouth_hand": None, "eye_used": [], "forced": []}  # fmt: skip


def dealt(o):
    """The same, with at most WIDE cards in hand. A large Spectral Pack can add cards to the hand; those beyond WIDE go back to the deck and cannot be targets."""
    now = as_opening(o)
    more = now["hand"][WIDE:]
    return now | {"hand": now["hand"][:WIDE], "unseen": now["unseen"] + more, "deck_count": now["deck_count"] + len(more)} if more else now


def to_aim(o):
    """In an open Arcana or Spectral Pack: which Tarots need targets, for each place of encoding.LOOKED. Rows of (Tarot, slot it leaves, is it The Fool);
    Tarot is -1 when there is nothing to choose and -2 when there is no such card. None if nothing at all needs targets.
    The Fool turns into the card used last, which can be used right away, so that card is tried to see what The Fool is worth."""
    if o["phase"] not in ("tarot_pack", "spectral_pack"):
        return None
    held = [k for k, _ in o["consumables"][: len(USE_AT)]]
    look = lambda keys, n: ([T[k] if k in AIMED else -1 for k in keys] + [-2] * n)[:n]
    tarot = look(o["pack"] if o["phase"] == "tarot_pack" else [], N_PICKS) + look([o["last_used"] if k == "c_fool" else k for k in held], len(USE_AT))
    if o["phase"] == "spectral_pack" and max(tarot) < 0:
        return None
    slot = [i if i < len(held) else -1 for i in range(len(USE_AT))]
    return list(zip(tarot, [-1] * N_PICKS + slot, [0] * N_PICKS + [int(i >= 0 and held[i] == "c_fool") for i in slot]))


def _linked(tarot, slot, fool, more):
    """Which two cards to look at together, n × k × k, the one used first in the second dimension. Only pairs with Death. The first must be a held card,
    or the pack must stay open (more), because taking a card closes it. None if there is no such pair."""
    ready, death = (tarot >= 0) & ~fool, tarot == T["c_death"]
    both = (ready & ((slot >= 0) | more[:, None]))[:, :, None] & ready[:, None] & (death[:, :, None] | death[:, None]) & ~np.eye(tarot.shape[1], dtype=bool)
    return torch.from_numpy(both).to(DEVICE) if both.any() else None


@torch.no_grad()
def scout(net, opening, tries, more, heat=0.0):
    """Targets for the Tarots in open packs and in hand. opening: the dealt cards (dealt); tries: n × len(LOOKED) × 3, see to_aim; more: can another card be taken.
    Returns, for each place of LOOKED, the target (place in AIMS, -1 for none), how much the value rises, and whether the card may be chosen at all."""
    n = tries.shape[:2]
    aim, gain, can = torch.full(n, -1, device=DEVICE), torch.full(n, 0.0, device=DEVICE), torch.full(n, True, device=DEVICE)
    if len(at := np.flatnonzero((tries[..., 0] > -2).any(0))):
        tarot, slot, fool = tries[:, at, 0], tries[:, at, 1], tries[:, at, 2] > 0
        tried, leaves, fools = (torch.from_numpy(x).to(DEVICE) for x in (tarot, slot, fool))
        best, gain[:, at] = search(net, opening, tried, leaves, heat, _linked(tarot, slot, fool, more))
        aim[:, at], can[:, at] = torch.where(fools, -1, best), (tried < 0) | fools | (best >= 0)
    return aim, gain, can


# ---------------------------------------------------------------- Spectral cards and playing cards

DEALS = 3  # hands dealt to see what one more card in the deck is worth
SINGLE = np.array([AIMS.index(1 << j) for j in range(WIDE)])  # card j alone → place in AIMS
N_TRY = BUY_AT[-1] + 1  # places of the shop options that may hold a card to try: a pack's first, the shelf's later


def changed(now, key, j):
    """What Spectral card key can turn the position into when used on hand card j: [(chance, position)]. Empty if nothing would change."""
    c = now["hand"][j]
    swap = lambda new: {**now, "hand": [*now["hand"][:j], new, *now["hand"][j + 1 :]]}
    if key in SEAL:
        return [(1.0, swap((*c[:4], SEAL[key], *c[5:])))] if c[4] != SEAL[key] else []
    if key == "c_aura":
        return [(p, swap((*c[:3], e, *c[4:]))) for e, p in AURA.items()] if c[3] is None else []
    return [(1.0, {**now, "unseen": [*now["unseen"], c, c], "deck_count": now["deck_count"] + 2})]


def loose(o):
    """Playing cards that can be added to the deck: [(place among the shop options, card)]."""
    if o["phase"] == "standard_pack":
        return list(enumerate(o["pack"]))
    return [(BUY_AT[i], c) for i, (c, _) in enumerate(o["shop"]) if isinstance(c, tuple)] if o["phase"] == "shop" else []


def to_try(o):
    """Is there a card whose worth is only known after trying it: a Spectral card with a target, or a playing card."""
    return o["phase"] in ("spectral_pack", "tarot_pack") and any(k in CHOSEN for k in o["pack"]) or bool(loose(o))


def trials(o):
    """Everything to try in a position: [(place among the shop options, hand card, chance)] and the position each leads to. The first row, with place -1, is
    the position without the card. Playing cards have no hand card (-1) and are compared over the same few deals, which depend only on the position."""
    if not loose(o):
        now = dealt(o)
        spots, after = [(-1, 0, 1.0)], [now]
        for i, key in enumerate(o["pack"]):
            for j in range(len(now["hand"])) if key in CHOSEN else ():
                for p, new in changed(now, key, j):
                    spots.append((i, j, p))
                    after.append(new)
        return spots, after
    deck, spots, after = [c for zone in ("hand", "unseen", "discard") for c in o[zone]], [], []
    rng = np.random.default_rng([o["round"], int(max(o["dollars"], 0)), len(deck)])
    for _ in range(DEALS):
        order, n = rng.permutation(len(deck)).tolist(), min(o["hand_size"], WIDE)
        rest = [deck[i] for i in order[n:]]
        now = {**as_opening(o), "hand": [deck[i] for i in order[:n]], "unseen": rest, "deck_count": len(rest)}
        spots += [(-1, 0, 1 / DEALS)] + [(i, -1, 1 / DEALS) for i, _ in loose(o)]
        after += [now] + [{**now, "unseen": [*rest, c], "deck_count": len(rest) + 1} for _, c in loose(o)]
    return spots, after


def choose(net, raw, owner, spots, n, heat=0.0):
    """Prices, and targets where needed, for the cards tried in n positions. raw, owner, spots: one row per trial, the position it leads to, which of the n it
    belongs to, and its row of trials. Returns n × N_TRY targets (places in AIMS, -1 for none) and gains. heat: see search."""
    owner, card, spot = owner.astype(int), spots[:, 0].astype(int), spots[:, 1].astype(int)
    value, there = np.zeros((n, N_TRY + 1, WIDE)), np.zeros((n, N_TRY + 1, WIDE), bool)
    np.add.at(value, (owner, card, spot), worth(net, raw).cpu().numpy() * spots[:, 2])  # place -1 is the last column: without the card
    there[owner, card, spot] = True
    gain = np.where(there[:, :N_TRY], value[:, :N_TRY] - value[:, -1, :1, None], -np.inf)
    noise = -torch.empty(gain.shape, device=DEVICE).exponential_().log().cpu().numpy() * heat if heat else 0.0
    best = (gain + noise).argmax(-1)
    can, whole = there[:, :N_TRY].any(-1), np.zeros((n, N_TRY), bool)
    whole[owner[spot < 0], card[spot < 0]] = True  # playing cards need no target
    return np.where(can & ~whole, SINGLE[best], -1), np.where(can, np.take_along_axis(gain, best[..., None], -1)[..., 0], 0.0)


assert max(p[0] for kind in ("Spectral", "Standard") for p in PACKS[kind].values()) <= N_PICKS and list(LOOKED[:N_PICKS]) == list(range(N_PICKS))
