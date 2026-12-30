"""Tarot cards: which hand cards each can be used on, and what the position looks like afterwards. Computed in batches on the graphics card.

The effects come from tables/tarots.json and are compared with the engine in tests/training/test_consumables.py."""

import itertools

import numpy as np
import torch
from balatro_jokerless import ENHANCEMENTS

from .encoding import (
    C, DEVICE, FAITHFUL, GRID, HOLD, LAST_USED, N_HAND, N_HOLD, NUMS, SLOT_F, WIDE, Raw, by_width, const, masks_within, num, preview, rows, rules, small_enough, width,
)  # fmt: skip
from .tables import AIMED, BOSS_KINDS, EFFECT, FIELDS, HIDDEN, KEYS, PAD, SLOTS, T, TAROTS

# ---------------------------------------------------------------- targets: 1 to 3 cards, or for Death "turn card i into card j"

AIMS, N_AIMS, _low = [], {}, 0  # AIMS holds the targets as the engine takes them. Those for 8 cards come first, so a smaller hand uses the first N_AIMS[width]
for _w in GRID:
    AIMS += [m for m in range(1, 1 << _w) if m.bit_count() <= 3 and m >> _low]
    AIMS += [p for p in itertools.permutations(range(_w), 2) if max(p) >= _low]
    N_AIMS[_w], _low = len(AIMS), _w
BITS = const([a if isinstance(a, int) else 1 << a[0] | 1 << a[1] for a in AIMS], torch.long)
CHANGE = const([[(a if isinstance(a, int) else 1 << a[0]) >> i & 1 for i in range(WIDE)] for a in AIMS])  # cards that are changed
SOURCE = const([0 if isinstance(a, int) else a[1] for a in AIMS], torch.long)  # the card Death copies
COUNT = CHANGE.sum(1)
CAN = const([[t in AIMED and isinstance(a, int) == (EFFECT[t][0] != "death") and (not isinstance(a, int) or EFFECT[t][2] <= a.bit_count() <= EFFECT[t][3]) for a in AIMS] for t in TAROTS], torch.bool)


def _becomes():
    """BECOMES[Tarot, card code] → the card afterwards, not debuffed; see _dead for that."""
    sizes = [len(f) for f in FIELDS]
    suit, rank, enh, ed, seal, played, _ = np.unravel_index(np.arange(HIDDEN), sizes)
    out = np.tile(np.arange(PAD + 1), (len(TAROTS), 1))
    for i, t in enumerate(TAROTS):
        what, arg, *_ = EFFECT[t]
        new = {"suit": suit, "rank": rank, "enh": enh, "played": played}
        if what == "enhance":  # this also clears "played this Ante"
            new |= {"enh": np.full(HIDDEN, 1 + arg), "played": np.zeros(HIDDEN, int)}
        elif what == "suit":
            new["suit"] = np.full(HIDDEN, arg)
        elif what == "strength":
            new["rank"] = (rank + 1) % len(FIELDS[1])  # an ace becomes a 2
        else:
            continue
        out[i, :HIDDEN] = np.ravel_multi_index((new["suit"], new["rank"], new["enh"], ed, seal, new["played"], np.zeros(HIDDEN, int)), sizes)
    return const(out, torch.long)


BECOMES = _becomes()
_wild = np.unravel_index(np.arange(HIDDEN), [len(f) for f in FIELDS])[2] == 1 + ENHANCEMENTS.index("m_wild")
_WILD = const(np.append(_wild, [False, False]), torch.bool)
_FACE = C["ranks"][:, 9:12].sum(1) > 0
_IS_AIMED = torch.tensor([False, *(k in AIMED for k in KEYS)], device=DEVICE)
_SPOT = torch.arange(WIDE, device=DEVICE)


def slots(raw):
    """What each consumable slot holds, n × N_HOLD × SLOT_F, see encoding.slot_facts."""
    return raw.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F))


def held_tarots(raw):
    """n × N_HOLD, the Tarot in each slot as a place in TAROTS, -1 for an empty slot and for cards that need no targets."""
    key = slots(raw)[..., 0].long()
    return torch.where(_IS_AIMED[key], key - 1, -1)


def _dead(card, raw):
    """Is a changed card debuffed in this blind (blind.lua:624)."""
    boss, on, named = num(raw, "boss")[:, None], num(raw, "slot")[:, None] == SLOTS["Boss"], num(raw, "boss_suit").long()[:, None]
    suit = (named >= 0) & (C["stone"][card] == 0) & (_WILD[card] | (C["suit"][card] == named))
    is_boss = lambda key: boss == BOSS_KINDS.index(key)
    return on & (suit | (is_boss("bl_plant") & _FACE[card]) | (is_boss("bl_pillar") & (C["played"][card] > 0)))


def apply(raw, tarot, aim, slot) -> Raw:
    """The position after using one Tarot per row. tarot: place in TAROTS; aim: place in AIMS; slot: which consumable slot becomes empty, -1 for a card from a pack."""
    w = width(raw.cards)
    hand, nums, spot = raw.cards[:, :w], raw.nums.clone(), _SPOT[:w]
    new = BECOMES[tarot[:, None], hand]
    new = new + _dead(new, raw).long()
    new = torch.where(tarot[:, None] == T["c_death"], hand.gather(1, SOURCE[aim][:, None]), new)
    new = torch.where(tarot[:, None] == T["c_hanged_man"], PAD, new)
    hand = torch.where(CHANGE[aim, :w] > 0, new, hand)
    order = (hand == PAD).long().argsort(dim=1, stable=True)  # places of destroyed cards go to the end
    # Cards forced by Cerulean Bell. Death used on the right one of two cards swaps them first, and the mark moves along (death in engine/src/game.rs)
    forced, pair = num(raw, "forced").long(), BITS[aim]
    left = pair & -pair
    swapped = (forced & ~pair) | left * ((forced & pair) > 0) | (pair ^ left) * (forced >> SOURCE[aim] & 1)
    forced = (torch.where(tarot == T["c_death"], swapped, forced)[:, None] >> spot & 1) * (hand != PAD)
    hand = hand.gather(1, order)
    nums[:, NUMS.index("n_hand")] = (hand != PAD).sum(1).float()
    nums[:, NUMS.index("forced")] = (forced.gather(1, order) << spot).sum(1).float()
    nums[:, NUMS.index("room")] += (slot >= 0).float()
    nums[:, HOLD] = torch.where((_SPOT[:N_HOLD] == slot[:, None])[..., None], 0.0, slots(raw)).flatten(1)
    nums[:, LAST_USED] = tarot + 1.0
    return Raw(torch.cat([hand, raw.cards[:, w:]], 1), nums, raw.maybe)


def allowed(hand, tarot, forced):
    """n × k × targets: can Tarot k be used on them. hand: n × places; tarot: n × k, -1 for none; forced: bit mask of cards that must be selected.
    Three kinds the engine would allow are left out: hidden cards, destroying the whole hand, and cards that would not change."""
    w = hand.shape[1]
    some = slice(N_AIMS[w])
    bits, change, source, count = BITS[some], CHANGE[some, :w], SOURCE[some], COUNT[some]
    dark = ((hand == HIDDEN).long() << _SPOT[:w]).sum(1)
    n, forced, t = (hand != PAD).sum(1)[:, None], forced.long()[:, None], tarot.clamp(min=0)
    fits = (bits < (1 << n)) & ((bits & dark[:, None]) == 0) & ((bits & forced) == forced)
    same = (BECOMES[t[..., None], hand[:, None]] // 2 == hand[:, None] // 2).float() @ change.T > 0  # the lowest bit of a code is "debuffed"
    target = change.argmax(1)  # Death changes a single card
    copied = (hand[:, target] // 2 == hand[:, source] // 2)[:, None]
    death, gone = (tarot == T["c_death"])[..., None], (tarot == T["c_hanged_man"])[..., None]
    wasted = torch.where(death, copied, same & ~gone)
    return CAN[t][..., some] & (tarot >= 0)[..., None] & fits[:, None] & ~wasted & (~gone | (count < n)[:, None])


def join(a, b):
    """Two batches as one, so that they are computed together."""
    return Raw(torch.cat([a.cards, b.cards]), torch.cat([a.nums, b.nums]))


def _peak(cards, nums):
    raw = Raw(cards, nums)
    seen, valid = preview(cards, num(raw, "n_hand"), rules(raw)), masks_within(num(raw, "n_hand"), num(raw, "forced"), width(cards)) & small_enough(raw)
    return torch.stack([torch.where(valid, s, 0.0).amax(1) for s in (seen.mean, seen.sure)])


_quick = torch.compile(_peak, dynamic=True, options=FAITHFUL) if DEVICE.type == "cuda" else _peak  # by far the slowest part of playing without this


def _best(raw, size=4096):
    """The highest score one play can reach, expected and sure, 2 × n."""
    f, size = (_quick, size) if (w := width(raw.cards)) == N_HAND else (_peak, size // (8 if w <= 12 else 64))
    return torch.cat([f(raw.cards[i : i + size], raw.nums[i : i + size]) for i in range(0, len(raw.cards), size)], 1)


N_PROSPECT = 5


def prospects(raw):
    """For the Tarot in each slot: what the best play would be after using it as well as possible, n × N_HOLD × N_PROSPECT, and whether it can be used."""
    use, can = nothing(raw)
    for i, part in by_width(raw):
        some = _prospects(part)
        if i is None:
            return some
        use[i], can[i] = some
    return use, can


def nothing(raw):
    """Empty prospects, where they cannot be seen or are not needed."""
    return raw.nums.new_zeros(len(raw.cards), N_HOLD, N_PROSPECT), torch.zeros(len(raw.cards), N_HOLD, dtype=torch.bool, device=DEVICE)


def _prospects(raw):
    tarot, w = held_tarots(raw), width(raw.cards)
    ok = allowed(raw.cards[:, :w], tarot, num(raw, "forced"))
    can = ok.any(-1)
    if not can.any():
        return nothing(raw)
    row, slot, aim = ok.nonzero().unbind(1)
    short = lambda x: Raw(x.cards[:, :w], x.nums[:, : HOLD.start])  # scoring needs no more than this
    small = Raw(raw.cards[:, :w], raw.nums)
    best = _best(join(short(apply(rows(small, row), tarot[row, slot], aim, slot)), short(small)))
    after = torch.zeros(2, *ok.shape, device=DEVICE)
    after[:, row, slot, aim] = best[:, : len(row)]
    (mean, sure), (mean0, sure0) = after.amax(-1), best[:, len(row) :, None]
    gap = (num(raw, "target") - num(raw, "chips"))[:, None].clamp(min=1)
    ratio = lambda s: (s / gap).clamp(max=1.5).expand_as(can)
    use = torch.stack([ratio(sure0), ratio(sure), (sure0 >= gap).expand_as(can).float(), (sure >= gap).float(), torch.log1p(mean) - torch.log1p(mean0)], -1)
    return use * can[..., None], can
