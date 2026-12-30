"""The network: one for the whole game, about 1.58 million parameters.

During a blind, in the shop and while a pack is open it sees the same things in the same places: the whole deck (in hand, not seen yet, discarded), every
consumable held, levels, money, the Boss, vouchers. What exists only in the shop (the shelf) or only in a blind (points missing, hands left) has columns of
its own, which are 0 elsewhere.

- One trunk turns all of this into one summary.
- One value head estimates the chance of beating each Ante, wherever the player is.
- One head scores using and selling each consumable held, wherever the player is. Choosing anything else means keeping it.
- Playing or discarding cards and choosing something from the shelf are different actions and have a head each.

Given a Scene it says what to do in a blind, given a Stop what to do in the shop. Target cards are not an output; they are chosen by looking one step ahead
with the value head, see lookahead.py."""

from typing import NamedTuple

import torch
from balatro_jokerless import SUITS
from torch import Tensor, nn
from torch.nn.functional import one_hot
from torch.utils._pytree import tree_map

from .consumables import N_PROSPECT, prospects, slots
from .encoding import (
    C, CAND_F, CARDS, DEVICE, FIGHT_F, GLOB, GLOB_F, GRID, ITEM, ITEM_F, LAST_USED, MARK_OF, N_CHOICES, N_DECK, N_HAND, N_HOLD, N_SUB, NUMS, OUTLOOK, SELL_AT,
    SLOT_F, TRIM_OF, USE_AT, WIDE, Raw, by_width, compiled, dark_rows, features, guessed, reshaped, rows, sense, width,
)  # fmt: skip
from .tables import EFFECT, H, HIDDEN, KEYS, N_LEVELS, PAD, PLANET_HAND, T, TAROTS

BLOCKED = -1e9
USE, SELL = 10, 20  # what to do in a blind is a number: 0 play, 1 discard, USE + i use the consumable in slot i, SELL + i sell it

# ---------------------------------------------------------------- inputs


class Stop(NamedTuple):
    """Shop, pack and blind-choice positions, see encoding.shop_digits."""

    glob: Tensor  # n × GLOB_F
    item: Tensor  # n × N_CHOICES × ITEM_F
    valid: Tensor  # n × N_CHOICES
    cards: Tensor  # n × deck, as codes, the suits renumbered by how many cards they have
    held: Tensor  # slot_facts, then how many cards were dealt; those come first in cards


class Scene(NamedTuple):
    """Blind positions."""

    cards: Tensor  # n × (hand + not seen + discarded), the suits renumbered as in Features
    place: Tensor  # the same shape: place of the card's suit in the whole deck, 4 for cards without a suit
    hand: Tensor  # n × places × face
    cand: Tensor
    valid: Tensor
    can_discard: Tensor
    glob: Tensor  # n × WHOLE_F
    slots: Tensor  # n × N_HOLD × TOKEN_F, what each consumable slot holds
    now: Tensor  # n × N_HOLD × NOW_F, what using it now would do
    can: Tensor  # n × (2 × N_HOLD), can it be used, can it be sold


WHOLE_F = GLOB_F + FIGHT_F + 1  # the last column says that a blind is being played
TOKEN_F, NOW_F = len(KEYS) + 6 + 4, N_PROSPECT + 3
_SUIT4, _RANK13 = CARDS[:, :4], CARDS[:, 4:17]
_HAND_OF = torch.tensor([N_LEVELS, *(H[PLANET_HAND[k]] if k in PLANET_HAND else N_LEVELS for k in KEYS)], device=DEVICE)  # held card → hand type it levels up
_TURNS = torch.tensor([-1, *(EFFECT[k][1] if k in T and EFFECT[k][0] == "suit" else -1 for k in KEYS)], device=DEVICE)  # held card → suit it changes cards to


def tokens(facts, glob):
    """Each held card as a row of numbers. facts: n × N_HOLD × SLOT_F."""
    key, price, share, boss, place, _ = facts.unbind(-1)
    key = key.long()
    of = lambda cols: nn.functional.pad(glob[:, cols], (0, 1)).gather(1, _HAND_OF[key])
    there = (key > 0).float()
    return torch.cat([
        one_hot(key, len(KEYS) + 1)[..., 1:].float(), torch.stack([there, price / 3, of(GLOB["levels"]), of(GLOB["times"]), share, boss], -1),
        one_hot(((place + 1) * there).long(), 5)[..., 1:].float(),
    ], -1)  # fmt: skip


def refreshed(raw):
    """The columns of outlook during a blind, with everything about the deck and the slots worked out again: when looking ahead, cards have changed.
    Returns them, the place of each suit in the whole deck, and the facts about each slot."""
    glob, cards, nums = raw.nums[:, OUTLOOK], raw.cards, raw.nums
    suits, size = _SUIT4[cards].sum(1), (cards < HIDDEN).sum(1, keepdim=True).float()
    order = suits.argsort(dim=1, descending=True, stable=True)
    place, boss = order.argsort(dim=1), nums[:, NUMS.index("boss_suit")].long()
    named = torch.where(boss >= 0, place.gather(1, boss.clamp(min=0)[:, None])[:, 0], 4)
    facts = slots(raw)
    key = facts[..., 0].long()
    turn = _TURNS[key]
    share, rank = (suits / 13 - 1).gather(1, turn.clamp(min=0)), place.gather(1, turn.clamp(min=0)).float()
    facts = torch.cat([facts[..., :2], torch.where(turn >= 0, share, 0.0)[..., None], facts[..., 3:4], torch.where(turn >= 0, rank, facts[..., 4])[..., None], facts[..., 5:]], -1)
    known = [
        one_hot(key, len(KEYS) + 1)[..., 1 : 1 + len(TAROTS)].sum(1).float(), nums[:, NUMS.index("room"), None] / 2, one_hot(nums[:, LAST_USED].long(), len(KEYS) + 1)[:, 1:].float(),
        suits.gather(1, order) / 13 - 1, _RANK13[cards].sum(1) / 4 - 1, MARK_OF[cards].sum(1) / 4, size / 52 - 1,
    ]  # fmt: skip
    return torch.cat([glob[:, : GLOB["held"].start], *known, glob[:, GLOB["scale"]], TRIM_OF[cards].sum(1) / 4, one_hot(named, 5)[:, :4].float(), glob[:, GLOB["owned"].start :]], 1), place, facts


def scene(raw, seen, use, can):
    """Everything the network needs for a blind. seen: encoding.Features; use, can: consumables.prospects."""
    glob, place, facts = refreshed(raw)
    there = facts[..., 0] > 0
    plain = (raw.cards < HIDDEN) & (C["stone"][raw.cards] == 0)
    ready = can | (facts[..., 5] > 0)
    now = torch.cat([use, torch.zeros_like(facts[..., :1]), ready[..., None].float(), there[..., None].float()], -1)
    return Scene(
        seen.cards, torch.where(plain, place.gather(1, C["suit"][raw.cards]), 4), seen.hand, seen.cand, seen.valid, seen.can_discard,
        torch.cat([glob, seen.glob, torch.ones_like(glob[:, :1])], 1), tokens(facts, glob), now, torch.cat([ready, there], 1),
    )  # fmt: skip


class Packed(NamedTuple):
    """Blind positions with the prospects of the held cards, about 2 KB each. A Scene takes 50 KB, so samples are kept like this and opened when needed."""

    cards: Tensor
    nums: Tensor
    use: Tensor
    can: Tensor
    maybe: Tensor | None = None

    def raw(self):
        return Raw(self.cards.long(), self.nums, self.maybe)

    def open(self):
        return scene(self.raw(), sense(self.raw()), self.use, self.can)

    def parts(self):
        """Split by hand size, see encoding.by_width."""
        return [(i, self if i is None else Packed(x.cards, x.nums, self.use[i], self.can[i], x.maybe)) for i, x in by_width(self.raw())]

    def wide(self):
        """With 16 places in hand, so that all samples can be kept together."""
        cards, maybe = reshaped(self.cards, self.maybe, WIDE)
        return self._replace(cards=cards, maybe=maybe)


def pack(raw):
    return Packed(raw.cards.int(), raw.nums, *prospects(raw), raw.maybe)


# ---------------------------------------------------------------- outputs

N_MORE = GRID[WIDE].n - N_SUB  # ways to select that exist only with more than 8 cards in hand
N_USUAL = 2 * N_SUB + 2 * N_HOLD  # actions otherwise: play or discard in 218 ways, use or sell each slot


def stretch(x, n):
    """Fill the last dimension up to n columns with impossible actions."""
    return x if x.shape[-1] == n else nn.functional.pad(x, (0, n - x.shape[-1]), value=BLOCKED)


def named(kind):
    """0 play, 1 discard, then use slot 0, 1, 2, then sell slot 0, 1, 2 → the numbers the game takes, see USE."""
    return torch.where(kind < 2, kind, torch.where(kind < 2 + N_HOLD, USE + kind - 2, SELL + kind - 2 - N_HOLD))


def what(act):
    """Column of Moves.joint → (kind, sub): what to do, and which way to select cards (encoding.PICKS)."""
    more = act - N_USUAL
    kind = named(torch.where(act < 2 * N_SUB, act // N_SUB, act - 2 * N_SUB + 2))
    return torch.where(more < 0, kind, more // N_MORE), torch.where(more < 0, act % N_SUB, N_SUB + more % N_MORE)


class View(NamedTuple):
    """The value, Ante by Ante."""

    chance: Tensor  # n × 8, chance of beating each Ante; 1 for those already beaten
    logit: Tensor
    ahead: Tensor  # n × 8, 1 for Antes still to be beaten; only these are learned


class Moves(NamedTuple):
    """What to do in a blind, as log probabilities."""

    kind: Tensor  # n × 2, play or discard
    sub: Tensor  # n × 2 × ways, which cards, given that
    value: Tensor
    use: Tensor  # n × (2 × N_HOLD), use or sell each slot
    view: View

    def joint(self):
        """Log probability of every action. The ways that exist only with more than 8 cards come last."""
        both = self.kind[..., None] + self.sub
        more = [stretch(both[..., N_SUB:], N_MORE).flatten(1)] if both.shape[-1] > N_SUB else []
        return torch.cat([both[..., :N_SUB].flatten(1), self.use, *more], 1)

    def entropy(self):
        h = lambda x: -(x.exp() * x.clamp(min=-50)).sum(-1)
        return h(torch.cat([self.kind, self.use], 1)) + (self.kind.exp() * h(self.sub)).sum(-1)

    def greedy(self):
        kind = torch.cat([self.kind, self.use], 1).argmax(1)
        return named(kind), self.sub[torch.arange(len(kind)), kind.clamp(max=1)].argmax(1)


class Choice(NamedTuple):
    """What to do in the shop."""

    logp: Tensor  # n × N_CHOICES
    value: Tensor
    view: View

    def joint(self):
        return self.logp

    def entropy(self):
        return -(self.logp.exp() * self.logp.clamp(min=-50)).sum(-1)


def together(parts):
    """Put results that were computed by hand size back in order. parts: [(row numbers, Moves)]."""
    if parts[0][0] is None:
        return parts[0][1]
    back, most = torch.cat([i for i, _ in parts]).argsort(), max(out.sub.shape[-1] for _, out in parts)
    return tree_map(lambda *xs: torch.cat(xs)[back], *(out._replace(sub=stretch(out.sub, most)) for _, out in parts))


# ---------------------------------------------------------------- the network


class Foresight(nn.Module):
    """The value head: chance of beating each Ante, given what the player has now. `worth` says what beating each is worth; the value is the weighted sum,
    Antes already beaten included. With all weight on the last one the other outputs pay nothing and only help the trunk to understand the position."""

    def __init__(self, n_in, d, goal=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.ReLU(), nn.Linear(d, goal))
        self.register_buffer("worth", torch.zeros(goal))

    def forward(self, x, ante):
        """ante: n × 8, 1 in the column of the current Ante."""
        logit, ahead = self.net(x), ante.cumsum(1)
        chance = torch.where(ahead > 0, logit.sigmoid(), 1.0)
        return chance @ self.worth, View(chance, logit, ahead)


def mlp(n_in, d, n_out):
    return nn.Sequential(nn.Linear(n_in, d), nn.ReLU(), nn.Linear(d, n_out))


_ORDER = list(range(N_CHOICES))  # shop options in their usual order, with the scores for using and selling taken from the shared head
for _i in range(N_HOLD):
    _ORDER[USE_AT[_i]], _ORDER[SELL_AT[_i]] = N_CHOICES + _i, N_CHOICES + N_HOLD + _i
_ORDER = torch.tensor(_ORDER, device=DEVICE)
_SHELF = torch.tensor([i not in (*USE_AT, *SELL_AT) for i in range(N_CHOICES)], device=DEVICE)


class OneNet(nn.Module):
    """d: how wide each card or item becomes; hidden, z: the two layers of the trunk; head: width of the heads."""

    def __init__(self, d=128, hidden=512, z=384, head=128):
        super().__init__()
        self.d, face = d, CARDS.shape[1]
        self.card, self.slot, self.item = mlp(face + len(SUITS), d, d), mlp(TOKEN_F, d, d), mlp(ITEM_F, d, d)
        self.trunk = nn.Sequential(nn.Linear(10 * d + WHOLE_F, hidden), nn.ReLU(), nn.Linear(hidden, z), nn.ReLU())
        self.taken, self.kept = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.state, self.feat = nn.Linear(z, d), nn.Linear(CAND_F, d, bias=False)
        self.action_type = nn.Parameter(torch.randn(2, 1, d) / d**0.5)
        self.mid, self.sub = nn.Linear(d, d), nn.Linear(d, 1)
        self.kind = mlp(z + 3 * d, head, 1)  # play or discard
        self.keep = mlp(z + d + NOW_F, head, 2)  # one held card: use it, sell it. The same in blinds, shops and packs
        self.pick = mlp(z + d, head, 1)  # one thing from the shelf or the pack; also reroll and leave
        self.far = Foresight(z + 4 * d, head)
        with torch.no_grad():
            for last in (self.sub, self.kind[-1], self.keep[-1], self.pick[-1]):  # start with nearly even chances
                last.weight.mul_(0.01)
                last.bias.zero_()

    def look(self, piles, held, there, shelf, on, glob):
        """The trunk. piles: hand, not seen, discarded, each as (cards, which places are filled) or None; shelf, on: things on the shelf, and which there are."""
        parts, none = [], glob.new_zeros(len(glob), 2 * self.d)
        for pile, usual in zip(piles, (8, 52, 52)):
            if pile is None:
                parts.append(none)
                continue
            total, n = (pile[0] * pile[1][..., None]).sum(1), pile[1].sum(1, keepdim=True)
            parts += [total / usual, total / n.clamp(min=1)]
        there = there[..., None].float()
        parts += [(held * there).sum(1) / 2, (held * there).amax(1)]
        parts += [none] if shelf is None else [(shelf * on[..., None]).sum(1) / on.sum(1, keepdim=True).clamp(min=1), (shelf * on[..., None]).amax(1)]
        return self.trunk(torch.cat([*parts, glob], 1))

    def forward(self, x):
        return self.fight(x) if isinstance(x, Scene) else self.trade(x)

    def fight(self, x: Scene) -> Moves:
        w = width(x.cards)
        SUBS = GRID[w].subs
        faces = torch.cat([torch.cat([x.hand, CARDS[x.cards[:, w:]]], 1), one_hot(x.place, 5)[..., :4].float()], -1)
        cards, on = self.card(faces), x.cards < PAD
        piles = list(zip(cards.split([w, N_DECK, N_DECK], 1), on.split([w, N_DECK, N_DECK], 1)))
        held = self.slot(x.slots)
        z = self.look(piles, held, x.slots[..., len(KEYS)] > 0, None, None, x.glob)

        hand = piles[0][0] * piles[0][1][..., None]
        sets = SUBS @ self.taken(hand) + (1 - SUBS) @ self.kept(hand) + self.state(z)[:, None]
        h = torch.relu(self.mid(torch.relu(sets[:, None] + self.feat(x.cand.float()) + self.action_type)))
        valid = x.valid[:, None] & torch.stack([torch.ones_like(x.can_discard), x.can_discard], 1)[..., None]
        sub = self.sub(h)[..., 0].masked_fill(~x.valid[:, None], BLOCKED).log_softmax(-1)
        weight = valid[..., None].float()  # "play or discard" and the value see a summary of all plays and all discards
        mean, peak = (h * weight).sum(2) / weight.sum(2).clamp(min=1), (h * weight).amax(2)
        near = lambda t: torch.cat([z[:, None].expand(-1, t.shape[1], -1), t], -1)
        kind = self.kind(near(torch.cat([mean, peak, self.action_type[:, 0].expand(len(z), -1, -1)], -1)))[..., 0]
        kind = torch.stack([kind[:, 0], kind[:, 1].masked_fill(~x.can_discard, BLOCKED)], 1)
        use = self.keep(near(torch.cat([held, x.now], -1))).transpose(1, 2).flatten(1).masked_fill(~x.can, BLOCKED)
        kind, use = torch.cat([kind, use], 1).log_softmax(-1).split([2, 2 * N_HOLD], 1)
        value, view = self.far(torch.cat([z, mean.flatten(1), peak.flatten(1)], 1), x.glob[:, GLOB["ante"]])
        return Moves(kind, sub, value, use, view)

    def trade(self, x: Stop) -> Choice:
        cards, glob = x.cards.long(), torch.cat([x.glob, x.glob.new_zeros(len(x.glob), WHOLE_F - GLOB_F)], 1)
        facts, dealt = x.held[:, :-1].unflatten(1, (N_HOLD, SLOT_F)), x.held[:, -1:]
        look, there = CARDS[cards], cards < PAD
        faces, mine = self.card(torch.cat([look, look[..., :4]], -1)), torch.arange(cards.shape[1], device=cards.device) < dealt
        held, items = self.slot(tokens(facts, x.glob)), self.item(x.item)
        z = self.look([(faces, there & mine), (faces, there & ~mine), None], held, facts[..., 0] > 0, items, x.valid & _SHELF, glob)

        near = lambda t: torch.cat([z[:, None].expand(-1, t.shape[1], -1), t], -1)
        can, gain = torch.stack([x.valid[:, USE_AT], x.valid[:, SELL_AT]], -1).float(), x.item[:, USE_AT, ITEM["gain"].start]
        now = torch.cat([torch.zeros_like(can[..., :1]).expand(-1, -1, N_PROSPECT), gain[..., None], can], -1)
        score = torch.cat([self.pick(near(items))[..., 0], self.keep(near(torch.cat([held, now], -1))).transpose(1, 2).flatten(1)], 1)[:, _ORDER]
        value, view = self.far(torch.cat([z, z.new_zeros(len(z), 4 * self.d)], 1), x.glob[:, GLOB["ante"]])
        return Choice(score.masked_fill(~x.valid, BLOCKED).log_softmax(-1), value, view)


def load(state):
    """A network from its saved parameters, of whatever size they are."""
    d, hidden, z, head = state["mid.weight"].shape[0], state["trunk.0.weight"].shape[0], state["trunk.2.weight"].shape[0], state["pick.0.weight"].shape[0]
    net = OneNet(d, hidden, z, head).to(DEVICE)
    net.load_state_dict(state)
    return net


def size(net):
    return sum(p.numel() for p in net.parameters())


# ---------------------------------------------------------------- running it on blinds

_decide = compiled(lambda x, net: net(scene(x.raw(), features(x.raw()), x.use, x.can)))
_judge = compiled(lambda x, net: net(x))


def decide(x, net):
    """What the network does in these blinds (Packed → Moves), for playing. Hidden cards and large hands are rare and computed separately."""
    return together([(i, _narrow(part, net) if width(part.cards) == N_HAND else _slow(part, net)) for i, part in x.parts()])


def _slow(x, net, size=128):
    size = 24 if width(x.cards) > 12 else size  # with 16 cards there are 6,884 ways to select
    outs = [net(rows(x, slice(i, i + size)).open()) for i in range(0, len(x.cards), size)]
    return tree_map(lambda *xs: torch.cat(xs), *outs)


def _narrow(x, net):
    out, raw = _decide(x._replace(maybe=None), net), x.raw()
    if not len(i := dark_rows(raw)):
        return out
    dark = _judge(scene(rows(raw, i), guessed(rows(raw, i)), x.use[i], x.can[i]), net)
    return tree_map(lambda a, b: a.index_copy(0, i, b), out, dark)
