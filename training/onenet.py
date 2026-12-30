"""出牌和商店合成一个网络（参数约 158 万）。

以前是两个网络，各看各的、各有各的价值头。同一张正义，出牌网络觉得值 3 分，进了店换一个网络来估，又是另一个数；槽位里的牌该留、该用还是该卖，没有哪一个网络从头管到尾。
这里整局只有一份理解：
- 主干只有一个。盲注里、商店里、拆包时，看的都是同样含义的输入：整副牌（在手里、没见过、弃掉了）、槽位里的每张消耗牌、等级、钱、Boss、优惠券……
  商店里才有的（货架）和盲注里才有的（还差多少分、剩几次出牌弃牌）另占几列，不在场时是 0。
- 价值头只有一个：打过每个底注的机会。
- 槽位里的每张牌，用掉和卖掉由同一组参数打分，不管在哪里；选了别的动作，就是留着。
- 出哪几张牌、货架上买什么，动作本身不同，各有一个打分头。

盲注里多了几样以前做不了的：卖掉槽位里的牌，用愚者、女祭司、皇帝、隐者。星球牌以前进盲注之前会自动用掉，现在也由它决定。

它既当出牌网络用，也当商店网络用：给它 Scene 就回答盲注里怎么打，给它 Stop 就回答店里怎么选，所以采样、考试、挑目标的代码都和以前共用。
"""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from . import encoding
from .encoding import (
    BOSS, BOSS_KINDS, C, CARDS, DEVICE, GRID, H, HIDDEN, HOLD, KEYS, LAST_USED, MARK_OF, N_DECK, N_HOLD, N_LEVELS, N_PLANS, N_SUB, NUMS,
    OLD_GLOBAL_F, OUTLOOK, PAD, SLOT_F, SUITS, T, TRIM_OF, Raw, decks, one_hot, rows, width,
)  # fmt: skip
from .models import BLOCKED, CAND_F, CARD_F, GLOBAL_F, N_MORE, Foresight, View, stretch
from .runner import PLANET_HAND, SELL, USE
from .shopnet import (
    ANTE_COLS, GAIN_COL, GHOST_GLOB_F, GLOB_F, ITEM_F, MID_GLOB_F, N_CHOICES, OLD_GLOB_F, SELL_AT, USE_AT, Choice, by_count, outlook,
)  # fmt: skip
from .tarot import AIMED, EFFECT, USELESS, options, search

# ---------------------------------------------------------------- 输入：处理器上的部分


def slot_facts(o, suits, boss_suit):
    """每个槽位里是什么，N_HOLD × SLOT_F 个数：哪张牌（KEYS 的编号加 1，空的全是 0）、卖几元；改花色的塔罗牌再记那种花色占牌组几成、是不是 Boss 点名的、排第几多；最后是不用选目标的牌现在能不能用。"""
    out, place = [0.0] * (N_HOLD * SLOT_F), by_count(suits)
    if len(o["consumables"]) > N_HOLD:
        raise NotImplementedError(f"槽位里有 {len(o['consumables'])} 张牌，最多只看 {N_HOLD} 张")
    for i, (key, price) in enumerate(o["consumables"]):
        what, suit = EFFECT[key][:2] if key in T else ("planet", None)
        turned = what == "suit"
        free = key not in AIMED and key not in USELESS and not (key == "c_fool" and o["last_used"] in (None, "c_fool"))
        out[i * SLOT_F : (i + 1) * SLOT_F] = (
            KEYS.index(key) + 1, price, suits[suit] / 13 - 1 if turned else 0, float(turned and suit == boss_suit), place[suit] if turned else -1, float(free),
        )  # fmt: skip
    return out


def _each(obs):
    """每个局面和它的牌组构成（decks 的一行）。"""
    return zip(obs, *(x.tolist() for x in decks(obs)))


def digits(obs):
    """encoding.digits 后面接上三段：槽位、最近用过哪张、和商店里一样的全局输入。"""
    cards, nums, maybe = encoding.digits(obs)
    more = np.zeros((len(obs), N_HOLD * SLOT_F + 1 + GLOB_F), np.float32)
    for j, (o, *whole) in enumerate(_each(obs)):
        last = o["last_used"]
        more[j] = *slot_facts(o, whole[0], BOSS[o["blinds"][2]][1]), KEYS.index(last) + 1 if last in KEYS else 0, *outlook(o, *whole)
    return cards, np.concatenate([nums, more], 1), maybe


def shop_facts(obs):
    """商店局面多带的一段（Stop.held）：槽位，加上拆包时发了几张手牌。发的牌排在 cards 的最前面。"""
    return np.array([[*slot_facts(o, whole[0], BOSS[o["blinds"][2]][1]), len(o["hand"])] for o, *whole in _each(obs)], np.float32).reshape(-1, N_HOLD * SLOT_F + 1)


class Stop(NamedTuple):
    """一批商店决策。前四项和 shopnet.Visit 一样，所以旧的商店网络也看得懂。"""

    glob: Tensor
    item: Tensor
    valid: Tensor
    cards: Tensor
    held: Tensor  # 见 shop_facts


def trimmed(raw):
    """去掉后面三段，变回两个旧网络看的样子。"""
    return Raw(raw.cards, raw.nums[:, : HOLD.start], raw.maybe)


# ---------------------------------------------------------------- 输入：显卡上的部分

_SUIT4, _RANK13 = CARDS[:, :4], CARDS[:, 4:17]
HAND_OF = torch.tensor([N_LEVELS, *(N_LEVELS if k in T else H[PLANET_HAND[k]] for k in KEYS)], device=DEVICE)  # 槽位里的牌 → 升哪种牌型，不是星球牌的指到最后一列空的
_TURNS = torch.tensor([-1, *(EFFECT[k][1] if k in T and EFFECT[k][0] == "suit" else -1 for k in KEYS)], device=DEVICE)  # 槽位里的牌 → 把牌改成哪种花色
_IS_AIMED = torch.tensor([False, *(k in AIMED for k in KEYS)], device=DEVICE)
_HELD_AT = OLD_GLOB_F  # 全局输入里从这一列起依次是：手里每种塔罗牌几张、空几格、最近用过哪张、各花色、各点数、各强化、总张数
_OPEN_AT = OLD_GLOBAL_F + len(BOSS_KINDS) - 5 + 8  # 旧的盲注输入里“哪些牌型不能再得分”从第几列起
FIGHT_COLS = [*range(12, 31), *range(39, OLD_GLOBAL_F), *range(_OPEN_AT, _OPEN_AT + N_LEVELS + 3), *range(GLOBAL_F - N_PLANS + 1 - 3, GLOBAL_F - N_PLANS)]  # 只有盲注里才有的列：差多少分、剩几次、手里和牌库各有什么……
_FIGHT = torch.tensor(FIGHT_COLS, device=DEVICE)
WHOLE_F = GLOB_F + len(FIGHT_COLS) + 1  # 最后一列标出“正在打”
TOKEN_F, NOW_F = len(KEYS) + 6 + 4, 8


class Scene(NamedTuple):
    """一批出牌局面，合成的网络在盲注里看到的样子。"""

    cards: Tensor  # n × (手牌 + 没见过的 + 弃牌堆)，花色按手里的多少重新编号，和 Features 一样
    place: Tensor  # 同样大小，每张牌的花色在整副牌里排第几多，没有花色的是 4
    hand: Tensor  # n × 手牌 × 牌面
    cand: Tensor
    valid: Tensor
    can_discard: Tensor
    glob: Tensor  # n × WHOLE_F
    slots: Tensor  # n × N_HOLD × TOKEN_F，每个槽位里是什么
    now: Tensor  # n × N_HOLD × NOW_F，现在用它会怎样
    can: Tensor  # n × (2 × N_HOLD)，能不能用、能不能卖


def tokens(facts, glob):
    """每个槽位里的牌写成一行数。facts 是 n × N_HOLD × SLOT_F，见 slot_facts。"""
    key, price, share, boss, place, _ = facts.unbind(-1)
    key = key.long()
    of = lambda cols: nn.functional.pad(glob[:, cols], (0, 1)).gather(1, HAND_OF[key])
    there = (key > 0).float()
    return torch.cat([
        one_hot(key, len(KEYS) + 1)[..., 1:].float(),
        torch.stack([there, price / 3, of(slice(0, N_LEVELS)), of(slice(N_LEVELS, 2 * N_LEVELS)), share, boss], -1),
        one_hot(((place + 1) * there).long(), 5)[..., 1:].float(),
    ], -1)  # fmt: skip


def refreshed(raw):
    """盲注里的全局输入，和牌组、槽位有关的列按现在的牌重算一遍：往后看一步时，牌已经改了。返回它、每种花色在整副牌里排第几多、每个槽位的几个数（见 slot_facts）。"""
    glob, cards, nums = raw.nums[:, OUTLOOK], raw.cards, raw.nums
    suits, size = _SUIT4[cards].sum(1), (cards < HIDDEN).sum(1, keepdim=True).float()
    order = suits.argsort(dim=1, descending=True, stable=True)
    place = order.argsort(dim=1)
    last, boss = nums[:, LAST_USED].long(), nums[:, NUMS.index("boss_suit")].long()
    named = torch.where(boss >= 0, place.gather(1, boss.clamp(min=0)[:, None])[:, 0], 4)
    facts = nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F))
    turn = _TURNS[facts[..., 0].long()]  # 槽位里的牌改成哪种花色
    share, rank = (suits / 13 - 1).gather(1, turn.clamp(min=0)), place.gather(1, turn.clamp(min=0)).float()
    facts = torch.cat([facts[..., :2], torch.where(turn >= 0, share, 0.0)[..., None], facts[..., 3:4], torch.where(turn >= 0, rank, facts[..., 4])[..., None], facts[..., 5:]], -1)
    fresh = [
        nums[:, encoding.HELD], nums[:, NUMS.index("room"), None] / 2, one_hot(last, len(KEYS) + 1)[:, 1:].float(),
        suits.gather(1, order) / 13 - 1, _RANK13[cards].sum(1) / 4 - 1, MARK_OF[cards].sum(1) / 4, size / 52 - 1,
    ]  # fmt: skip
    return torch.cat([glob[:, :_HELD_AT], *fresh, glob[:, MID_GLOB_F : MID_GLOB_F + 1], TRIM_OF[cards].sum(1) / 4, one_hot(named, 5)[:, :4].float(), glob[:, GHOST_GLOB_F:]], 1), place, facts


def scene(raw, seen, use, can):
    """encoding.features 算好的 seen 加上这里要的。use、can 是每种塔罗牌的前景（tarot.pack），按种类排，这里换成按槽位排。"""
    glob, place, facts = refreshed(raw)
    key = facts[..., 0].long()
    plain = (raw.cards < HIDDEN) & (C["stone"][raw.cards] == 0)
    match = (key[:, :, None] - 1 == options(raw)[:, None]) & _IS_AIMED[key][..., None]  # 第几个槽位里是第几种
    ready = (match & can[:, None]).any(-1) | (facts[..., 5] > 0)
    now = torch.cat([match.float() @ use[..., -5:], torch.zeros_like(facts[..., :1]), ready[..., None].float(), (key > 0)[..., None].float()], -1)
    return Scene(
        seen.cards, torch.where(plain, place.gather(1, C["suit"][raw.cards]), 4), seen.hand, seen.cand, seen.valid, seen.can_discard,
        torch.cat([glob, seen.glob[:, _FIGHT], torch.ones_like(glob[:, :1])], 1), tokens(facts, glob), now, torch.cat([ready, key > 0], 1),
    )  # fmt: skip


# ---------------------------------------------------------------- 输出

N_HAND_ACTS = 2 * N_SUB + 2 * N_HOLD  # 平时有几种动作：出牌、弃牌各 218 种选法，每个槽位用掉、卖掉


def named(kind):
    """0 出牌、1 弃牌、2 起是用掉第几个槽位、再往后是卖掉第几个 → 对局那边认的写法，见 runner.USE。"""
    return torch.where(kind < 2, kind, torch.where(kind < 2 + N_HOLD, USE + kind - 2, SELL + kind - 2 - N_HOLD))


def what(act):
    """动作编号（Moves.joint 的第几列）→ (kind, sub)，和 models.what 一样，只是后几种按槽位算。"""
    more = act - N_HAND_ACTS
    kind = named(torch.where(act < 2 * N_SUB, act // N_SUB, act - 2 * N_SUB + 2))
    return torch.where(more < 0, kind, more // N_MORE), torch.where(more < 0, act % N_SUB, N_SUB + more % N_MORE)


class Moves(NamedTuple):
    """盲注里怎么打。内容和 models.Output 一样，use 是 n × 6：用掉、卖掉每个槽位里的牌。"""

    kind: Tensor
    sub: Tensor
    value: Tensor
    use: Tensor
    view: View | None = None

    def joint(self):
        """整个动作的对数概率。手牌超过 8 张时多出来的选法接在最后。"""
        both = self.kind[..., None] + self.sub
        more = [stretch(both[..., N_SUB:], N_MORE).flatten(1)] if both.shape[-1] > N_SUB else []
        return torch.cat([both[..., :N_SUB].flatten(1), self.use, *more], 1)

    def top(self):
        return torch.cat([self.kind, self.use], 1)

    def entropy(self):
        h = lambda x: -(x.exp() * x.clamp(min=-50)).sum(-1)
        return h(self.top()) + (self.kind.exp() * h(self.sub)).sum(-1)

    def greedy(self):
        kind = self.top().argmax(1)
        return named(kind), self.sub[torch.arange(len(kind)), kind.clamp(max=1)].argmax(1)


@torch.no_grad()
def aim(net, raw, kind, sub, heat=0.0, sees=lambda raw: raw):
    """要用掉的牌，由 net 的价值头挑目标（tarot.search）；不用选目标的、卖掉的，sub 写成 -1。sees 是把局面写成 net 看得懂的样子，请旧网络来挑时用 trimmed。"""
    act = (kind >= USE).nonzero()[:, 0]
    if len(act):
        slot = raw.nums[:, HOLD].unflatten(1, (N_HOLD, SLOT_F))[act, kind[act] % USE, 0].long()
        sub, go = sub.clone(), _IS_AIMED[slot] & (kind[act] < SELL)
        sub[act] = -1
        if go.any():
            i = act[go]
            sub[i] = search(net, sees(rows(raw, i)), slot[go][:, None] - 1, heat)[0][:, 0]
    return sub


# ---------------------------------------------------------------- 网络

_ORDER = list(range(N_CHOICES))  # 商店的格子次序不变：槽位的“用掉”“卖掉”那几格从共用的打分头里取
for _i in range(N_HOLD):
    _ORDER[USE_AT[_i]], _ORDER[SELL_AT[_i]] = N_CHOICES + _i, N_CHOICES + N_HOLD + _i
_ORDER = torch.tensor(_ORDER, device=DEVICE)
_SHELF = torch.tensor([i not in (*USE_AT, *SELL_AT) for i in range(N_CHOICES)], device=DEVICE)


def mlp(n_in, d, n_out):
    return nn.Sequential(nn.Linear(n_in, d), nn.ReLU(), nn.Linear(d, n_out))


class OneNet(nn.Module):
    """d 是每样东西先各自变成多宽，hidden、z 是主干两层多宽，head 是打分头多宽。"""

    def __init__(self, d=128, hidden=512, z=384, head=128, goal=8):
        super().__init__()
        self.d = d
        self.card, self.slot, self.item = mlp(CARD_F + len(SUITS), d, d), mlp(TOKEN_F, d, d), mlp(ITEM_F, d, d)
        self.trunk = nn.Sequential(nn.Linear(10 * d + WHOLE_F, hidden), nn.ReLU(), nn.Linear(hidden, z), nn.ReLU())
        self.taken, self.kept = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.state, self.feat = nn.Linear(z, d), nn.Linear(CAND_F, d, bias=False)
        self.action_type = nn.Parameter(torch.randn(2, 1, d) / d**0.5)
        self.mid, self.sub = nn.Linear(d, d), nn.Linear(d, 1)
        self.kind = mlp(z + 3 * d, head, 1)  # 出还是弃
        self.keep = mlp(z + d + NOW_F, head, 2)  # 槽位里的一张：用掉、卖掉。盲注、商店、拆包共用
        self.pick = mlp(z + d, head, 1)  # 货架上、包里的一样，也包括刷新、离店
        self.far = Foresight(z + 4 * d, head, goal)
        with torch.no_grad():
            for last in (self.sub, self.kind[-1], self.keep[-1], self.pick[-1]):  # 开头接近均匀地乱选
                last.weight.mul_(0.01)
                last.bias.zero_()

    def look(self, piles, slots, there, shelf, on, glob):
        """主干。piles 是三堆牌（手里、没见过、弃掉），各是 (每张牌的样子, 哪些位置有牌) 或 None；shelf、on 是货架上的东西和哪些格子有。"""
        parts, none = [], glob.new_zeros(len(glob), 2 * self.d)
        for pile, usual in zip(piles, (8, 52, 52)):
            if pile is None:
                parts.append(none)
                continue
            total, n = (pile[0] * pile[1][..., None]).sum(1), pile[1].sum(1, keepdim=True)
            parts += [total / usual, total / n.clamp(min=1)]
        there = there[..., None].float()
        parts += [(slots * there).sum(1) / 2, (slots * there).amax(1)]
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
        slots = self.slot(x.slots)
        z = self.look(piles, slots, x.slots[..., len(KEYS)] > 0, None, None, x.glob)

        hand = piles[0][0] * piles[0][1][..., None]
        sets = SUBS @ self.taken(hand) + (1 - SUBS) @ self.kept(hand) + self.state(z)[:, None]
        h = torch.relu(self.mid(torch.relu(sets[:, None] + self.feat(x.cand.float()) + self.action_type)))
        valid = x.valid[:, None] & torch.stack([torch.ones_like(x.can_discard), x.can_discard], 1)[..., None]
        sub = self.sub(h)[..., 0].masked_fill(~x.valid[:, None], BLOCKED).log_softmax(-1)
        weight = valid[..., None].float()
        mean, peak = (h * weight).sum(2) / weight.sum(2).clamp(min=1), (h * weight).amax(2)
        near = lambda t: torch.cat([z[:, None].expand(-1, t.shape[1], -1), t], -1)
        kind = self.kind(near(torch.cat([mean, peak, self.action_type[:, 0].expand(len(z), -1, -1)], -1)))[..., 0]
        kind = torch.stack([kind[:, 0], kind[:, 1].masked_fill(~x.can_discard, BLOCKED)], 1)
        use = self.keep(near(torch.cat([slots, x.now], -1))).transpose(1, 2).flatten(1).masked_fill(~x.can, BLOCKED)
        kind, use = torch.cat([kind, use], 1).log_softmax(-1).split([2, 2 * N_HOLD], 1)
        value, view = self.far(torch.cat([z, mean.flatten(1), peak.flatten(1)], 1), x.glob[:, ANTE_COLS], None)
        return Moves(kind, sub, value, use, view)

    def trade(self, x: Stop) -> Choice:
        cards, glob = x.cards.long(), torch.cat([x.glob, x.glob.new_zeros(len(x.glob), WHOLE_F - GLOB_F)], 1)
        facts, dealt = x.held[:, :-1].unflatten(1, (N_HOLD, SLOT_F)), x.held[:, -1:]
        look, there = CARDS[cards], cards < PAD
        faces, mine = self.card(torch.cat([look, look[..., :4]], -1)), torch.arange(cards.shape[1], device=cards.device) < dealt  # 店里没有“按手里多少”的次序，两份花色一样
        slots, items = self.slot(tokens(facts, x.glob)), self.item(x.item)
        z = self.look([(faces, there & mine), (faces, there & ~mine), None], slots, facts[..., 0] > 0, items, x.valid & _SHELF, glob)

        near = lambda t: torch.cat([z[:, None].expand(-1, t.shape[1], -1), t], -1)
        can, gain = torch.stack([x.valid[:, USE_AT], x.valid[:, SELL_AT]], -1).float(), x.item[:, USE_AT, GAIN_COL]
        now = torch.cat([torch.zeros_like(can[..., :1]).expand(-1, -1, NOW_F - 3), gain[..., None], can], -1)
        score = torch.cat([self.pick(near(items))[..., 0], self.keep(near(torch.cat([slots, now], -1))).transpose(1, 2).flatten(1)], 1)[:, _ORDER]
        value, view = self.far(torch.cat([z, z.new_zeros(len(z), 4 * self.d)], 1), x.glob[:, ANTE_COLS], None)
        return Choice(score.masked_fill(~x.valid, BLOCKED).log_softmax(-1), value, view)


def load(state):
    """按存档里的样子建网络，再装进去。"""
    d, hidden, z, head = state["mid.weight"].shape[0], state["trunk.0.weight"].shape[0], state["trunk.2.weight"].shape[0], state["pick.0.weight"].shape[0]
    net = OneNet(d, hidden, z, head, len(state["far.worth"])).to(DEVICE)
    net.load_state_dict(state)
    return net


def size(net):
    return sum(p.numel() for p in net.parameters())
