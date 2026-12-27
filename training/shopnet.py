"""商店网络（Build）：每次从“买哪张明牌、开哪个卡包、刷新货架、离店……”里选一个；拆包时选拿哪一张。

它只看公开信息：各牌型等级和打过的次数、钱、下一个盲注、本底注的 Boss、货架和价格、槽位里的牌、牌组的构成。
没有告诉它哪种星球、哪张塔罗牌更值钱，也没有存钱或买东西的奖励，全靠最后有没有打过 Boss 自己学。
goods 是商店里开放到哪一类：0 只有星球牌，1 加上塔罗牌，2 再加上标准包（里面是游戏牌），3 再加上幻灵包。列数少的旧策略补 0 后，原有选项之间的比例不变。
"""

import math
from functools import cache
from typing import NamedTuple

import numpy as np
import torch
from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS
from torch import Tensor, nn

from .encoding import BOSS, BOSS_KINDS, CODE, DEVICE, N_DECK, PAD, PER_SUIT, SLOTS, TAROTS, H, T, decks, table
from .models import Foresight, Mix, View
from .runner import PLANET_HAND
from .spectral import CHOSEN, GHOSTS, GROW, RANDOM, SPECTRAL, aim_ghosts
from .tarot import AIMED, EFFECT, USELESS, aim_packs

N_SHELF, N_PACKS, N_PICKS, N_HELD = 4, 2, 5, 2
# 商店：即买即用 4 格、卡包 2 格、刷新、离店，然后是买下留着 4 格、用掉槽位里的 2 格、卖掉 2 格。拆包：前 5 格是包里的牌，第 6 格是不要了
N_CHOICES = N_SHELF + N_PACKS + 2 + N_SHELF + 2 * N_HELD
KINDS = {"buy_and_use": 0, "open_pack": 1, "reroll": 2, "leave_shop": 3, "pick": 4}
NEW_KINDS = {"buy_card": 0, "use": 1, "sell": 2, "skip_pack": 3}
PACKS = {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == "Celestial"}  # 几张、选几张
ARCANA = {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == "Arcana"}
STANDARD = {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == "Standard"}
FULL_DECK = N_DECK  # 牌组最多加到几张。The House 开局整手都是暗牌，暗牌也算没见过的牌，所以不能比出牌网络看得下的多
_FLUSH = next(h for h in table("hands") if h["key"] == "Flush")
_PLANETS = list(PLANET_HAND)

OLD_ITEM_F = len(KINDS) + len(HANDS) + 1 + 6
OLD_GLOB_F = 2 * len(HANDS) + 3 + 8 + len(BOSS_KINDS) + 6 + 3
ANTE_COLS = slice(2 * len(HANDS) + 3, 2 * len(HANDS) + 3 + 8)  # 现在是第几底注
FRESH = OLD_ITEM_F  # 这一列标出加塔罗牌时加的选项
MID_ITEM_F = OLD_ITEM_F + 1 + len(NEW_KINDS) + len(TAROTS) + 5
LATE_ITEM_F = MID_ITEM_F + 2 + 13 + len(ENHANCEMENTS) + len(EDITIONS) + len(SEALS) + 4 + 2 + 4
ITEM_F = LATE_ITEM_F + 1 + len(GHOSTS) + 1
MID_GLOB_F = OLD_GLOB_F + 2 * len(TAROTS) + 1 + len(_PLANETS) + 4 + 13 + len(ENHANCEMENTS) + 1
LATE_GLOB_F = MID_GLOB_F + 1 + len(EDITIONS) + len(SEALS)
GLOB_F = LATE_GLOB_F + 4
BLOCKED = -1e9
LATER = "目标稍后再挑"


class Visit(NamedTuple):
    """一批商店决策。"""

    glob: Tensor  # n × GLOB_F
    item: Tensor  # n × N_CHOICES × ITEM_F
    valid: Tensor  # n × N_CHOICES
    cards: Tensor  # n × 整副牌，每张牌的编号，花色按张数从多到少重新编号。只有 Transformer 用


def choices(obs, env, goods=0, aims=()):
    """这一刻允许商店网络选的动作，各占固定的格子，没有的格子是 None。aims 是 aim_packs 给包里每张牌挑的目标，
    目标写成 LATER 的先占着格子，挑好了再补上（crew.py）。

    只少几类没有意义的：起不了作用的三张塔罗牌不买也不拿；星球牌不留着。
    """
    slots, legal = [None] * N_CHOICES, set(env.legal_actions())
    if obs["phase"] == "planet_pack":
        for i in range(len(obs["pack"])):
            slots[i] = ("pick", i, None)
        return slots
    size = sum(len(obs[zone]) for zone in ("hand", "unseen", "discard"))
    if obs["phase"] in ("tarot_pack", "spectral_pack"):
        for i, (key, (aim, _)) in enumerate(zip(obs["pack"], aims)):
            aimed, pick = key in AIMED or key in CHOSEN, ("pick", i, None if aim is LATER else aim)
            if size + GROW.get(key, 0) <= FULL_DECK and (aimed and aim is LATER or (aim is not None if aimed else key in RANDOM or key in T and key not in USELESS) and pick in legal):
                slots[i] = pick
        slots[N_PICKS] = ("skip_pack",)
        return slots
    if obs["phase"] == "standard_pack":
        slots[: len(obs["pack"])] = [("pick", i, None) if size < FULL_DECK else None for i in range(len(obs["pack"]))]
        slots[N_PICKS] = ("skip_pack",)
        return slots
    opens = {**PACKS, **(ARCANA if goods else {}), **(STANDARD if goods > 1 and size < FULL_DECK else {}), **(SPECTRAL if goods > 2 else {})}
    for i, (item, _) in enumerate(obs["shop"][:N_SHELF]):
        if item in PLANET_HAND:
            slots[i] = ("buy_and_use", i)
        elif goods and item in T and item not in USELESS:
            slots[i], slots[N_SHELF + N_PACKS + 2 + i] = ("buy_and_use", i), ("buy_card", i)  # 要选牌的不能即买即用，下面会筛掉
    for i, (pack, _) in enumerate(obs["shop_packs"][:N_PACKS]):
        slots[N_SHELF + i] = ("open_pack", i) if pack in opens else None
    slots[N_SHELF + N_PACKS : N_SHELF + N_PACKS + 2] = ("reroll",), ("leave_shop",)
    if goods:
        for i, (key, _) in enumerate(obs["consumables"][:N_HELD]):
            slots[-2 * N_HELD + i] = ("use", i, None) if key not in USELESS else None
            slots[-N_HELD + i] = ("sell", i)
    return [a if a in legal else None for a in slots]


@cache
def _one_hot(i, n):
    return tuple(float(i == j) for j in range(n))


# 每个选项的列：做什么、哪种牌型的星球（最后一项是黑洞）｜ 等级、价格、买完剩的钱、利息档 ｜ 卡包几选几 ｜ 以下是加塔罗牌时加的：新选项、做什么、哪张塔罗牌、是不是塔罗包、改花色 ｜ 那种花色有几张、是不是 Boss 点名的、用了价值涨多少
# ｜ 以下是加标准包时加的：是不是标准包、是不是游戏牌、点数、强化、版本、蜡封 ｜ 它的花色在牌组里排第几多、这种花色有几张、这种点数有几张 ｜ 塔罗牌要改成的花色排第几多
# ｜ 以下是加幻灵包时加的：是不是幻灵包、哪张幻灵牌 ｜ 标准包里的这张牌加进牌组，出牌网络觉得价值涨多少（见 spectral.joined）
MONEY = slice(OLD_ITEM_F - 6, OLD_ITEM_F - 2)
SUIT_COLS, GAIN_COL = slice(MID_ITEM_F - 3, MID_ITEM_F - 1), MID_ITEM_F - 1
CARDS = slice(MID_ITEM_F, MID_ITEM_F + 2)  # 标准包，或者里面的一张牌
MATCH_COLS, AIM_COLS, GHOST_COLS, PRICE_COL = slice(LATE_ITEM_F - 10, LATE_ITEM_F - 4), slice(LATE_ITEM_F - 4, LATE_ITEM_F), slice(LATE_ITEM_F, ITEM_F - 1), ITEM_F - 1


@cache
def _fixed(kind, key):
    """选项里只由“做什么、对象是什么”决定的列，其余先空着。key 是商品、手里的牌、卡包，或者标准包里的一张游戏牌（元组），没有就是 None。"""
    tarot, hand, card = T.get(key, -1), PLANET_HAND.get(key), key if isinstance(key, tuple) else None
    pick, ghost = PACKS.get(key) or ARCANA.get(key) or STANDARD.get(key) or SPECTRAL.get(key) or (0, 0), GHOSTS.index(key) if key in GHOSTS else -1
    _, rank, enhancement, edition, seal = card[:5] if card else (None,) * 5
    which = lambda names, x: _one_hot(names.index(x) if x else -1, len(names))
    return np.array([
        *_one_hot(KINDS.get(kind, -1), len(KINDS)), *_one_hot(H.get(hand, -1), len(HANDS)), float(key in PLANET_HAND and hand is None),
        0, 0, 0, 0, pick[0] / 5, pick[1] / 2,
        float(tarot >= 0 or key in ARCANA or kind in NEW_KINDS or key in STANDARD or card is not None or key in SPECTRAL or ghost >= 0), *_one_hot(NEW_KINDS.get(kind, -1), len(NEW_KINDS)), *_one_hot(tarot, len(TAROTS)),
        float(key in ARCANA), float(tarot >= 0 and EFFECT[key][0] == "suit"), 0, 0, 0,
        float(key in STANDARD), float(card is not None), *_one_hot(rank - 2 if card and enhancement != "m_stone" else -1, 13),
        *which(ENHANCEMENTS, enhancement), *which(EDITIONS, edition), *which(SEALS, seal), *(0,) * 10,
        float(key in SPECTRAL), *_one_hot(ghost, len(GHOSTS)), 0,
    ], np.float32)  # fmt: skip


def tally(obs, slots, aims=None):
    """一批商店局面 → Visit 的四项，numpy 数组。不碰显卡，子进程里也能用。"""
    glob = np.zeros((len(obs), GLOB_F), np.float32)
    item = np.zeros((len(obs), N_CHOICES, ITEM_F), np.float32)
    valid = np.array([[a is not None for a in row] for row in slots], bool).reshape(-1, N_CHOICES)
    cards = np.full((len(obs), N_DECK), PAD, np.int32)
    for j, (o, row, suits, ranks, marks, trims, size) in enumerate(zip(obs, slots, *(x.tolist() for x in decks(obs)))):
        money, up = o["dollars"], [level - 1 for level in o["levels"].values()]
        f = up[H["Flush"]]
        flush = (_FLUSH["s_chips"] + _FLUSH["l_chips"] * f + 40) * (_FLUSH["s_mult"] + _FLUSH["l_mult"] * f)  # 一手同花大约多少分
        held = [k for k, _ in o["consumables"]]
        boss, boss_suit = BOSS[o["blinds"][2]]
        place = [sum(n > m or (n == m and i < k) for i, n in enumerate(suits)) for k, m in enumerate(suits)]  # 每种花色按张数排第几多
        whole = [CODE[c] for zone in ("hand", "unseen", "discard") for c in o[zone] if c][:N_DECK]
        cards[j, : len(whole)] = [place[c // PER_SUIT] * PER_SUIT + c % PER_SUIT for c in whole]
        glob[j] = [
            *(u / 3 for u in up), *(min(n / 10, 2) for n in o["times_played"].values()),
            *_one_hot(SLOTS[o["next_blind"]], 3), *_one_hot(min(max(o["ante"], 1), 8) - 1, 8), *_one_hot(boss, len(BOSS_KINDS)),
            money / 25, min(max(money, 0) // 5, 5) / 5, money % 5 / 5, o["reroll_cost"] / 10, float(o["phase"] != "shop"), o["pack_choices"] / 2,
            *(math.log1p(t / flush) / 3 for t in o["targets"]),
            # ---- 以下是加塔罗牌时加的列
            *map(held.count, TAROTS), (o["consumable_slots"] - len(held)) / 2, *_one_hot(T.get(o["last_used"], -1), len(TAROTS)),
            *_one_hot(_PLANETS.index(o["last_used"]) if o["last_used"] in PLANET_HAND else -1, len(_PLANETS)),
            *(s / 13 - 1 for s in sorted(suits, reverse=True)), *(r / 4 - 1 for r in ranks), *(m / 4 for m in marks), size / 52 - 1,
            math.log2(o["score_scale"]) / 4,  # 打完整对局时加的：目标分调低了几倍
            *(x / 4 for x in trims),  # 加标准包时加的：各种版本、各种蜡封的张数，Boss 点名的花色排第几多
            *_one_hot(place[boss_suit] if boss_suit >= 0 else -1, 4),
        ]  # fmt: skip
        for k, a in enumerate(row):
            if a is None:
                continue
            key, cost, cell = None, 0, item[j, k]
            if a[0] in ("buy_and_use", "buy_card"):
                key, cost = o["shop"][a[1]]
            elif a[0] == "pick":
                key = o["pack"][a[1]]
            elif a[0] == "open_pack":
                key, cost = o["shop_packs"][a[1]]
            elif a[0] == "reroll":
                cost = o["reroll_cost"]
            elif a[0] in ("use", "sell"):
                key, price = o["consumables"][a[1]]
                cost = -price if a[0] == "sell" else 0
            cell[:], left, hand = _fixed(a[0], key), money - cost, PLANET_HAND.get(key)
            cell[MONEY] = up[H[hand]] / 3 if hand else 0, cost / 10, left / 25, min(max(left, 0) // 5, 5) / 5
            if key in T and EFFECT[key][0] == "suit":
                cell[SUIT_COLS] = suits[EFFECT[key][1]] / 13 - 1, EFFECT[key][1] == boss_suit
                cell[AIM_COLS] = _one_hot(place[EFFECT[key][1]], 4)
            if a[0] == "pick" and aims and aims[j]:
                cell[PRICE_COL if isinstance(key, tuple) else GAIN_COL] = aims[j][a[1]][1] * 10
            if isinstance(key, tuple) and key[2] != "m_stone":
                suit = SUITS.index(key[0])
                cell[MATCH_COLS] = *_one_hot(place[suit], 4), suits[suit] / 13 - 1, ranks[key[1] - 2] / 4 - 1
    return glob, item, valid, cards


def encode_visits(obs, slots, aims=None) -> Visit:
    return Visit(*(torch.from_numpy(x).to(DEVICE) for x in tally(obs, slots, aims)))


def visit(play, obs, envs, goods=0, heat=0.0):
    """一批商店局面 → (各格子的动作, 网络输入)。拆塔罗包、幻灵包、标准包时先请出牌网络给每张牌挑目标、估价。"""
    aims = [()] * len(obs)
    for phases, aim in ((["tarot_pack"], aim_packs), (["spectral_pack", "standard_pack"], aim_ghosts)):
        if packs := [i for i, o in enumerate(obs) if o["phase"] in phases]:
            for i, a in zip(packs, aim(play, [obs[i] for i in packs], heat)):
                aims[i] = a
    slots = [choices(o, e, goods, a) for o, e, a in zip(obs, envs, aims)]
    return slots, encode_visits(obs, slots, aims)


class Choice(NamedTuple):
    logp: Tensor  # n × N_CHOICES
    value: Tensor
    view: View | None = None  # 打完整对局时，价值按底注分开，见 models.View

    def joint(self):
        return self.logp

    def entropy(self):
        return -(self.logp.exp() * self.logp.clamp(min=-50)).sum(-1)


class ShopNet(nn.Module):
    """每样东西先单独看一遍，再结合局面和其他东西打分。默认约 6 万个参数。

    后来加的选项单独打分，按类各自汇总（塔罗牌一类，标准包和里面的牌一类，幻灵牌一类），汇总的权重从 0 开始：旧策略装进来以后，
    原有选项之间的比例一点不变，新选项各按 START 给一个起始的机会，好让它们都被试到。
    """

    NEW = ("fresh.", "start", "far.", "mix.")
    BLOCKS = {
        "trunk.0": lambda d: [OLD_GLOB_F, d, d, MID_GLOB_F - OLD_GLOB_F, d, d, LATE_GLOB_F - MID_GLOB_F, d, d, GLOB_F - LATE_GLOB_F, d, d],
        "score.0": lambda d: [d, d], "fresh.0": lambda d: [d, d],
    }  # fmt: skip
    START = (-1.0, -1.0, -3.0, 0.0)  # 买下留着、用掉、卖掉、不要了。卖掉的机会给得少，不然还没学会用就卖光了

    def __init__(self, d=64, goal=0, layers=0):
        super().__init__()
        self.d, self.mix = d, nn.ModuleList(Mix(d) for _ in range(layers))  # 注意力：货架上的东西互相比较
        self.far = Foresight(d, d, goal) if goal else None
        self.item = nn.Sequential(nn.Linear(ITEM_F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(GLOB_F + 8 * d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.fresh = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.start = nn.Parameter(torch.tensor(self.START))
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        with torch.no_grad():  # 开始时在合法动作里接近均匀地乱选
            for last in (self.score[-1], self.fresh[-1]):
                last.weight.mul_(0.01)
                last.bias.zero_()

    def forward(self, x: Visit) -> Choice:
        new = x.valid & (x.item[..., FRESH] > 0)
        old, e = x.valid & ~new, self.item(x.item)
        for layer in self.mix:
            e = layer(e, x.valid)
        pool = lambda on: [(e * on[..., None]).sum(1) / on.sum(1, keepdim=True).clamp(min=1), (e * on[..., None]).amax(1)]
        cards, ghosts = (new & (x.item[..., cols] > 0).any(-1) for cols in (CARDS, GHOST_COLS))
        # 旧输入在前、新输入在后，旧策略才能直接补 0
        old_glob, mid, late, last = x.glob.tensor_split((OLD_GLOB_F, MID_GLOB_F, LATE_GLOB_F), 1)
        parts = [old_glob, *pool(old), mid, *pool(new & ~cards & ~ghosts), late, *pool(cards), last, *pool(ghosts)]
        z = self.trunk(torch.cat(parts, 1))
        both = torch.cat([e, z[:, None].expand(-1, N_CHOICES, -1)], -1)
        logp = self.score(both)[..., 0].masked_fill(~old, BLOCKED).log_softmax(-1)
        if new.any():  # 旧选项先归一，新选项相对它们打分。没有旧选项（拆塔罗包）时只在新选项里选
            kinds = x.item[..., FRESH + 1 : FRESH + 1 + len(NEW_KINDS)]
            start = kinds @ self.start + (kinds.sum(-1) == 0) * -1.0
            score = torch.where(new, self.fresh(both)[..., 0] + start, logp.masked_fill(~old, BLOCKED))
            logp = torch.where(new.any(1, keepdim=True), score.log_softmax(-1), logp)
        return Choice(logp, *(self.far(z, x.glob[:, ANTE_COLS]) if self.far else (self.value(z)[:, 0],)))


def shopping(net, play=None, goods=0):
    """商店网络的贪心策略，给 play_all 用。play 是给塔罗包挑目标的出牌网络。"""

    @torch.no_grad()
    def shop(obs, envs):
        slots, x = visit(play, obs, envs, goods)
        best = net(x).logp.argmax(1).tolist()
        return [row[i] for row, i in zip(slots, best)]

    return shop
