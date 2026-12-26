"""商店网络（Build）：每次从“买哪张明牌星球、开哪个天体包、刷新货架、离店”里选一个；拆包时选拿哪张星球。

它只看公开信息：各牌型等级和打过的次数、钱、下一个盲注、本底注的 Boss、货架和价格。
没有告诉它哪种星球更值钱，也没有存钱或买东西的奖励，全靠最后有没有打过第二底注的 Boss 自己学。
"""

import math
from typing import NamedTuple

import numpy as np
import torch
from balatro_rl import HANDS
from torch import Tensor, nn

from .encoding import BOSS, BOSS_KINDS, DEVICE, SLOTS, H, table
from .runner import PLANET_HAND

N_SHELF, N_PACKS, N_PICKS = 4, 2, 5
N_CHOICES = N_SHELF + N_PACKS + 2  # 商店：货架 4 格、卡包 2 格、刷新、离店。拆包：前 5 格
KINDS = {"buy_and_use": 0, "open_pack": 1, "reroll": 2, "leave_shop": 3, "pick": 4}
PACKS = {p["key"]: (p["config"]["extra"], p["config"]["choose"]) for p in table("boosters") if p["kind"] == "Celestial"}  # 几张、选几张
_FLUSH = next(h for h in table("hands") if h["key"] == "Flush")

ITEM_F = len(KINDS) + len(HANDS) + 1 + 6
GLOB_F = 2 * len(HANDS) + 3 + 8 + len(BOSS_KINDS) + 6 + 3
BLOCKED = -1e9


class Visit(NamedTuple):
    """一批商店决策。"""

    glob: Tensor  # n × GLOB_F
    item: Tensor  # n × 8 × ITEM_F
    valid: Tensor  # n × 8


def choices(obs, env):
    """这一刻允许商店网络选的动作，各占固定的格子，没有的格子是 None。"""
    slots = [None] * N_CHOICES
    if obs["phase"] == "planet_pack":
        for i in range(len(obs["pack"])):
            slots[i] = ("pick", i, None)
        return slots
    legal = set(env.legal_actions())
    wanted = [("buy_and_use", i) if item in PLANET_HAND else None for i, (item, _) in enumerate(obs["shop"][:N_SHELF])]
    wanted += [None] * (N_SHELF - len(wanted))
    wanted += [("open_pack", i) if pack in PACKS else None for i, (pack, _) in enumerate(obs["shop_packs"][:N_PACKS])]
    wanted += [None] * (N_SHELF + N_PACKS - len(wanted)) + [("reroll",), ("leave_shop",)]
    return [a if a in legal else None for a in wanted]


def encode_visits(obs, slots) -> Visit:
    glob = np.zeros((len(obs), GLOB_F), np.float32)
    item = np.zeros((len(obs), N_CHOICES, ITEM_F), np.float32)
    valid = np.array([[a is not None for a in row] for row in slots])
    one_hot = lambda i, n: [float(i == j) for j in range(n)]
    for j, (o, row) in enumerate(zip(obs, slots)):
        money, up = o["dollars"], [level - 1 for level in o["levels"].values()]
        f = up[H["Flush"]]
        flush = (_FLUSH["s_chips"] + _FLUSH["l_chips"] * f + 40) * (_FLUSH["s_mult"] + _FLUSH["l_mult"] * f)  # 一手同花大约多少分
        glob[j] = [
            *(u / 3 for u in up), *(min(n / 10, 2) for n in o["times_played"].values()),
            *one_hot(SLOTS[o["next_blind"]], 3), *one_hot(min(max(o["ante"], 1), 8) - 1, 8), *one_hot(BOSS[o["blinds"][2]][0], len(BOSS_KINDS)),
            money / 25, min(max(money, 0) // 5, 5) / 5, money % 5 / 5, o["reroll_cost"] / 10, float(o["phase"] != "shop"), o["pack_choices"] / 2,
            *(math.log1p(t / flush) / 3 for t in o["targets"]),
        ]  # fmt: skip
        for k, a in enumerate(row):
            if a is None:
                continue
            planet, cost, size = None, 0, (0, 0)
            if a[0] == "buy_and_use":
                planet, cost = o["shop"][a[1]]
            elif a[0] == "pick":
                planet = o["pack"][a[1]]
            elif a[0] == "open_pack":
                pack, cost = o["shop_packs"][a[1]]
                size = PACKS[pack]
            elif a[0] == "reroll":
                cost = o["reroll_cost"]
            hand, left = PLANET_HAND.get(planet), money - cost
            item[j, k] = [
                *one_hot(KINDS[a[0]], len(KINDS)), *one_hot(H.get(hand, -1), len(HANDS)), float(planet is not None and hand is None),  # 最后一项是黑洞
                up[H[hand]] / 3 if hand else 0, cost / 10, left / 25, min(max(left, 0) // 5, 5) / 5, size[0] / 5, size[1] / 2,
            ]  # fmt: skip
    return Visit(*(torch.from_numpy(x).to(DEVICE) for x in (glob, item, valid)))


class Choice(NamedTuple):
    logp: Tensor  # n × 8
    value: Tensor

    def joint(self):
        return self.logp

    def entropy(self):
        return -(self.logp.exp() * self.logp.clamp(min=-50)).sum(-1)


class ShopNet(nn.Module):
    """每样东西先单独看一遍，再结合局面和其他东西打分。约 2.5 万个参数。"""

    def __init__(self, d=64):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(ITEM_F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(GLOB_F + 2 * d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        with torch.no_grad():  # 开始时在合法动作里接近均匀地乱选
            self.score[-1].weight.mul_(0.01)
            self.score[-1].bias.zero_()

    def forward(self, x: Visit) -> Choice:
        on = x.valid[..., None].float()
        e = self.item(x.item) * on
        z = self.trunk(torch.cat([x.glob, e.sum(1) / on.sum(1).clamp(min=1), e.amax(1)], 1))
        score = self.score(torch.cat([e, z[:, None].expand(-1, N_CHOICES, -1)], -1))[..., 0]
        return Choice(score.masked_fill(~x.valid, BLOCKED).log_softmax(-1), self.value(z)[:, 0])


def shopping(net):
    """商店网络的贪心策略，给 play_all 用。"""

    @torch.no_grad()
    def shop(obs, envs):
        slots = [choices(o, e) for o, e in zip(obs, envs)]
        best = net(encode_visits(obs, slots)).logp.argmax(1).tolist()
        return [row[i] for row, i in zip(slots, best)]

    return shop
