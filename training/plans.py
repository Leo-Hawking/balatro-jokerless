"""打法条件和改造奖励：让网络先把“持续改造牌组”这条路走通，再看它到底划不划算。

策略自己几乎不会持续改花色、改点数、删牌：改头几张要花钱、占卡包里的名额，好处却要改到一定程度才看得见，中间这一段只亏不赚，所以每次试到都被判成亏的。
办法是给条件、给奖励，过了那道坎再撤掉奖励：

- 条件：每局开局时指定一种打法（PLANS），写进两个网络的输入，整局不变。同一个网络、同样的开局，换一种条件就能成对比较。
- 奖励：过每个底注的分照旧，指定了改造打法的局另外按“结束时牌组改到了几成”（built）给分。前一段给足，中段降到 0，最后一段只看过了几个底注，见 joint 的 --bonus。
  撤掉的只是得分：商店里往后看一步时，始终告诉它按指定的打法又改了多少，不然四种打法会当场变回同一种。
- 改到一半的牌组：一部分局开局就送改到半路的牌组（halfway），让网络先见到改好以后怎么打、值多少。

撤掉奖励以后，如果它还照样改、而且走得更远，说明持续改造真有好处，只是自己迈不过那道坎；如果改回原样，说明以它现在的水平不划算。
"""

from collections import Counter

import numpy as np
from balatro_rl import SUITS

from .decks import PLAIN

PLANS = ("free", "suit", "rank", "thin")
NAMES = ("照常打", "改花色", "改点数", "删牌")
FULL = {"suit": 0.75, "rank": 1 / 13 + 0.25, "thin": 32}  # 改到什么程度算十成：一种花色占四分之三；一个点数占三分之一；牌组删到 32 张


def whole(obs):
    """整副牌。手里的暗牌算在没见过的牌里。"""
    return [c for zone in ("hand", "unseen", "discard") for c in obs[zone] if c]


def built(deck, plan):
    """牌组按这种打法改到了几成，0 到 1。plan 是 PLANS 的下标，照常打的一律是 0。改花色、改点数看占比，所以删掉不相干的牌也算。"""
    name, n = PLANS[plan], len(deck)
    if name == "free":
        return 0.0
    if name == "thin":
        done = (52 - n) / (52 - FULL["thin"])
    else:
        plain = [c for c in deck if c[2] != "m_stone"]
        if name == "suit":
            count, start = max(sum(c[0] == s or c[2] == "m_wild" for c in plain) for s in SUITS), 1 / 4
        else:
            count, start = max(Counter(c[1] for c in plain).values(), default=0), 1 / 13
        done = (count / n - start) / (FULL[name] - start)
    return float(np.clip(done, 0, 1))


def halfway(rng, plan):
    """改到半路的牌组：改几张是随机的，从一两张到改得很彻底。返回开局状态，照常打的返回 None。"""
    name, deck = PLANS[plan], list(PLAIN)
    if name == "free":
        return None
    n = 1 + int({"suit": 26, "rank": 11, "thin": 18}[name] * rng.random())
    suit, rank = SUITS[rng.integers(4)], int(rng.integers(2, 15))
    fits = (lambda c: c[1] == rank) if name == "rank" else (lambda c: c[0] == suit)
    some = set(rng.permutation([i for i, c in enumerate(deck) if not fits(c)])[:n].tolist())
    if name == "thin":  # 一半留住同一种花色，一半随便删
        some = some if rng.random() < 0.5 else set(rng.permutation(len(deck))[:n].tolist())
        deck = [c for i, c in enumerate(deck) if i not in some]
    else:
        deck = [((suit, *c[1:]) if name == "suit" else (c[0], rank, *c[2:])) if i in some else c for i, c in enumerate(deck)]
    return {"deck": deck}


def strength(u, updates, hold=0.45, drop=0.7):
    """第 u 次更新时改造奖励给几成：开头到 hold 给足，再直线降，到 drop 降为 0，之后只看过了几个底注。"""
    return float(np.clip((drop - u / updates) / (drop - hold), 0, 1))
