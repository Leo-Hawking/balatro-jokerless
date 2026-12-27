"""开局牌组：把标准牌组改成指定的样子，或者按随机的方向和程度改一副给训练用。

训练时一部分对局开局就送一副改过的牌组（joint 的 --gift）。策略自己很少走到“花色已经集中”“有好几张蓝封”这类局面，
价值头没见过，就不知道往那边走值得。送的牌组从很轻微到很极端都有，价值头能学到每多改一张值多少。
只改开局，之后照常从第一底注打起，所以牌型等级、钱都是自己长出来的，不会出现“好几张蓝封、等级却很低”这种假局面。

送什么有三种配方（joint 的 --recipe）：
1  每样强化随机撒在牌组里，一张牌通常只有一种。
2  再加上“强牌”：一张牌叠两三种强化，再复制成几张；别的强化种类更全，而且一半时候只放在一类牌上（同一种花色、挨着的几个点数），
   价值头才比较得出同一种强化放在哪种牌上更值。
3  强牌更常见；有强牌或者蓝封的，一半另外送一两张死神放在槽里：等它们进了手就抄。两张死神会占满槽位，蓝封就没地方放星球牌，这也要学会。
   强化也更常集中在挨着的几个点数上，好比较出贴在 8 上和贴在 2 上差多少。
"""

import numpy as np
from balatro_rl import EDITIONS, SEALS, SUITS

PLAIN = [(s, r, None, None, None) for s in SUITS for r in range(2, 15)]  # 标准牌组：花色、点数、强化、版本、蜡封
FIELDS = ("suit", "rank", "enhancement", "edition", "seal")


def altered(cards, deck=PLAIN, **new):
    """把牌组里指定的几张（花色, 点数）改掉。new 里写要改的项，名字见 FIELDS。"""
    return [tuple(new.get(k, x) for k, x in zip(FIELDS, c)) if c[:2] in cards else c for c in deck]


of_suit = lambda *suits: [(s, r) for s in suits for r in range(2, 15)]
of_rank = lambda *ranks: [(s, r) for r in ranks for s in SUITS]

# 训练时送什么：名目 → 最多改几张（钱是最多加几元）。实际张数在 1 到这个数之间，小的更常见
THEMES = {"suit": 26, "blue": 4, "seal": 4, "forge": 8, "trim": 6, "rank": 10, "thin": 14, "cash": 30, "star": 4}
SHARE = {
    1: {"suit": 3, "blue": 3, "seal": 1, "forge": 2, "trim": 2, "rank": 1, "thin": 1, "cash": 1},
    2: {"suit": 3, "blue": 3, "seal": 2, "forge": 3, "trim": 2, "rank": 1, "thin": 1, "cash": 1, "star": 3},
}
SHARE[3] = SHARE[2] | {"star": 5}  # 配方 → 各名目抽到的机会之比
FORGE = {1: ("m_glass", "m_steel"), 2: ("m_glass", "m_steel") * 3 + ("m_mult", "m_bonus", "m_lucky", "m_wild", "m_gold")}  # 重复写的机会更大


def random_start(rng, recipe=1):
    """一份开局：随机挑 1 到 3 个名目，各改随机的几张牌。rng 是 numpy 的随机数，recipe 见文件开头。"""
    names, odds = list(SHARE[recipe]), np.array(list(SHARE[recipe].values()), float)
    deck, extra = list(PLAIN), {}
    pick = lambda xs: xs[rng.integers(len(xs))]

    def change(some, **new):
        for i in some:
            deck[i] = tuple(new[k]() if k in new else x for k, x in zip(FIELDS, deck[i]))

    def group():
        """一类牌：同一种花色，或者挨着的 1、3、5 个点数。"""
        if rng.random() < (0.3 if recipe == 3 else 0.5):
            suit = pick(SUITS)
            return lambda c: c[0] == suit
        low, wide = rng.integers(2, 15), pick((1, 3, 5))
        return lambda c: low <= c[1] < low + wide

    for name in rng.choice(names, rng.integers(1, 4), replace=False, p=odds / odds.sum()):
        n = int(np.ceil(THEMES[name] * rng.random() ** 1.5))
        some = lambda ok=lambda c: True: rng.permutation([i for i, c in enumerate(deck) if ok(c)])[:n]
        if recipe >= 2 and name in ("blue", "seal", "forge", "trim") and rng.random() < (0.7 if recipe == 3 else 0.5):  # 只放在一类牌上，不够就少放几张
            some = lambda one=group(): rng.permutation([i for i, c in enumerate(deck) if one(c)])[:n]
        if name == "suit":  # 别的花色改成同一种
            suit = pick(SUITS)
            change(some(lambda c: c[0] != suit), suit=lambda: suit)
        elif name == "rank":  # 别的点数改成同一种，四条、五条用得上
            rank = int(rng.integers(2, 15))
            change(some(lambda c: c[1] != rank), rank=lambda: rank)
        elif name == "blue":
            change(some(), seal=lambda: "Blue")
        elif name == "seal":
            change(some(), seal=lambda: pick(("Gold", "Red", "Purple")))
        elif name == "forge":
            change(some(), enhancement=lambda: pick(FORGE[min(recipe, 2)]))
        elif name == "star":  # 一张牌叠两三种强化，再把别的牌变成它，一共 n 张
            first, *others = some()
            new = {"enhancement": pick(FORGE[2]), "edition": pick(EDITIONS), "seal": pick(SEALS)}
            for skip in rng.permutation(list(new))[: rng.integers(0, 2)]:
                del new[skip]
            change([first], **{k: lambda v=v: v for k, v in new.items()})
            for i in others:
                deck[i] = deck[first]
        elif name == "trim":
            change(some(), edition=lambda: pick(EDITIONS))
        elif name == "thin":  # 改花色以后再删，留下的更整齐，所以按现在最多的花色留
            most = max(SUITS, key=lambda s: sum(c[0] == s for c in deck))
            gone = set(some(lambda c: c[0] != most).tolist())
            deck = [c for i, c in enumerate(deck) if i not in gone]
        else:
            extra["dollars"] = 4 + n
    if recipe == 3 and any(c[4] == "Blue" or sum(x is not None for x in c[2:]) > 1 for c in deck) and rng.random() < 0.5:  # 有值得抄的牌
        extra["consumables"] = ["c_death"] * int(rng.integers(1, 3))
    return {"deck": deck, **extra}
