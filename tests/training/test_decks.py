"""白送的牌组：第二种配方里有叠了好几种强化、又复制了几张的牌，强化常常只放在一类牌上；第一种配方不变。
开头把策略压平：最想做的动作基本不变，机会极小的动作变得会试到。"""

import hashlib
import json
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import SUITS, Env  # noqa: E402

from training import joint, splits  # noqa: E402
from training.studies import special  # noqa: E402
from training.baselines import chase  # noqa: E402
from training.decks import PLAIN, random_start  # noqa: E402
from training.encoding import DEVICE, encode  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.runner import Game, by_value, play_all  # noqa: E402
from training.shopnet import GAIN_COL, PRICE_COL, ShopNet  # noqa: E402
from training.tarot import look  # noqa: E402


def test_second_recipe():
    starts = [random_start(np.random.default_rng(i), 2) for i in range(600)]
    assert starts[:20] == [random_start(np.random.default_rng(i), 2) for i in range(20)]
    for i, s in enumerate(starts):
        assert 38 <= len(s["deck"]) <= 52 and len(Env(i, s).observe()["unseen"]) == len(s["deck"])
    marked = [[c for c in s["deck"] if sum(x is not None for x in c[2:]) >= 2] for s in starts]
    copies = [max(Counter(m).values(), default=0) for m in marked]
    assert sum(n > 0 for n in copies) > 120 and sum(n >= 3 for n in copies) > 40  # 叠了两种以上的牌，和它的复制品
    assert sum(any(None not in c[2:] for c in m) for m in marked) > 60  # 三种全有
    assert {c[k] for s in starts for c in s["deck"] for k in (2, 3, 4)} >= {"m_glass", "m_steel", "m_mult", "m_wild", "foil", "holo", "polychrome", "Blue", "Red", "Gold", "Purple"}

    def bunched(recipe):
        """有 4 张以上强化牌的牌组里，全在同一种花色、或者全在 5 个以内挨着的点数里的占多少。"""
        decks = [[c for c in random_start(np.random.default_rng(i), recipe)["deck"] if c[2]] for i in range(600)]
        decks = [d for d in decks if len(d) >= 4]
        return np.mean([len({c[0] for c in d}) == 1 or max(c[1] for c in d) - min(c[1] for c in d) < 5 for d in decks])

    assert bunched(2) > 3 * bunched(1)


def test_third_recipe():
    """强牌更常见，有强牌或蓝封的一半带着死神；送的东西引擎都认。"""
    starts = [random_start(np.random.default_rng(i), 3) for i in range(600)]
    strong = [any(sum(x is not None for x in c[2:]) >= 2 for c in s["deck"]) for s in starts]
    tools = [s.get("consumables", []) for s in starts]
    assert sum(strong) > 1.3 * sum(any(sum(x is not None for x in c[2:]) >= 2 for c in random_start(np.random.default_rng(i), 2)["deck"]) for i in range(600))
    worthy = [s or any(c[4] == "Blue" for c in start["deck"]) for s, start in zip(strong, starts)]
    assert 0.4 * sum(worthy) < sum(map(bool, tools)) < 0.6 * sum(worthy) and not any(t and not w for t, w in zip(tools, worthy))
    assert {len(x) for x in tools} == {0, 1, 2} and {k for x in tools for k in x} == {"c_death"}
    for i, s in enumerate(starts[:100]):
        assert [k for k, _ in Env(i, s).observe()["consumables"]] == s.get("consumables", [])


def test_first_recipe_never_changes():
    """special.py 用它比较不同时候练出来的策略，变了以前的结果就作废。"""
    some = [random_start(np.random.default_rng((20261226, i))) for i in range(300)]
    assert hashlib.sha256(json.dumps(some).encode()).hexdigest()[:16] == "d40573c82b79c826"


def test_price_list():
    """按已知的单价编出成绩，回归能把单价找回来；牌组里有几样东西，数得和牌组一致。"""
    have = special.parts()
    decks = [special.start(i)["deck"] for i in range(special.GAMES)]
    assert have["1 张蓝封"].tolist() == [sum(c[4] == "Blue" for c in d) for d in decks] and (have["牌组少 2 张牌"] * 2 == [52 - len(d) for d in decks]).all()
    price = {k: 0.1 * i - 0.3 for i, k in enumerate(have)}
    antes = 3 + sum(price[k] * x for k, x in have.items()) + np.random.default_rng(0).normal(0, 1.5, special.GAMES)
    found = special.prices(antes, have)
    assert list(found) == list(price) and all(abs(b - price[k]) < 2 * half for k, (b, half) in found.items()) and found["1 张蓝封"][1] < 0.1


def test_steps():
    """改牌组的一段一段：和逐张数的一致；按已知单价编出成绩，回归找得回来。只有一种改动的那几组里，确实没有别的。"""
    have, starts = special.steps(), [special.start(i) for i in range(special.GAMES)]
    for i in range(0, special.GAMES, 7):
        deck = starts[i]["deck"]
        extra = max(sum(c[0] == s for c in deck) for s in SUITS) * 52 / len(deck) - 13
        who = "有蓝封" if any(c[4] == "Blue" for c in deck) else "没有蓝封"
        assert np.isclose(have[f"{who}，换花色头 6 张"][i] + have[f"{who}，换花色 6 张以后"][i], extra / 3) and have[f"{who}，换花色头 6 张"][i] <= 2
        assert have["删牌头 4 张"][i] + have["删牌 4 张以后"][i] == (52 - len(deck)) / 2 and have["集中点数"][i] * 2 + 4 == max(sum(c[1] == r for c in deck) for r in range(2, 15))
    price = {k: 0.3 - 0.05 * i for i, k in enumerate(have)}
    antes = 3 + sum(price[k] * x for k, x in have.items()) + np.random.default_rng(1).normal(0, 1.5, special.GAMES)
    assert all(abs(b - price[k]) < 2 * half for k, (b, half) in special.prices(antes, have).items())
    for name, on in special.alone().items():
        some = [starts[i] for i in np.flatnonzero(on)]
        assert len(some) > 20 and all(set(s) == {"deck"} and all(c[2:] == (None, None, None) for c in s["deck"]) for s in some), name
        same_suits, same_ranks = (all(np.unique([c[k] for c in s["deck"]], return_counts=True)[1].std() == 0 for s in some) for k in (0, 1))
        assert (same_suits, same_ranks) == {"花色": (False, True), "删牌": (False, False), "点数": (True, False)}[name[2:4] if "改" in name else name[1:3]], name


def test_softened_start():
    torch.manual_seed(2)
    sharp = PlayNet(goal=8).to(DEVICE)
    for last in (sharp.sub, sharp.kind[-1]):
        torch.nn.init.normal_(last.weight, std=30.0)  # 打分悬殊，像练熟的策略
    seen = []

    def act(obs):
        seen.extend(obs)
        return chase(obs)

    for _ in play_all([Game(Env(r), by_value) for r in splits.DIAGNOSTICS[:40]], act, "ante"):
        pass
    x = look(encode(seen[:300]))
    with torch.no_grad():
        before = sharp(x).joint()
        joint.soften(sharp, 0.5)
        after = sharp(x).joint()
    rare = (before < -14) & (before > -1e6)  # 合法，但机会不到百万分之一
    assert rare.sum() > 1000 and after[rare].exp().median() > 50 * before[rare].exp().median()
    assert (before.argmax(1) == after.argmax(1)).float().mean() > 0.9 and after.exp().sum(1).allclose(torch.ones(len(after), device=DEVICE), atol=1e-4)


def test_price_column_starts_from_the_tarot_one():
    shop = ShopNet(goal=8).to(DEVICE)
    with torch.no_grad():
        shop.item[0].weight[:, PRICE_COL] = 0
    joint.lend(shop)
    first = shop.item[0].weight
    assert first[:, GAIN_COL].any() and first[:, PRICE_COL].equal(first[:, GAIN_COL])
    with torch.no_grad():
        first[:, PRICE_COL] = 1.0
    joint.lend(shop)  # 已经练过的不再动
    assert (first[:, PRICE_COL] == 1).all()
    assert len(PLAIN) == 52
