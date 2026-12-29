"""归因：一手牌的分拆开再乘回去和引擎一样；等级和强化牌的来源对得上账；拿走的东西真的一样都没碰。"""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training.crew import Crew, drive  # noqa: E402
from training.encoding import DEVICE  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.runner import Stock  # noqa: E402
from training.shopnet import PENDING, ShopNet, called, choices  # noqa: E402
from training.studies import attribution as A  # noqa: E402
from training.tarot import decide  # noqa: E402

RICH, EASY, ROOTS = {"dollars": 80}, 0.003, range(7_500, 7_530)


@pytest.fixture(scope="module")
def played():
    """没练过的网络打目标分很低的局：每局的动作记录。"""
    torch.manual_seed(0)
    play, shop = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    with torch.no_grad():
        for net in (play, shop):
            net.far.worth.copy_(torch.from_numpy(worths("exp1.5", 8)))
            for p in net.parameters():
                p.add_((torch.randn(p.shape) * 0.03).to(p))
    crew = Crew(5, 8, 4)
    crew.start([(r, RICH, EASY) for r in ROOTS])
    with torch.no_grad():
        drive(play, shop, crew, lambda x, _: shop(x).logp.argmax(1), lambda x, _: decide(x, play).greedy())
    logs = crew.logs()
    crew.close()
    return [logs[i] for i in range(len(ROOTS))]


def test_score_splits_into_factors(played):
    """每场 Boss 得分最高的一手：算出来的分和引擎一样，几样东西各翻几番加起来正好是总的倍数。"""
    rows = [dict(zip(A.COLS, r)) for g, (root, log) in enumerate(zip(ROOTS, played)) for r in A.trace((g, root, log, RICH, EASY))]
    assert len(rows) > 60 and any(r["ante"] > 5 for r in rows)
    same = 0
    for r in rows:
        assert sum(r[f"x{i}"] for i in range(len(A.FACTORS))) == pytest.approx(np.log2(r["high"] / r["low"]), abs=1e-6)
        same += abs(r["high"] - r["score"]) <= 1 + 1e-6 * r["score"]
    assert same > 0.85 * len(rows)  # 对不上的是幸运牌（算的是期望）和钩子弃掉的钢铁牌
    for r in rows:
        assert r["level"] - 1 == sum(r[f"l{i}"] for i in range(len(A.LEVEL_FROM))) or r["ante"] > 1  # 手臂会降级，之后就对不上了
    exact = np.mean([r["level"] - 1 == sum(r[f"l{i}"] for i in range(len(A.LEVEL_FROM))) for r in rows])
    assert exact > 0.8 and sum(r["l0"] + r["l2"] for r in rows) > 0
    assert all(r["n_m_glass"] <= sum(r[f"m_glass{i}"] for i in range(len(A.CARD_FROM))) for r in rows)  # 牌组里的玻璃牌都说得清来源
    assert all(r["ups"] >= r["most"] >= sum(r[f"l{i}"] for i in range(len(A.LEVEL_FROM))) for r in rows)  # 最高一手的牌型，不会比升得最多的那种还高
    assert any(r["most"] > sum(r[f"l{i}"] for i in range(len(A.LEVEL_FROM))) for r in rows) and all(r["earned"] > 0 for r in rows)


def test_two_ways_of_losing(tmp_path, monkeypatch):
    """几场编出来的 Boss 战：凑没凑出主力、过没过，数得对。"""
    monkeypatch.setattr(A, "OUT", tmp_path)
    ante, boss = np.array([2, 3, 3, 3, 8, 8]), np.array(["x", "x", "x", "y", "y", "y"])
    won, mine, most = np.array([0, 0, 0, 1, 1, 0], bool), np.array([0, 0, 3, 3, 2, 9]), np.array([5, 3, 3, 3, 9, 9])
    ante, boss, won, mine, most = (np.concatenate([x, more]) for x, more in ((ante, [4, 5, 6, 7]), (boss, ["x"] * 4), (won, [True] * 4), (mine, [1] * 4), (most, [1] * 4)))  # 中间几个底注都过了、都凑出来了
    n, zero = len(ante), np.zeros(len(ante))
    np.savez(tmp_path / "score-z.npz", ante=ante, boss=boss, won=won, most=most, kind=np.array(["Pair"] * n), main=np.array(["Straight"] * 5 + ["Flush"] * 5), stage=np.array([24, 0]), suit=np.full(n, 0.35), spare=np.arange(n), l0=mine, **{f"l{i}": zero for i in range(1, len(A.LEVEL_FROM))})
    x = A.misses("z")
    near = pytest.approx
    assert x["all"] == (3, near(1 / 3)) and x["kinds"] == {"Pair": 1.0}  # 第 2 底注不算
    assert x["antes"][0] == (3, 0.5, 0.0) and x["antes"][-1] == (8, 0.0, 1.0) and x["met"] == (near(5 / 7), 0.5)
    assert x["bosses"] == [("x", 2, 6, 0.5, near(4 / 5), 0.0), ("y", 1, 3, 0.0, 0.5, 1.0)]
    assert x["mains"] == {"Straight": (4, 0.5, 0.5), "Flush": (5, 0.0, near(4 / 5))}
    assert x["suits"][1][1:] == (5, 0.0) and x["suits"][0][1] == 0 and x["suit"] == near(0.35) and x["spare"] == 0
    assert x["half"] == (0.5, near(0.5 * 1.25 * 0.5))  # 第 3 底注多过四分之一，第 8 底注少过一半


def test_withheld_things_are_never_offered():
    """拿走一样东西以后，商店里、包里、选盲注时都碰不到它；别的照给。"""
    rng = random.Random(0)
    for what, keys in A.WITHOUT.items():
        ban, seen, other = set(keys), 0, 0
        for root in range(7_600, 7_604):
            env = Env(root, {"dollars": 300}, 0.0001)
            for _ in range(400):
                o = env.observe()
                if not env.legal_actions():  # 这局打完了
                    break
                if o["phase"] == "hand":
                    env.step(("play", 31 if ("play", 31) in env.legal_actions() else next(a[1] for a in env.legal_actions() if a[0] == "play")))
                    continue
                full, left = ([a for a in choices(o, env, g, PENDING) if a] for g in (Stock(5), Stock(5, ",".join(keys))))
                bad = [a for a in full if called(a, o) in ban]
                assert [a for a in full if a not in bad] == left or full == bad == left
                seen, other = seen + len(bad), other + len(left)
                act = rng.choice(left or [None])  # 要选目标的牌还没挑目标，走不了，随便走一步
                env.step(act if act in env.legal_actions() else rng.choice(env.legal_actions()))
        assert other > 200 and (seen > 0) == bool(keys), (what, seen)
