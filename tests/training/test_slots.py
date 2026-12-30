"""槽位的统计数得对不对：随便走的整局，和从日志、局面里直接数的比；店门两边的局面确实只差那一张牌。"""

from collections import Counter

import numpy as np
import pytest
from balatro_rl import Env

torch = pytest.importorskip("torch")

from training import onenet  # noqa: E402
from training.encoding import DEVICE, KEYS  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.shopnet import ShopNet  # noqa: E402
from training.studies import slots  # noqa: E402
from training.tarot import AIMED  # noqa: E402

START = {"consumables": ["c_justice", "c_death"], "vouchers": ["v_crystal_ball"]}


def wander(root, steps=250):
    """随便走一局，过关容易。返回日志、一路上的局面。能出牌就多出牌，不然走不远。"""
    env, rng, log, seen = Env(root, START, 0.05), np.random.default_rng(root), [], []
    while (can := env.legal_actions()) and len(log) < steps:
        plays = [a for a in can if a[0] == "play"]
        a = plays[rng.integers(len(plays))] if plays and rng.random() < 0.6 else can[rng.integers(len(can))]
        seen.append(env.observe())
        env.step(a)
        log.append(a)
    return log, [*seen, env.observe()]


@pytest.fixture
def easy(monkeypatch):
    monkeypatch.setattr(slots, "Env", lambda root: Env(root, START, 0.05))


def test_every_card_is_followed_to_its_end(easy):
    """进过槽的 = 用掉 + 卖掉 + 剩下，每样都和日志里数的一样；过了几个盲注、过关时槽里有什么也对得上。"""
    ends, kept = Counter(), 0
    for root in range(7_300, 7_340):
        log, seen = wander(root)
        cards, wins = slots.follow((root, log))
        count = Counter(c["end"] for c in cards)
        assert count["use"] == sum(a[0] == "use" for a in log) and count["sell"] == sum(a[0] == "sell" for a in log)
        assert count["left"] == len(seen[-1]["consumables"])
        assert sum(c["end"] == "use" and c["at"] == "hand" for c in cards) == sum(a[0] == "use" and o["phase"] == "hand" for a, o in zip(log, seen))
        assert all(c["blinds"] >= 0 for c in cards)
        beaten = [(o, p) for a, o, p in zip(log, seen, seen[1:]) if a[0] == "play" and o["phase"] == "hand" and p["phase"] != "hand" and p["phase"] != "lost"]
        assert [w[:2] for w in wins] == [(o["ante"], o["next_blind"]) for o, _ in beaten]
        assert [w[5] for w in wins] == [len(o["consumables"]) for o, _ in beaten]
        ends, kept = ends + count, kept + sum(c["blinds"] > 0 for c in cards)
    assert min(ends[k] for k in ("use", "sell", "left")) > 5 and kept > 5


def test_the_two_sides_of_the_door_differ_by_one_card(easy):
    """过关那一手和紧接着进店：同一张牌，卖掉以后槽里正好少这一张，手牌、货架不变。"""
    n = 0
    for root in range(7_300, 7_380):
        log, _ = wander(root)
        if not (got := slots.door((root, root, log))):
            continue
        key, o, less, (p, _), (q, _), tag = got
        names = lambda x: Counter(k for k, _ in x["consumables"])
        assert key in AIMED and names(o) - names(less) == {key: 1} == names(p) - names(q)
        assert o["phase"] == less["phase"] == "hand" and p["phase"] == q["phase"] == "shop"
        assert o["hand"] == less["hand"] and p["shop"] == q["shop"] and tag[0] == o["ante"]
        n += 1
    assert n >= 5


def test_moments_are_sorted_by_how_the_blind_ended(easy):
    """没有压力、差点没过、Boss 各归各类；没过关的盲注里用掉的不算。"""
    calm, tight, boss, still = slots.KINDS
    total = Counter()
    for root in range(7_300, 7_380):
        log, seen = wander(root)
        got = slots.moments((root, root, log))
        for kind, o, key in got:
            assert o["phase"] == "hand" and key in AIMED and key in [k for k, _ in o["consumables"]]
            assert kind == still or (kind == boss) == (o["next_blind"] == "Boss")
        won = sum(c["end"] == "use" and c["k"] in AIMED and "spare" in c for c in slots.follow((root, log))[0])
        assert sum(k != still for k, *_ in got) == won
        total.update(k for k, *_ in got)
    assert total[calm] and total[boss] and total[still]


def some_moments(n=24):
    """n 个手里有塔罗牌的盲注局面。"""
    out = []
    for root in range(7_300, 7_400):
        out += [o for o in wander(root)[1] if o["phase"] == "hand" and any(k in AIMED for k, _ in o["consumables"])][:3]
    return out[:n]


@pytest.mark.parametrize("kind", ["one", "two"])
def test_the_chance_of_using_a_tarot_adds_up(kind):
    """两种网络都能问：用掉塔罗牌的机会在 0 和 1 之间；从不想用的网络给出接近 0。"""
    torch.manual_seed(3)
    net = onenet.OneNet().to(DEVICE).eval() if kind == "one" else PlayNet().to(DEVICE).eval()
    chance, first = slots.lean(net, slots.shown(net, obs := some_moments(), 10))
    assert len(chance) == len(obs) and (chance >= 0).all() and (chance <= 1).all() and chance.max() > 0
    if kind == "one":
        with torch.no_grad():
            net.keep[-1].bias[0] = -40  # 用掉那一格的分压到最低
        chance, first = slots.lean(net, slots.shown(net, obs))
        assert chance.max() < 1e-6 and not first.any()


@pytest.mark.parametrize("kind", ["one", "two"])
def test_prices_come_from_the_right_value_head(kind, easy, tmp_path, monkeypatch):
    """盲注里和店里的估价，和直接把局面交给网络算的一样；留着和卖掉是两个不同的局面。"""
    torch.manual_seed(4)
    one = onenet.OneNet().to(DEVICE).eval()
    nets = (one, one) if kind == "one" else (PlayNet(goal=8).to(DEVICE).eval(), ShopNet(goal=8).to(DEVICE).eval())
    with torch.no_grad():
        for p in [*nets[0].parameters(), *nets[1].parameters()]:  # 没练过的出牌网络，看手里有什么牌的那几列全是 0，留着和卖掉分不出来
            p.add_(0.05 * torch.randn(p.shape).to(DEVICE))
    monkeypatch.setattr(slots, "OUT", tmp_path)
    monkeypatch.setattr(slots, "pair", lambda run: nets)
    monkeypatch.setattr(slots, "logs_of", lambda name, n=None: [wander(r)[0] for r in range(7_300, 7_330)])
    monkeypatch.setattr(slots.rounds, "openings", lambda: [*range(7_300, 7_330)])
    monkeypatch.setattr(slots, "spread", lambda job, items: [job(x) for x in items])
    slots.price(["x"], 30)
    got = [x for r in range(30) if (x := slots.door((r, 7_300 + r, wander(7_300 + r)[0])))]
    z = np.load(tmp_path / "price-x.npz")
    assert len(z["key"]) == len(got) >= 3 and [KEYS[k] for k in z["key"]] == [x[0] for x in got]
    for i in (0, len(got) - 1):
        assert np.allclose(z["play"][i], [slots.chances(nets[0], [got[i][k]])[0] for k in (1, 2)], atol=1e-5)
        assert np.allclose(z["shop"][i], [slots.shop_chances(nets[1], [got[i][k]])[0] for k in (3, 4)], atol=1e-5)
    kept, sold = slots.worth("x")
    assert len(kept) == len(sold) == len(got) and abs(kept).max() > 0 and abs(sold).max() > 0


def test_same_positions_line_up(easy, tmp_path, monkeypatch):
    """两个网络存下的局面一一对应：成对相减的平均等于各自平均的差；只算强牌时局面更少；自己和自己比正好是 0。"""
    nets = {}
    for k, name in enumerate(("a", "b")):
        torch.manual_seed(k)
        nets[name] = (onenet.OneNet().to(DEVICE).eval(),) * 2
    monkeypatch.setattr(slots, "OUT", tmp_path)
    monkeypatch.setattr(slots, "pair", nets.get)
    monkeypatch.setattr(slots, "logs_of", lambda name, n=None: [wander(r)[0] for r in range(7_300, 7_420)])
    monkeypatch.setattr(slots.rounds, "openings", lambda: [*range(7_300, 7_420)])
    monkeypatch.setattr(slots, "spread", lambda job, items: [job(x) for x in items])
    slots.same(["a", "b"], 40)
    last = len(slots.KINDS) - 1  # “当时留着没用”的局面最多
    mean, error, n = slots.shifted("a", "b", last, hard=False)
    assert n >= 8 and error > 0 and mean == pytest.approx(slots.leaning("b", last, False)[0] - slots.leaning("a", last, False)[0], abs=1e-4)
    assert 0 < slots.shifted("a", "b", last)[2] < n and slots.shifted("a", "a", last)[:2] == (0, 0)


@pytest.mark.parametrize("kind", ["one", "two"])
def test_only_moves_both_kinds_of_network_have(kind):
    """开方以后平方和是 1；合成一个的网络再想卖牌，只要别的打法没变，算出来就没有变。"""
    torch.manual_seed(5)
    net = onenet.OneNet().to(DEVICE).eval() if kind == "one" else PlayNet().to(DEVICE).eval()
    with torch.no_grad():
        before = slots.says((net, None), 0, some_moments())
        assert before.shape[1] == 2 * slots.N_SUB + 1 and torch.allclose(before.square().sum(1), torch.ones(len(before)).to(before))
        if kind == "one":
            net.keep[-1].bias[1] = 8
            assert torch.allclose(slots.says((net, None), 0, some_moments()), before, atol=1e-5)


def test_agreement_tells_shared_changes_from_luck():
    """改动里一半是共同的、一半是运气，像的程度是 0.5；共同的那半只是往第一版靠，去掉以后是 0。"""
    draw = lambda: torch.randn(3_000, 1, 40, dtype=torch.float64)
    torch.manual_seed(6)
    to, own = draw(), draw()
    for shared, left in ((to, 0.0), (own, 0.5)):
        runs = [shared + draw() for _ in range(3)]
        x = slots.alike(slots.products(torch.cat([sum(runs) / 3, *runs, to], 1)).numpy() / 3_000)
        assert len(x["like"]) == len(x["own"]) == len(x["far"]) == 3
        assert np.allclose(x["like"], 0.5, atol=0.02) and np.allclose(x["own"], left, atol=0.02)
        assert np.allclose(x["far"], 80, rtol=0.03) and x["mean"] == pytest.approx(40 + 40 / 3, rel=0.03)
        assert x["back"] == pytest.approx(1.0 if shared is to else 0.0, abs=0.02)


def test_agreement_of_whole_networks(easy, tmp_path, monkeypatch):
    """接上真的网络、真的局面：三次训练都正好变回第一版，就完全一样，一步靠到底；起点本身就是第一版时，没有可去掉的。"""
    nets = {}
    for k, name in enumerate(("start", slots.TEACHER, "other")):
        torch.manual_seed(k)
        nets[name] = (onenet.OneNet().to(DEVICE).eval(),) * 2
    monkeypatch.setattr(slots, "OUT", tmp_path)
    monkeypatch.setattr(slots, "pair", nets.get)
    monkeypatch.setattr(slots, "logs_of", lambda name, n=None: [wander(r)[0] for r in range(7_300, 7_330)])
    monkeypatch.setattr(slots.rounds, "openings", lambda: [*range(7_300, 7_330)])
    monkeypatch.setattr(slots, "spread", lambda job, items: [job(x) for x in items])
    for x in slots.agree(["start", *[slots.TEACHER] * 4]).values():
        assert x["n"] >= 10 and np.allclose(x["like"], 1) and x["back"] == pytest.approx(1) and x["mean"] == pytest.approx(x["far"][0])
    for x in slots.agree([slots.TEACHER, "other", "other", "start", "other"]).values():
        assert np.allclose(x["like"], x["own"]) and x["back"] == 0 and x["like"][1] == pytest.approx(1) and x["like"][0] < 0.999
