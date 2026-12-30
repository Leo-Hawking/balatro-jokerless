"""归因：一手牌的分拆开再乘回去和引擎一样；等级和强化牌的来源对得上账；拿走的东西真的一样都没碰。"""

import json
import random
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import Env  # noqa: E402

from training.crew import Crew, drive  # noqa: E402
from training.encoding import DEVICE  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.runner import Stock  # noqa: E402
from training.shopnet import PENDING, ShopNet, called, choices, encode_visits  # noqa: E402
from training.studies import attribution as A  # noqa: E402
from training.tarot import decide  # noqa: E402

RICH, EASY, ROOTS = {"dollars": 80}, 0.003, range(7_500, 7_530)


@pytest.fixture(scope="module")
def nets():
    """没练过的出牌网络、商店网络。"""
    torch.manual_seed(0)
    play, shop = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    with torch.no_grad():
        for net in (play, shop):
            net.far.worth.copy_(torch.from_numpy(worths("exp1.5", 8)))
            for p in net.parameters():
                p.add_((torch.randn(p.shape) * 0.03).to(p))
    return play, shop


@pytest.fixture(scope="module")
def played(nets):
    """它们打目标分很低的局：每局的动作记录。"""
    play, shop = nets
    crew = Crew(5, 8, 4)
    crew.start([(r, RICH, EASY) for r in ROOTS])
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


def test_offers_match_the_log(tmp_path, monkeypatch):
    """天体包、优惠券：买了几张、拿了几次，和动作记录里数的一样；买了的都买得起。"""
    start, rng, n, bought = {"dollars": 300, "levels": {"Straight": 6}}, random.Random(2), Counter(), 0
    monkeypatch.setattr(A, "Env", lambda root: Env(root, start, EASY))
    for root in range(7_660, 7_680):  # 随便走，商店里先买够了再走
        env, log = Env(root, start, EASY), []
        while (legal := env.legal_actions()) and len(log) < 150:
            log.append(rng.choice([a for a in legal if a[0] != "leave_shop" or rng.random() < 0.3] or legal))
            env.step(log[-1])
        n, bought = n + A.offered((root, log)), bought + sum(a[0] == "buy_voucher" for a in log)
    assert sum(v for k, v in n.items() if " 买了 " in k) == bought > 5
    assert 0 < n["拿了主力"] <= n["包里有主力"] < n["拆天体包"]
    monkeypatch.setattr(A, "OUT", tmp_path)
    (tmp_path / "offers-z.json").write_text(json.dumps(n))
    got = A.offers("z")
    assert got["包里有主力"] == n["包里有主力"] / n["拆天体包"] and got["拿了主力"] == n["拿了主力"] / n["包里有主力"]
    assert sum(round(k * p) for some in got["优惠券"].values() for k, p in some) == bought and all(0 <= p <= 1 for some in got["优惠券"].values() for _, p in some)


def test_money_adds_up(monkeypatch):
    """钱从哪来、花到哪：每一局进账减花销，正好是手里多出来的钱（purse 里自己核对）；刷新、优惠券、隐者和标签的数，和动作记录里数的一样。"""
    start, rng, want, seen = {"dollars": 150}, random.Random(3), Counter(), Counter()
    monkeypatch.setattr(A, "Env", lambda root: Env(root, start, EASY))
    for root in range(7_700, 7_730):
        env, log = Env(root, start, EASY), []
        while (legal := env.legal_actions()) and len(log) < 200:
            a, o = rng.choice([a for a in legal if a[0] != "leave_shop" or rng.random() < 0.3] or legal), env.observe()
            env.step(a)
            log.append(a)
            want["刷新货架"] += o["reroll_cost"] * (a[0] == "reroll")
            want["优惠券"] += o["shop_vouchers"][a[1]][1] if a[0] == "buy_voucher" else 0
            want["标签"] += env.observe()["dollars"] - o["dollars"] if a[0] == "skip_blind" else 0
            if a[0] == "use" and o["consumables"][a[1]][0] == "c_hermit":
                want["隐者"] += min(o["dollars"], 20)
                seen["隐者"] += 1
        rows = A.purse((root, log)).sum(0)
        for k in want:
            seen[k + "账"] += rows[[*A.EARN, *A.SPEND].index(k)]
        assert rows[A.EARN.index("利息")] <= 20 * len(log) and rows[A.EARN.index("打过盲注")] > 0
    assert seen["隐者"] > 3 and seen["刷新货架账"] == want["刷新货架"] > 0 and seen["优惠券账"] == want["优惠券"] > 0
    assert seen["隐者账"] >= want["隐者"] > 0 and seen["标签账"] >= want["标签"] > 0  # 账里还有买下就用、包里拿的隐者，和打过 Boss 才给钱的投资标签


def test_early_money_and_the_gift(tmp_path, monkeypatch):
    """编出来的 1,000 局：前两个底注多挣 30 元以上的才通关。分堆、等级一样再比、用没用过隐者都数得对；多给几元的那两遍，拿到的是多给的钱，差和手算的一样。"""
    monkeypatch.setattr(A, "OUT", tmp_path)
    n, extra = 1000, np.arange(1100) % 5 * 10
    rows, stage = np.zeros((n + 100, 8, len(A.EARN) + len(A.SPEND))), np.where(extra >= 30, 24, 6)
    rows[:, 1, A.EARN.index("隐者")], rows[:, 2, 0], rows[n:, 0, 0], stage[n:] = extra, 500, 900, 3  # 第 3 底注的钱不算；最后 100 局没过第 2 底注，也不算
    np.savez(tmp_path / "purse-z.npz", rows=rows, stage=stage)
    np.savez(tmp_path / "score-z.npz", game=np.arange(n + 100), ante=np.full(n + 100, 2), most=np.full(n + 100, 3))
    some, same = A.early("z")
    assert some == [(200, 4.0 + 10 * k, 3.0, float(k > 2), float(k > 2), float(k > 0)) for k in range(5)]
    assert same == {3: (n, 0.0, pytest.approx(2 / 3))}  # 一半以下是 0 和 10 元，中位数 20 元以上的有 600 局，其中 400 局通关

    np.savez(tmp_path / "exam.npz", runs=np.array(["r"]))
    monkeypatch.setattr(A.rounds, "path", lambda name: tmp_path / "exam.npz")
    monkeypatch.setattr(A, "pair", lambda run: None)
    monkeypatch.setattr(A, "goods", lambda run: Stock(6))
    monkeypatch.setattr(A, "usual", lambda name: (None, np.zeros(10, int)))
    asked = []
    monkeypatch.setattr(A, "play", lambda nets, jobs, stock: (asked.append({(j[1]["dollars"], j[4]) for j in jobs}), np.arange(10) * 0 + 24 * (np.arange(10) < jobs[0][1]["dollars"] / 10))[1])
    A.gift("z", games=10)
    A.gift("z", games=10)  # 打过了就不再打
    assert asked == [{(4 + d, 5)} for d in A.GIFTS]
    assert [(d, p, round(a[0]), b[0]) for d, p, a, b in A.gifted("z")] == [(10, 0.2, 20, 1.6), (20, 0.3, 30, 2.4)]


def test_thrift_only_blocks_what_costs_interest():
    """省着花的规矩：从局面里直接算价钱和利息，准不准买要和从网络输入里读出来的一样；过了那几个底注、拆开的包里、选盲注时，什么都不拦。"""
    rng, seen = random.Random(4), Counter()
    for root in range(7_740, 7_770):
        env = Env(root, {"dollars": rng.randrange(4, 40)}, EASY)
        for _ in range(120):
            if not (legal := env.legal_actions()):
                break
            o = env.observe()
            if o["phase"] in ("shop", "blind_select", "planet_pack", "standard_pack"):
                slots = choices(o, env, 5, PENDING)
                x = encode_visits([o], [slots])
                for until, tiers in A.THRIFT.values():
                    ok = A.frugal(x, torch.zeros(1, len(slots), device=DEVICE), *torch.tensor([(until, tiers)], device=DEVICE).unbind(1))[0] == 0  # 和 thrift 里一样，规矩是一行整数
                    for a, fine in zip(slots, ok.tolist()):
                        if a is None:
                            continue
                        cost = {"buy_and_use": "shop", "buy_card": "shop", "open_pack": "shop_packs", "buy_voucher": "shop_vouchers"}.get(a[0])
                        item, cost = o[cost][a[1]] if cost else (None, o["reroll_cost"] if a[0] == "reroll" else 0)
                        held = lambda money: min(max(money, 0) // 5, 5)
                        want = o["phase"] != "shop" or max(o["ante"], 1) > until or cost == 0 or item == "c_hermit" or tiers and held(o["dollars"] - cost) == held(o["dollars"])
                        assert fine == want, (o["ante"], o["dollars"], a, cost, tiers)
                        seen[o["phase"], until, tiers, fine] += 1
            env.step(rng.choice([a for a in legal if a[0] != "leave_shop" or rng.random() < 0.3] or legal))
    assert all(seen["shop", *rule, fine] > 20 for rule in A.THRIFT.values() for fine in (True, False)) and seen["blind_select", 2, False, True] > 20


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


def test_what_lifted_the_pass_rate(tmp_path, monkeypatch):
    """编出来的八个阶段，过关的机会按已知的式子抽：玻璃和“打得更好”各涨多少是定好的，拆出来要对得上；没变的东西占不到多少。"""
    monkeypatch.setattr(A, "OUT", tmp_path)
    rng, n = np.random.default_rng(0), 24_000
    names = [*(f"ladder-{k}" for k in range(1, len(A.STAGES))), "mean0", "z"]
    for s, name in enumerate(names):
        ante, glass, more = rng.integers(3, 9, n), rng.poisson(1.0 + 0.25 * s, n), 0.1 * s  # 每个阶段多 0.25 张玻璃；家底一样时，对数几率多 0.1
        target = np.array([0, 0, 0, 2000, 5000, 11000, 20000, 35000, 50000])[ante]
        most, straight = rng.integers(2, 20, n), A._HAND["Straight"]
        base = np.log2((straight["s_chips"] + straight["l_chips"] * most + 35) * (straight["s_mult"] + straight["l_mult"] * most) / target)
        p = 1 / (1 + np.exp(-(0.5 + base + 0.4 * glass + more)))
        same = {k: np.full(n, v) for k, v in dict(room=8, tries=4, tosses=3, held=1, suit=0.3, size=52).items()}
        np.savez(tmp_path / f"score-{name}.npz", game=np.arange(n), ante=ante, boss=np.array(["x", "y"])[rng.integers(2, size=n)], won=rng.random(n) < p, target=target, most=most, main=np.array(["Straight"] * n), n_m_glass=glass, n_m_steel=rng.poisson(1, n), **same)
    A.lifts("z", draws=5)
    (a, b, share, passed), *steps = A.lifted("z")
    labels = [w for w, *_ in A.ways("z")]
    assert (a, b) == (labels[1], labels[-1]) and len(passed) == 6 and all(y > x for x, y in passed)
    assert [(labels.index(x), labels.index(y)) for x, y, *_ in steps] == [(1, 2), (2, 3), (4, 7)]
    assert sum(v for v, _ in share.values()) == pytest.approx(1)
    assert share["玻璃牌、钢铁牌"][0] == pytest.approx(0.5, abs=0.1) and share[A.BETTER][0] == pytest.approx(0.5, abs=0.12)  # 每个阶段，玻璃 0.25 × 0.4，打法 0.1，一样多
    assert all(abs(share[k][0]) < 0.08 for k in ("等级", "手牌、出牌、弃牌更多", "槽里备着的塔罗牌", "花色更集中、牌更少"))
    assert all(0 <= e < 0.3 for _, e in share.values())
    more, z = A.one_more("z", 5), np.load(tmp_path / "score-z.npz")
    on = z["ante"] == 5
    p = z["won"][on].mean()
    assert set(more) == set(A.ONE) and more["多 1 张玻璃牌"][0] == pytest.approx(100 * 0.4 * p * (1 - p), abs=3)  # 过关率不高不低时，大约是系数 × p(1 − p)
    assert more["升 1 级"][0] > 3 * more["升 1 级"][1] and abs(more["多 1 张钢铁牌"][0]) < 3  # 编的时候钢铁牌没有用
    assert [w for w, *_ in A.alike("z", 5)] == labels[1:] == [*[*A.STAGES][1:], "三次训练取平均", labels[-1]]
    assert [w for w, *_ in A.ways("mean0")] == labels[:-1]  # 现在就是取平均的那个，不重复


def test_skill_is_what_the_holdings_do_not_explain(monkeypatch):
    """三个版本：第二个家底更好、打得一样，第三个家底一样、打得更好。只有第三个该算出“打得更好”。"""
    rng, n = np.random.default_rng(2), 60_000

    def made(name, since):
        level, better = rng.normal(1.0 if name == "rich" else 0.0, 1.0, n), 0.5 * (name == "skilled")
        won = rng.random(n) < 1 / (1 + np.exp(-(1.0 + 0.8 * level + better)))
        zero = {c: np.zeros(n) for c in ("glass", "steel", "room", "tries", "tosses", "held", "flush", "suit", "size")}
        return {"game": np.arange(n), "ante": rng.integers(4, 9, n), "boss": rng.choice(["bl_wall", "bl_flint"], n), "won": won * 1.0, "level": level, **zero}

    monkeypatch.setattr(A, "doorway", made)
    got = A.skill(["old", "rich", "skilled"], draws=6)
    assert abs(got["rich"][0]) < 0.8 and got["skilled"][0] > 5 and 0 < got["skilled"][1] < 1.5


def test_withholding_resumes_where_it_stopped(tmp_path, monkeypatch):
    """一样样拿走：打到一半断了，打完的已经存下；再跑一遍只补没打的。从没见过那样东西的局，成绩就是照常打的那一份。"""
    n, rng, logs = 12, random.Random(1), []
    monkeypatch.setattr(A, "Env", lambda root, *_: Env(root, RICH, EASY))
    for g, root in enumerate(A.rounds.openings()[:n]):  # 目标分很低的局，随便走几步，长短不一
        env, log = Env(int(root), RICH, EASY), []
        while (legal := env.legal_actions()) and len(log) < 10 * g:
            log.append(rng.choice(legal))
            env.step(log[-1])
        logs.append(log)
    np.savez(tmp_path / "exam.npz", runs=np.array(["r"]))
    monkeypatch.setattr(A, "OUT", tmp_path)
    monkeypatch.setattr(A, "pair", lambda run: None)
    monkeypatch.setattr(A, "goods", lambda run: Stock(6))
    monkeypatch.setattr(A, "usual", lambda name, games: (logs, np.arange(n)))
    monkeypatch.setattr(A.rounds, "path", lambda name: tmp_path / "exam.npz")
    calls, size = [], lambda k: len(Stock(5, ",".join(A.WITHOUT[k])).ban)

    def play(nets, jobs, stock, block):
        assert stock == 5
        calls.append(len(jobs))
        if len(calls) == 2:
            raise KeyboardInterrupt
        return np.array([1000 * len(j[0][4].ban) + len(j[1]) for j in jobs])  # 不给几样，从第几步接着打

    monkeypatch.setattr(A, "play", play)
    with pytest.raises(KeyboardInterrupt):
        A.without("z", games=n)
    assert len(np.load(tmp_path / "without-z.npz")["cases"]) == 3
    A.without("z", games=n)
    z, names = np.load(tmp_path / "without-z.npz"), [k for k in A.WITHOUT if k != "照常"]
    first = np.array([A.meets(((int(r), None, 1.0), log, 5)) for r, log in zip(A.rounds.openings()[:n], logs)])[:, 1:]
    assert z["cases"].tolist() == names and (first < 0).any() and (first > 0).any()
    assert (z["stage"] == [np.where(first[:, i] < 0, np.arange(n), 1000 * size(k) + first[:, i]) for i, k in enumerate(names)]).all()
    assert sum(calls) == (first >= 0).sum() + calls[1]  # 只有断掉的那一批多打了一次
    A.without("z", games=n)
    assert len(calls) == 1 + -(-len(names) // 3)  # 都打过了就不再打


def test_going_on_from_the_first_offer_is_the_same_game(nets):
    """从第一次见到那样东西的地方接着打，和从头打，每一局走到的地方都一样。"""
    starts = [(r, RICH, EASY) for r in range(7_640, 7_652)]
    crew = Crew(5, 8, 4)
    crew.start([(*s, 0, Stock(5)) for s in starts])
    drive(*nets, crew, lambda x, _: nets[1](x).logp.argmax(1), lambda x, _: decide(x, nets[0]).greedy())
    logs, done = crew.logs(), crew.results()
    crew.close()
    logs, stage = [logs[i] for i in range(len(starts))], np.array([done[i]["stage"] for i in range(len(starts))])
    first, later, changed = np.array([A.meets((s, log, 5)) for s, log in zip(starts, logs)]), 0, 0
    for k in ("标准包", "力量", "四张改花色的牌"):
        at, ban = first[:, [*A.WITHOUT].index(k)], A.WITHOUT[k]
        whole = A.play(nets, [(*s, 0, Stock(5, ",".join(ban))) for s in starts], 5, workers=4)
        those, jobs = A.onward(starts, logs, at, 5, ban)
        some = stage.copy()
        some[those] = A.play(nets, jobs, 5, workers=4)
        assert (some == whole).all()
        later, changed = later + (at > 20).sum(), changed + (whole != stage).sum()
    assert later > 5 and changed > 3  # 真的有不少是从半路接着打的，也真的打得不一样了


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
