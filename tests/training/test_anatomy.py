"""牌局解剖：每个盲注一行的明细，和从动作记录直接数出来的一致；回归能找回造出来的规律。"""

from collections import Counter

import numpy as np
import torch
from balatro_rl import Env

from training.studies import anatomy, fire
from training.studies.anatomy import COLUMNS, FACTORS, Table, factors, fights, hazard, why
from training.crew import tour
from training.models import PlayNet
from training.encoding import DEVICE, MASKS
from training.shopnet import ShopNet


def test_fights():
    """没练过的网络打几局：过了几个盲注、出牌弃牌次数、总分都对得上，过关的盲注总分够，输的不够。"""
    torch.manual_seed(0)
    roots = list(range(1_321_000, 1_321_024))
    logs, stage = tour(PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE), 3, roots)
    rows, did = [], Counter()
    for i, (root, log) in enumerate(zip(roots, logs)):
        r, n = fights(i, root, log)
        rows, did = rows + r, did + n
    t = Table(np.array(rows, np.float32), len(roots))
    assert t.x.shape == (sum(a[0] == "play_blind" for log in logs for a in log), len(COLUMNS))
    assert (t.stage == stage).all() and (t[t["ante"] == 1].end() == stage[t[t["ante"] == 1]["game"].astype(int)]).all()
    assert t["plays"].sum() == did["play"] == sum(a[0] == "play" for log in logs for a in log) and t["discards"].sum() == did["discard"]
    assert ((t["total"] >= t["target"]) == (t["won"] == 1)).all() and (t["best"] <= t["total"]).all() and (t["big"] <= t["plays"]).all()
    assert did["buy_and_use"] == did["buy_and_use", "星球牌"] + did["buy_and_use", "商店里"] and did["use"] == sum(did["use", w] for w in ("星球牌", "商店里", "战斗中"))
    lost = t[t["won"] == 0]
    assert np.isclose(why(lost)[:3].sum(), 1) and np.isclose(hazard(t)[0], 1 - (stage >= 1).mean())


def burner(root):
    """一局专挑幻灵包开、专拿火祭的，标准包里的牌也拿。目标分缩到千分之一，前期后期都拿得到火祭，牌组里也有东西可烧。
    返回动作记录，和每次拿火祭的 (第几步, 拿之前的局面, 毁掉的牌)。"""
    env, log, fires, done = easy(root), [], [], False
    while not done:
        obs, legal = env.observe(), env.legal_actions()
        kinds = {a[0]: a for a in legal}
        packs = [a for a in legal if a[0] == "open_pack" and obs["shop_packs"][a[1]][0].split("_")[1] in ("spectral", "standard")]
        fire = [a for a in legal if a[0] == "pick" and obs["pack"][a[1]] == "c_immolate"]
        cards = [a for a in legal if a[0] == "pick" and not isinstance(obs["pack"][a[1]], str)]
        a = next(iter(fire + cards + packs), None) or next(kinds[k] for k in ("play_blind", "play", "skip_pack", "leave_shop") if k in kinds)
        done = env.step(a)[1]
        if a in fire:
            whole = lambda o: Counter(tuple(c) for c in anatomy.whole_deck(o))
            fires.append((len(log), obs, whole(obs) - whole(env.observe())))
        log.append(a)
    return log, fires


easy = lambda root: Env(root, None, 0.001)


def test_fire(monkeypatch):
    """火祭拿了几次、几次烧掉带强化的牌：和逐张比对拿之前、拿之后的牌组数出来的一样。"""
    monkeypatch.setattr(anatomy, "Env", easy)
    did, picked, burnt = Counter(), Counter(), Counter()
    for root in range(1_322_000, 1_322_060):
        log, fires = burner(root)
        did += fights(0, root, log)[1]
        for _, obs, gone in fires:
            when = "前期" if obs["ante"] < 5 else "后期"
            picked[when] += 1
            burnt[when] += any(c[2] or c[3] or c[4] for c in gone)
            assert sum(gone.values()) == 5
    for when in ("前期", "后期"):
        assert 0 < burnt[when] < picked[when]
        assert did["火祭", when] == picked[when] and did["火祭", when, "烧掉强化"] == burnt[when]


def test_second_choice(monkeypatch):
    """要拿火祭的每个时候都找得到，换成的第二选择是能走的、不是火祭的一步。"""
    monkeypatch.setattr(fire, "Env", easy)
    torch.manual_seed(0)
    nets, roots = (PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)), range(1_322_000, 1_322_040)
    logs, fires = zip(*map(burner, roots))
    found = fire.moments(nets, 3, roots, logs)
    assert len(found) == sum(map(len, fires)) > 5
    for (root, log, act, rest, ante, marks, cash), (at, obs, _) in zip(found, (x for some in fires for x in some)):
        env = easy(root)
        for a in log:
            env.step(a)
        assert len(log) == at and env.observe()["pack"][act[1]] == "c_immolate" and rest != act and rest in env.legal_actions()
        assert (ante, marks, cash) == (obs["ante"], sum(c[2] is not None or c[3] is not None or c[4] is not None for c in obs["hand"]), obs["dollars"])


def test_strikes(monkeypatch):
    """手里第一次有必过的牌，是哪一步、当场打完能留几张蓝封：和把 218 种出法各试打一遍看到的一样。之后多打几手、多弃几次、留住几张也对得上。"""
    monkeypatch.setattr(anatomy, "Env", lambda root: Env(root, blue_deck(), 0.4))
    torch.manual_seed(1)
    roots, logs, want = list(range(1_323_000, 1_323_016)), [], []
    for root in roots:
        env, log, rng, done = Env(root, blue_deck(), 0.4), [], np.random.default_rng(root), False
        now = None
        while not done and len(log) < 40:
            obs, legal = env.observe(), env.legal_actions()
            a = min(legal, key=lambda x: {"use": 0, "leave_shop": 1}.get(x[0], 2))  # 商店里什么都不买，蓝封给的星球牌马上用掉
            if obs["phase"] == "blind_select":
                a, row, now = ("play_blind",), [obs["ante"], 0, 0], None
            elif obs["phase"] == "hand":
                a = [("discard" if obs["discards_left"] and rng.random() < 0.4 else "play", x) for x in (int(rng.choice(MASKS)),)][0]
                if a not in legal:
                    a = next(x for x in legal if x[0] == a[0])
                if now is None:
                    wins = [x[1] for x in legal if x[0] == "play" and wins_now(env, x[1], obs["hand"])]
                    if wins:
                        now = max(blue_left(obs, m) for m in wins)
                if now is not None:
                    row[1 if a[0] == "play" else 2] += 1
            events, before = None, obs
            _, done, events = env.step(a)
            log.append(a)
            if any(e[0] in ("blind_defeated", "won") for e in events):
                if now is not None:
                    kind = next(e[1] for e in events if e[0] == "hand_scored")
                    want.append([row[0], now, blue_left(before, a[1]), before["levels"][kind] >= max(before["levels"].values()), row[1] - 1, row[2], 1])
                now = None
            elif any(e[0] == "lost" for e in events) and now is not None:
                want.append([row[0], now, 0, 0, row[1], row[2], 0])
        if now is not None and not done:  # 打到一半停下的那一场
            want.append([row[0], now, 0, 0, row[1], row[2], 0])
        logs.append(log)
    x = anatomy.strikes(roots, logs)
    got = x[:, [anatomy.STRIKES.index(c) for c in ("ante", "now", "kept", "main", "plays", "discards", "won")]]
    assert len(want) > 15 and np.array_equal(got, np.array(want, np.float32))
    n, col = anatomy.habits(x, 16), lambda c: x[:, anatomy.STRIKES.index(c)]
    assert (col("blue") > 0).all() and n["cases"] == len(x) and n["idle"] == 0 and 0 < col("main").sum() < col("won").sum()
    assert np.isclose(n["kept"], col("kept").mean()) and n["lost"] == (col("won") == 0).mean() > 0 and n["less"] == (col("kept") < col("now")).mean() > 0
    assert (col("got") <= np.minimum(col("kept"), 2)).all() and col("got").sum() > 0  # 消耗牌只有两个空位


blue_deck = lambda: {"deck": [(s, r, None, None, "Blue" if r % 3 == 0 else None) for s in ("Spades", "Hearts") for r in range(2, 15) for _ in range(2)]}
blue_left = lambda obs, m: sum(c is not None and c[4] == "Blue" and not c[6] and not m >> i & 1 for i, c in enumerate(obs["hand"]))  # 失效的不算


def test_small(monkeypatch):
    """小牌打来干什么，数出来的和照定义一手一手看的一样。两种牌组：一种没有蓝封，会有白打的；一种有。"""
    plain = {"deck": [(s, r, None, None, None) for s in ("Spades", "Hearts", "Clubs", "Diamonds") for r in range(2, 15)]}
    seen = Counter()
    for deck, scale in ((plain, 0.5), (blue_deck(), 0.4)):
        monkeypatch.setattr(anatomy, "Env", lambda root: Env(root, deck, scale))
        roots, logs = list(range(1_323_100, 1_323_124)), []
        for root in roots:
            env, log, rng, done = Env(root, deck, scale), [], np.random.default_rng(root), False
            while not done and len(log) < 40:
                obs, legal = env.observe(), env.legal_actions()
                if obs["phase"] == "hand":
                    kind = "discard" if obs["discards_left"] and rng.random() < 0.6 else "play"
                    legal = [a for a in legal if a[0] == kind]
                    a = legal[rng.integers(len(legal))]
                else:
                    a = min(legal, key=lambda x: {"play_blind": 0, "use": 0, "leave_shop": 1}.get(x[0], 2))
                done = env.step(a)[1]
                log.append(a)
            logs.append(log)
        n = anatomy.small(roots, logs)
        assert n == plain_small(roots, logs, deck, scale)
        for key, v in n.items():
            seen.update({w: v for w in key[2:]})
    assert min(seen[w] for w in ("过关", *anatomy.WHY)) > 0  # 每一种都碰到过


def test_late(monkeypatch):
    """走到第 8 底注的局：牌组什么样、最大的一手是什么。目标分压到极低，让随便打的也能走到。"""
    monkeypatch.setattr(anatomy, "Env", lambda root: Env(root, None, 0.001))
    roots, logs, want, stage, suits = list(range(1_323_200, 1_323_210)), [], [], [], []
    for root in roots:
        env, log, rng, done, wins, best, row = Env(root, None, 0.001), [], np.random.default_rng(root), False, 0, (-1, None), None
        used, offers, before = Counter(), [0, 0, 0, 0], None
        while not done and len(log) < 400:
            obs, legal = env.observe(), env.legal_actions()
            kind = "play" if obs["phase"] == "hand" else "play_blind" if obs["phase"] == "blind_select" else None
            some = [a for a in legal if a[0] == kind] or [a for a in legal if a[0] in ("open_pack", "pick", "skip_pack", "leave_shop")] or legal
            a = some[rng.integers(len(some))]
            if a[0] == "play_blind" and obs["ante"] == 8 and row is None:
                deck = [c for zone in ("hand", "unseen", "discard") for c in obs[zone]]
                plain = [c for c in deck if c[2] != "m_stone"]
                row = [max(sum(c[0] == s for c in plain) for s in ("Spades", "Hearts", "Clubs", "Diamonds")) / len(deck), max(sum(c[1] == r for c in plain) for r in range(2, 15)), len(deck)]
            used[obs["pack"][a[1]] if a[0] == "pick" else None] += 1
            seal = 2 * any(c is not None and c[4] == "Blue" for zone in ("hand", "unseen", "discard") for c in obs[zone])
            new = obs["pack"] if before == "open_pack" and obs["phase"] == "tarot_pack" else [x for x, _ in obs["shop"]] if before == "play" and obs["phase"] == "shop" else []
            offers[seal] += sum(c in anatomy.SUIT_CARDS for c in new)
            offers[seal + 1] += a[0] == "pick" and obs["pack"][a[1]] in anatomy.SUIT_CARDS
            before = a[0]
            _, done, events = env.step(a)
            log.append(a)
            for e in events:
                wins += e[0] in ("blind_defeated", "won")
                if e[0] == "hand_scored" and obs["ante"] == 8:
                    best = max(best, (e[4], e[1]), key=lambda x: x[0])
        logs.append(log)
        suits.append([max(used[c] for c in ("c_star", "c_moon", "c_sun", "c_world")), *offers])
        stage.append(wins)
        if wins >= 21:
            want.append([wins == 24, *row, anatomy.HANDS.index(best[1])])
    got = anatomy.late(roots, logs, stage)
    assert len(want) > 2 and np.allclose(got, np.array(want, np.float32)) and got[:, 3].std() > 0
    assert anatomy.pushed(roots, logs).tolist() == suits and (np.sum(suits, 0) > 0).all()


def plain_small(roots, logs, deck, scale):
    """每一手小牌打来干什么，照定义一手一手数。有没有必过的牌，是把 218 种出法各试打一遍看的。"""
    n = Counter()
    for root, log in zip(roots, logs):
        env = Env(root, deck, scale)
        for a in log:
            if a[0] == "play":
                obs, trial = env.observe(), env.clone()
                events = trial.step(a)[2]
                kind = [e[1] for e in events if e[0] == "hand_scored"]
                if kind and kind[0] in ("High Card", "Pair", "Two Pair", "Three of a Kind"):
                    n[obs["ante"], kind[0]] += 1
                    if any(e[0] in ("blind_defeated", "won") for e in events):
                        n[obs["ante"], kind[0], "过关"] += 1
                    elif any(wins_now(env, x[1], obs["hand"]) for x in env.legal_actions() if x[0] == "play"):
                        left = [c for c in obs["hand"] + obs["unseen"] if c is not None]
                        n[obs["ante"], kind[0], "找蓝封或黄金牌" if any(c[4] == "Blue" and not c[6] for c in left) else "白打"] += 1
                    else:
                        n[obs["ante"], kind[0], "最后一手" if obs["hands_left"] == 1 else "弃牌用完了" if not obs["discards_left"] else "还有弃牌"] += 1
            env.step(a)
    return n


def wins_now(env, mask, hand):
    """照原样复制一份，打出去试试，过不过关。里面有暗牌的，把看不见的牌重抽 30 次，次次过关才算。"""
    dark = any(c is None for i, c in enumerate(hand) if mask >> i & 1)
    for seed in range(30 if dark else 1):
        trial = env.clone()
        if dark:
            trial.resample_hidden(seed)
        if not any(e[0] in ("blind_defeated", "won") for e in trial.step(("play", mask))[2]):
            return False
    return True


def test_factors():
    """造一批第 5 底注的局：等级每多 1 级，过关的对数几率多 0.4，其他都不起作用。回归要找得回来，边际效应要对。"""
    rng, n = np.random.default_rng(0), 20_000
    x = np.zeros((n, len(COLUMNS)), np.float32)
    put = lambda name, v: x.__setitem__((slice(None), COLUMNS.index(name)), v)
    put("game", np.arange(n)), put("ante", 5), put("top", rng.integers(1, 12, n)), put("cash", rng.integers(0, 40, n)), put("size", rng.integers(48, 56, n))
    p = 1 / (1 + np.exp(-0.4 * (x[:, COLUMNS.index("top")] - 6)))
    won = rng.random(n) < p
    found = factors(Table(x, n, np.where(won, 15, 12)), 5)
    names = list(FACTORS)
    assert abs(found[names.index("最高的牌型等级，多 1 级")] - 0.4 * (p * (1 - p)).mean()) < 0.003
    assert abs(found[names.index("钱，多 5 元")]) < 0.004 and abs(found[names.index("牌组，多 1 张")]) < 0.004


def test_big_hands():
    """“大牌”是顺子、同花和更大的牌型；一手没有强化的大牌按当时等级算分。"""
    assert "Straight" in anatomy.BIG and "Flush" in anatomy.BIG and "Three of a Kind" not in anatomy.BIG
    levels = dict.fromkeys(anatomy.HANDS, 1)
    low, high = anatomy.clean(levels), anatomy.clean(levels | {"Straight": 10})
    assert 250 < low < 320 and high > 10 * low


def test_groups():
    """按“一手大牌占目标分的几成”和花色集中程度分档：每一档的通过率就是那几行的平均，空的档是 nan。"""
    n = 400
    x = np.zeros((n, len(COLUMNS)), np.float32)
    put = lambda name, v, on=slice(None): x.__setitem__((on, COLUMNS.index(name)), v)
    put("game", np.arange(n)), put("ante", 5), put("slot", 2), put("target", 1000), put("one", np.repeat([100, 200, 600, 2000], 100))
    put("won", np.tile([1, 0, 0, 0], 100)), put("won", 1, slice(300, 400))
    assert np.allclose(anatomy.by_power(Table(x, n)), [0.25, 0.25, np.nan, 0.25, 1], equal_nan=True)
    put("slot", 0), put("main", anatomy.HANDS.index("Flush")), put("suit", np.repeat([0.26, 0.28, 0.32, 0.5], 100))
    stage = np.where(np.arange(n) < 200, 12, 15)
    assert np.allclose(anatomy.by_suit(Table(x, n, stage), 5, "Flush"), [0, 0, 1, 1])
    assert len(Table(x, n, stage)[x[:, COLUMNS.index("main")] == anatomy.HANDS.index("Straight")]) == 0


def test_guess():
    """只看“一手大牌占目标分的几成”猜通过率：用的是别的底注同一档的通过率。"""
    n = 400
    x = np.zeros((n, len(COLUMNS)), np.float32)
    put = lambda name, v: x.__setitem__((slice(None), COLUMNS.index(name)), v)
    put("ante", np.repeat([2, 8], 200)), put("slot", 2), put("target", 1000)
    put("one", np.concatenate([np.full(200, 600), np.repeat([600, 100], 100)]))  # 第 2 底注全是六成；第 8 底注一半六成、一半一成
    put("won", np.concatenate([np.tile([1, 1, 1, 0], 50), np.ones(100), np.zeros(100)]))
    got = anatomy.by_ante([Table(x[:300], n), Table(x[300:], n)])
    assert list(got) == [2, 8] and got[2][0] == got[8][0] == 200
    assert np.allclose(got[2][1], [np.nan, np.nan, np.nan, 0.75, np.nan], equal_nan=True) and np.allclose(got[8][1], [0, np.nan, np.nan, 1, np.nan], equal_nan=True)
    assert got[2][3] == 0.75 and got[2][4] == 1  # 别的底注里六成的全过了
    assert got[8][3] == 0.5 and got[8][4] == 0.75  # 不到一成半的那一档别处没有，只按六成的那一半猜


def test_boost():
    """强化放大了几倍：只算打出过大牌的盲注，取中位数；太少的底注不给数。"""
    n = 300
    x = np.zeros((n, len(COLUMNS)), np.float32)
    put = lambda name, v: x.__setitem__((slice(None), COLUMNS.index(name)), v)
    put("ante", np.repeat([3, 4], [250, 50])), put("one", 200), put("big", np.concatenate([np.zeros(50), np.ones(250)]))
    put("extra", np.concatenate([np.full(50, 9999), np.repeat([200, 500], [90, 110]), np.full(50, 400)]))
    assert anatomy.boost(Table(x, n), 3) == 2.5 and np.isnan(anatomy.boost(Table(x, n), 4))


def test_routes():
    """按蓝封张数和主牌型分组数局：几局、几局过了这个底注、几局通关。"""
    x = np.zeros((5, len(COLUMNS)), np.float32)
    put = lambda name, v: x.__setitem__((slice(None), COLUMNS.index(name)), v)
    put("game", np.arange(5)), put("ante", 5), put("suit", [0.5, 0.3, 0.4, 0.3, 0.4]), put("Blue", [0, 0, 1, 2, 3])
    put("main", [anatomy.HANDS.index(h) for h in ("Straight", "Flush", "Flush", "Flush", "Flush")])
    got = anatomy.routes(Table(x, 5, np.array([24, 14, 15, 24, 24])), 5)
    assert got.tolist() == [[[1, 1, 1], [1, 0, 0], [0, 0, 0]], [[0, 0, 0], [1, 1, 0], [1, 1, 0]], [[0, 0, 0], [2, 2, 2], [1, 1, 1]]]
    assert anatomy.bare("Straight", 10) > 2 * anatomy.bare("Flush", 10) and anatomy.bare("Flush", 1) > anatomy.bare("Straight", 1)
