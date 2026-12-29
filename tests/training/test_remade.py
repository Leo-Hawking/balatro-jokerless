"""牌组追踪、接力、记票：每次改动都记全了，换人接手的地方找得对，同点数的牌换一张不算两种做法。"""

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from balatro_rl import EDITIONS, ENHANCEMENTS, HANDS, SEALS, SUITS, Env  # noqa: E402

from training.studies import ballots, relay, remade  # noqa: E402
from training.encoding import CODE, DEVICE, PAD, PICKS, WIDE  # noqa: E402
from training.studies.journey import whole_deck  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.shopnet import visit  # noqa: E402

RICH = {"dollars": 200, "levels": {h: 30 for h in HANDS}}
easy = lambda root: Env(root, RICH, 0.0005)


def wander(root, steps=400):
    """乱打一局，多开包、多用牌。返回动作记录、走过的局面（连同当时的一份拷贝）和最后的牌组。"""
    env, rng, log, seen = easy(root), np.random.default_rng(root), [], []
    for _ in range(steps):
        legal = env.legal_actions()
        if not legal:
            break
        fun = [a for a in legal if a[0] in ("pick", "use", "open_pack")]
        some = fun if fun and rng.random() < 0.8 else legal
        seen.append(env.observe() | {"env": env.clone()})
        log.append(some[rng.integers(len(some))])
        env.step(log[-1])
    return log, seen, whole_deck(env.observe())


@pytest.fixture(scope="module")
def games():
    return {r: wander(r) for r in range(24)}


def test_number_and_back():
    """编号取得回来，每种牌一个号。"""
    every = [(s, r, e, d, w) for s in SUITS for r in range(2, 15) for e in (None, *ENHANCEMENTS) for d in (None, *EDITIONS) for w in (None, *SEALS)]
    codes = np.array([remade.number(c) for c in every])
    assert len(set(codes.tolist())) == len(every) and codes.max() < remade.NONE
    rank, suit, *rest = remade.parts(codes)
    assert all((SUITS[s], r) == c[:2] for s, r, c in zip(suit, rank, every))
    for got, names, i in zip(rest, (ENHANCEMENTS, EDITIONS, SEALS), (2, 3, 4)):
        assert [names[k - 1] if k else None for k in got] == [c[i] for c in every]


def test_every_change_is_written_down(games, monkeypatch):
    """开局的 52 张加上记下的每一次改动，正好是最后的牌组；十几种改法都见过。"""
    monkeypatch.setattr(remade, "Env", easy)
    whos, start = Counter(), Counter(remade.number(c) for c in whole_deck(easy(0).observe()))
    for r, (log, seen, last) in games.items():
        decks, moves, aims, offers, hands = remade.follow((r, r, log))
        have = Counter(start)
        for _, _, _, who, before, after, *_ in moves:
            whos[remade.ITEMS[who]] += 1
            if before != remade.NONE:
                assert have[before] > 0
                have[before] -= 1
            if after != remade.NONE:
                have[after] += 1
        assert +have == Counter(remade.number(c) for c in last) == Counter(int(c) for c in decks[8] if c != remade.NONE)
        antes = {o["ante"] for o in seen if o["phase"] == "blind_select"}
        assert {a for a in range(1, 9) if decks[a - 1, 0] != remade.NONE} == {a for a in antes if 1 <= a <= 8}
        assert sum(x[5] for x in offers) >= sum(1 for a, o in zip(log, seen) if a[0] == "pick" and isinstance(o["pack"][a[1]], tuple))
        assert (hands >= 0).all() and all(x[2] in range(len(remade.ITEMS)) for x in aims)
    assert len(whos) > 14 and {"standard", "c_death", "c_hanged_man"} <= set(whos)


def test_handover_at_the_fifth_ante(games, monkeypatch):
    """接手的地方是第 5 底注第一次选盲注；没走到的局不要。"""
    monkeypatch.setattr(relay, "Env", easy)
    got = {r: relay.handover((r, log)) for r, (log, *_) in games.items()}
    for r, (_, seen, _) in games.items():
        want = next((i for i, o in enumerate(seen) if o["phase"] == "blind_select" and o["ante"] == relay.AT), None)
        assert got[r] == want
    assert any(v is not None for v in got.values())


def test_the_same_ranks_are_one_choice():
    """A♠ 换成 A♥ 不算两种做法；出和弃、点数不同都算；用塔罗牌只看用的是哪一张。"""
    hand = [("Spades", 14), ("Hearts", 14), ("Spades", 9), ("Clubs", 5)]
    codes = [CODE[(*c, None, None, None, False, False)] for c in hand] + [PAD] * (WIDE - 4)
    rows = []
    for kinds, masks in (((0, 0, 0, 0), (0b0101, 0b0110, 0b0101, 0b0101)), ((0, 1, 0, 0), (0b0101, 0b0101, 0b1001, 0b0101)), ((2, 2, 3, 2), (1, 1, 1, 1))):
        subs = [PICKS.index(m) for m in masks]
        rows.append([0, 1, 0, 3, 4, *kinds, *subs, *masks, *[0] * 4, *[0.1] * 12, *[0] * 3, *codes])
    play = np.array(rows, float)
    assert play.shape[1] == 36 + WIDE
    assert ballots.kinds(ballots.chosen(play)[:, :3]).tolist() == [2, 3, 2]
    assert ballots.kinds(ballots.chosen(play, loose=True)[:, :3]).tolist() == [1, 3, 2]


def test_which_situation(games):
    """记票时分得清是在货架前、拆哪种包、还是在选盲注。"""
    names = {"shop": "货架前", "planet_pack": "天体包", "tarot_pack": "塔罗包", "spectral_pack": "幻灵包", "standard_pack": "标准包", "blind_select": "选盲注"}
    some = [o for _, seen, _ in games.values() for o in seen if o["phase"] in names and len([c for c in o["hand"] if c]) <= 12]
    picked = [o for k in names for o in [x for x in some if x["phase"] == k][:12]]
    assert {o["phase"] for o in picked} == set(names)
    _, x = visit(PlayNet(goal=8).to(DEVICE).eval(), picked, [o["env"] for o in picked], 5)
    assert [ballots.SITUATIONS[i] for i in ballots.situation(x.item, x.valid).tolist()] == [names[o["phase"]] for o in picked]
