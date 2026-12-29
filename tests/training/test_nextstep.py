"""第 12、13 份报告的算法：挑和量分开、份数和通关率的关系、同一局面成对相减、摊到全部开局、把局面写成话。"""

import numpy as np
import pytest

from training.studies import nextstep
from training.reporting import report_next


def test_halves_do_not_reward_luck():
    # 三个选项其实一样好，每个走 16 遍。直接挑看着最好的会以为自己赚了，挑和量分开就不会
    rng = np.random.default_rng(0)
    draws = [rng.normal(0, 1, (3, 16)) for _ in range(4000)]
    naive = np.mean([t.mean(1).max() - t.mean(1)[0] for t in draws])
    assert naive > 0.15 and abs(np.mean([nextstep.halves(t) for t in draws])) < 0.02


def test_halves_find_a_better_option():
    t = np.array([[0.2] * 16, [0.5] * 16, [0.1] * 16])
    assert abs(nextstep.halves(t) - 0.3) < 1e-9 and nextstep.halves(np.array([[0.5] * 16, [0.2] * 16])) == 0


def test_apart_takes_out_the_noise():
    rng = np.random.default_rng(1)
    seen = [nextstep.apart(rng.normal(0, 0.1, (3, 1)) + rng.normal(0, 1, (1, 16)) + rng.normal(0, 0.3, (3, 16))) for _ in range(6000)]
    assert abs(np.mean(seen) - 0.01) < 0.001


def test_more_recovers_limit_and_loss(monkeypatch):
    # 按“上限 0.3 − 损失 0.06 ÷ 份数”造三组成绩，应该原样找回来
    x = np.zeros((3, 10000))
    for i, k in enumerate((1, 2, 3)):
        x[i, : round((0.3 - 0.06 / k) * 10000)] = 1
    monkeypatch.setattr(nextstep, "pile", lambda: dict(zip("abc", x)))
    top, lost, far = nextstep.more("abc", draws=50)
    assert abs(top - 0.3) < 1e-3 and abs(lost - 0.06) < 2e-3 and abs(far[5][3] - 0.06 * (1 / 3 - 1 / 5)) < 1e-3
    assert far[7][1] <= far[7][0] <= far[7][2]


def test_duel_averages_a_position_before_the_error(monkeypatch):
    who = np.array([(p, 1 + p, 0, 0, arm, r) for p in range(2) for r in range(2) for arm in range(2)])
    stage = np.array([24, 24, 0, 24, 24, 24, 24, 24])  # 第一个局面改了多通关一半，第二个没有差别
    monkeypatch.setattr(nextstep, "load", lambda name: {"who": who, "stage": stage})
    was, now, more, error = nextstep.duel("x", 0, 1)["通关"]
    assert (was, now, more) == (0.75, 1.0, 0.25) and error > 0 and nextstep.duel("x", 0, 1, lambda w: w[:, 1] == 1)["n"] == 1


def test_sifted_compares_inside_a_position_and_sorts_by_certainty(monkeypatch):
    # 两类做法，每类 40 个局面，各走 2 遍。第一类真的多 0.2，第二类没有差别
    rng = np.random.default_rng(3)
    who = np.array([(k, 0, 1, arm, r) for k in range(80) for r in range(2) for arm in range(2)])
    base = rng.random(80)[who[:, 0]]  # 每个局面自己的好坏，成对相减以后应该消掉
    chance = np.zeros((len(who), 8))
    chance[:, 7] = base + 0.2 * (who[:, 0] < 40) * who[:, 3] + rng.normal(0, 0.01, len(who))
    z = {
        "who": who, "stopped": np.ones(len(who), bool), "chance": chance, "stage": np.zeros(len(who), int), "often": np.array([1.5, 0.5]),
        "tags": np.array([(k // 40, 0, k, 0, 1, 10) for k in range(80)]), "kinds": np.array([repr(("pick", "c_death")), repr(("reroll", ""))]),
    }  # fmt: skip
    monkeypatch.setattr(nextstep, "load", lambda name: z)
    (first, more, error, n, often), second = nextstep.sifted("x")
    assert first == ("pick", "c_death") and abs(more - 0.2) < 0.01 and error < 0.01 and (n, often) == (40, 1.5) and abs(second[1]) < 0.01


def test_recheck_keeps_the_option_picked_the_first_time(monkeypatch):
    # 第一遍看着是第 2 个选项好，复查时第 1 个更好：量的仍是第 2 个
    row = lambda values, repeats: (np.array([(0, 1, 3, w, r) for w in range(3) for r in range(repeats)]), np.repeat(values, repeats))
    (a, x), (b, y) = row([0.2, 0.3, 0.6], 16), row([0.2, 0.5, 0.1], 96)
    pack = lambda who, v: {"who": who, "stopped": np.ones(len(v), bool), "chance": np.stack([np.zeros(len(v))] * 7 + [v], 1), "stage": np.zeros(len(v), int)}
    monkeypatch.setattr(nextstep, "load", {"think-regret": pack(a, x), "think-worst": pack(b, y)}.get)
    [(kind, first, again, error, best)] = nextstep.recheck()
    assert (kind, best) == ("shop", 2) and abs(first - 0.4) < 1e-9 and abs(again + 0.1) < 1e-9 and error < 1e-9


def test_positions_and_moves_in_words():
    glass, plain = ("Hearts", 7, "m_glass", None, None, False, False), ("Spades", 14, None, None, None, False, False)
    o = {
        "ante": 3, "next_blind": "Boss", "blinds": ["bl_small", "bl_big", "bl_wall"], "phase": "tarot_pack", "consumables": [("c_justice", 1)], "pack": ["c_death", "c_sun"], "hand": [glass, plain],
        "dollars": 12, "levels": {"Straight": 4, "Flush": 1}, "unseen": [plain, glass], "discard": [], "shop": [], "shop_packs": [], "shop_vouchers": [], "skip_tags": ["tag_double", "tag_investment"], "reroll_cost": 5,
    }  # fmt: skip
    text = report_next.scene(o)
    assert "死神" in text and "玻璃牌 2 张" in text and "顺子 4 级" in text and "4 张" in text
    assert report_next.say(o, ("pick", 0, (1, 0))) == f"拿死神，把 {report_next.face(plain)} 变成 {report_next.face(glass)}"
    assert report_next.say(o, ("use", 0, 0b10)) == f"用掉正义，贴在 {report_next.face(plain)}" and report_next.say(o, ("skip_pack",)) == "包里的都不要"
    o |= {"phase": "blind_select", "next_blind": "Big"}
    assert report_next.say(o, ("skip_blind",)) == "跳过，拿投资标签"


def test_held_cards_remember_the_blind_they_came_in():
    got = {"c_justice": [], "c_death": []}
    nextstep.since(got, ["c_justice"], 2)
    nextstep.since(got, ["c_justice", "c_death", "c_justice"], 4)
    assert got == {"c_justice": [2, 4], "c_death": [4]}
    nextstep.since(got, ["c_justice"], 5)  # 各卖掉一张，划掉早的
    assert got == {"c_justice": [4], "c_death": []}


def test_last_shop_counts_quiet_openings_as_zero(monkeypatch):
    """触发的局面先把几次重抽平均，再摊到全部开局；没触发的开局差是 0。"""
    end = np.full((2, 2, 4), 23)
    end[0, :, 0], end[0, :, 2], end[1, 0, 2] = 24, 24, 24  # 第一局怎么打都赢；第二局一直买的话，两次里赢一次
    x = {"root": np.arange(5), "stage": np.array([24, 3, 24, 5, 23]), "game": np.array([0, 3]), "cash": np.array([50, 10]), "end": end}
    monkeypatch.setattr(nextstep, "load", lambda name: x if name == "lastshop-vote" else None)
    out = nextstep.last_shop()["vote"]
    assert out["p8"][0] == pytest.approx(0.4) and out["hit"] == 2 and out["tries"] == 2
    rate, hit, whole = out["arms"][2]
    assert rate == pytest.approx(0.75) and hit[0] == pytest.approx(0.25) and whole[0] == pytest.approx(0.1)
    assert out["arms"][3][1][0] == pytest.approx(-0.5) and out["rich"][0] == 1


def test_two_steps_and_make_room_average_a_position_first(monkeypatch):
    """每个局面先自己平均，再算局面之间的差。看两步只打了第一步会变的局面，没打的不能当成没通关。"""
    kind, changed = np.array(["正义+死神"] * 8 + ["别的"] * 4), np.array([True] * 6 + [False] * 6)
    where = np.repeat(np.arange(6), 2)
    stage = np.stack([np.where(np.arange(12) % 2, 24, 3), np.where(where < 3, 24, 3)], 1)  # 看一步：每个局面赢一半；看两步：前三个全赢，后三个全输
    twice = {"where": where, "stage": stage, "kind": kind, "changed": changed, "used": np.stack([np.zeros(12, bool), changed], 1)}
    room = {"who": np.array([[i, r, w, 1, 5] for i in (0, 2) for r in range(2) for w in range(2)]), "stage": np.array([24, 24, 3, 24, 3, 3, 3, 3]), "gain": np.array([0.1, -9.0, 0.3]), "n_games": np.array(3), "n_all": np.array(12)}
    monkeypatch.setattr(nextstep, "load", lambda name: {"twice": twice, "makeroom": room}[name])
    out = nextstep.two_steps()
    assert set(out) == {"正义+死神", "合起来"} and out["正义+死神"]["one"] == out["正义+死神"]["two"] == 0.5 and out["正义+死神"]["diff"][0] == 0
    assert out["正义+死神"]["n"] == 8 and out["正义+死神"]["played"] == 6 and out["正义+死神"]["moved"] == 0.75 and out["正义+死神"]["used"].tolist() == [0, 0.75]
    x = nextstep.make_room()  # 第 1 个局面没有能用的牌，没打
    assert (x["n"], x["times"], x["often"]) == (2, 2, 0.25) and x["own"] == pytest.approx(0.25) and x["room"] == pytest.approx(0.5) and x["guess"] == pytest.approx(0.2)
    assert x["diff"][0] == pytest.approx(0.25) and x["game"][0] == pytest.approx(0.0625)


def test_credit_compares_with_the_same_moment(monkeypatch):
    """每局两个决定，价值头一直估 0.5：离店的局全赢，留下的全输。λ=1 时离店比同一时候的平均高 0.5，和整体偏高偏低无关。"""
    n = 200
    game, step = np.repeat(np.arange(n), 2), np.tile([0, 1], n)
    won = np.repeat(np.arange(n) % 2, 2).astype(float)
    kind = np.where(step == 0, 1 - won, 2).astype(int)  # 第一步：赢的局离店（0），输的局换货（1）；第二步都是开包
    lams, value = np.array([0.0, 0.9, 1.0]), np.full(2 * n, 0.5)
    late = won - 0.5
    adv = np.stack([np.where(step == 1, late, lam * late) for lam in (0.0, 0.9, 1.0)] + [late], 1).astype(np.float32)
    names = np.array(["leave_shop", "reroll", "open_pack", "buy_card", "pick", "use", "buy_voucher", "buy_and_use"])
    data = {"game": game, "place": step, "kind": kind, "card": np.full(2 * n, -1), "ante": step + 1, "free": np.ones(2 * n), "value": value, "won": won, "win": adv, "lams": lams, "blinds": np.array([0.9]), "names": names}
    monkeypatch.setattr(nextstep, "load", lambda name: data)
    x = nextstep.credits()
    leave = {k: v for k, *v in x["rows"]}["离店"]
    assert leave[0] == n // 2 and leave[1][0] == pytest.approx(0.45) and leave[2][0] == pytest.approx(0.5) and leave[3][0] == pytest.approx(0.05)
    assert x["low"][0] == pytest.approx(0, abs=1e-9) and x["first"] == (0.5, 0.5) and x["blind"][0][0] == pytest.approx(0.5)


def test_guesses_are_compared_inside_a_kind(monkeypatch):
    """两类做法平均差得远、同一类里猜的全是反的，相关应该是负的。"""
    kind, step = np.repeat([0, 1], 50), np.tile(np.arange(50) / 1000, 2)
    monkeypatch.setattr(nextstep, "load", lambda name: {"kind": kind, "real": kind - step, "guess": kind + step, "noise": np.zeros(100)})
    out = nextstep.gain_guess()
    assert out["r"] == pytest.approx(-1) and out["n"] == 100 and out["true"] == pytest.approx(step.std())


def test_the_old_rule_throws_away_most_small_gains():
    assert nextstep.keep_rule()[0.02] == pytest.approx(0.5) and nextstep.keep_rule()[0.01] < 0.1 < 0.9 < nextstep.keep_rule(bar=0.0)[0.01]
