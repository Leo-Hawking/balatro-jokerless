"""新动作和天文台的统计数得对不对：随便走的整局，和从前后两个局面看出来的比；天文台的倍数和引擎真算的分数比。"""

from collections import Counter

import numpy as np
import pytest
from balatro_rl import Env

torch = pytest.importorskip("torch")

from training.runner import PLANET_HAND  # noqa: E402
from training.studies import opened  # noqa: E402

EYE = ["v_telescope", "v_observatory"]
SEEN = ("买星球牌留着", "天体包里不拿", "选盲注时卖牌", "买货架上的游戏牌", "提前重置 Boss")  # 从前后两个局面看得出来的


def told(log, root, start, monkeypatch, ease=1.0):
    monkeypatch.setattr(opened, "Env", lambda r: Env(r, start, ease))
    return dict(zip(opened.KEEP, opened.watch((root, log))))


@pytest.mark.parametrize("held", [0, 1, 2])
def test_the_multiplier_is_what_the_engine_really_adds(held, monkeypatch):
    """同一手高牌，留着几张冥王星，分数就该是没留时的 1.5 的几次方倍；别的牌型的星球不算。"""
    root, start = 7_400, {"vouchers": EYE, "consumables": ["c_pluto"] * held + ["c_saturn"] * (2 - held)}
    points = []
    for s in ({"vouchers": EYE}, start):
        env = Env(root, s)
        env.step(("play_blind",))
        points.append(next(e[4] for e in env.step(("play", 1))[2] if e[0] == "hand_scored"))
    n = told([("play_blind",), ("play", 1)], root, start, monkeypatch)
    assert n["有天文台时出的牌"] == 1 and n["其中乘上了"] == (held > 0)
    assert abs(points[1] - points[0] * np.exp(n["天文台倍数的对数"])) <= 1 + 1.5**held  # 分数向下取整
    assert n["有天文台时打的盲注"] == 1 and n["有天文台"] == n["有望远镜"] == 1


def test_counts_match_what_changed_on_the_table(monkeypatch):
    """随便走的整局。每样都从前后两个局面看：货架上少的那张星球牌进了槽、包关了什么也没升、没跳盲 Boss 却换了。"""
    start, total = {"vouchers": ["v_telescope", "v_magic_trick", "v_directors_cut"], "consumables": ["c_pluto"], "dollars": 60}, dict.fromkeys(opened.KEEP, 0)
    for root in range(7_400, 7_430):
        env, rng, log, want = Env(root, start, 0.02), np.random.default_rng(root), [], dict.fromkeys(opened.NEW, 0)
        while (can := env.legal_actions()) and len(log) < 200:
            plays = [a for a in can if a[0] == "play"]
            a = plays[rng.integers(len(plays))] if plays and rng.random() < 0.6 else can[rng.integers(len(can))]
            o = env.observe()
            env.step(a)
            log.append(a)
            p, stars = env.observe(), lambda x: sum(k in PLANET_HAND for k, _ in x["consumables"])
            deck = lambda x: sum(len(x[z]) for z in ("hand", "unseen", "discard"))
            same, fewer = o["phase"] == p["phase"], len(p["consumables"]) < len(o["consumables"])
            keys = lambda x, zone: Counter(str(c[0]) for c in x[zone])
            gone, new = keys(o, "shop") - keys(p, "shop"), keys(p, "consumables") - keys(o, "consumables")
            want["买星球牌留着"] += o["phase"] == p["phase"] == "shop" and gone == new and gone.total() == 1 and stars(p) > stars(o)
            want["天体包里不拿"] += o["phase"] == "planet_pack" and not same and o["levels"] == p["levels"] and stars(o) == stars(p)
            want["选盲注时卖牌"] += o["phase"] == "blind_select" and same and fewer and p["dollars"] > o["dollars"] and a[0] == "sell"
            want["买货架上的游戏牌"] += o["phase"] == p["phase"] == "shop" and deck(p) > deck(o) and len(p["shop"]) < len(o["shop"])
            want["提前重置 Boss"] += o["phase"] == p["phase"] == "blind_select" and o["blinds"][2] != p["blinds"][2] and o["skips"] == p["skips"]
        n = told(log, root, start, monkeypatch, 0.02)
        assert {k: n[k] for k in SEEN} == {k: want[k] for k in SEEN}, root
        total = {k: total[k] + n[k] for k in total}
    assert min(total[k] for k in (*SEEN, "选盲注时用牌")) > 0, total


def test_the_summary_is_per_game_and_the_shares_are_shares():
    n = np.zeros((4, len(opened.KEEP)))
    n[:, opened.AT["买星球牌留着"]] = 1, 0, 2, 0
    n[0, [opened.AT[k] for k in ("有天文台", "买得起天文台", "其中买了", "有天文台时打的盲注", "开打时留着主力星球", "有天文台时出的牌", "其中乘上了")]] = 1, 2, 1, 4, 6, 10, 5
    n[0, opened.AT["天文台倍数的对数"]] = 5 * np.log(1.5)
    s = opened.summary(n)
    assert s["买星球牌留着"] == 0.75 and s["有天文台的局"] == 0.25 and s["摆着又买得起天文台时买它"] == 0.5
    assert s["有天文台时，开打前留着几张主力星球"] == 1.5 and s["有天文台时，出的牌乘上了的"] == 0.5 and abs(s["有天文台时，倍率平均乘多少"] - 1.5**0.5) < 1e-9
