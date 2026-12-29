"""习惯数得对不对：随便走的整局，和从日志、事件里直接数的比；几种要紧的局面自己搭出来。"""

import gzip
import os
import pickle
import random

import numpy as np
from balatro_rl import Env

from training.studies import habits
from training.studies.habits import AT, watch


def wander(root, start=None, scale=0.0001, steps=300):
    """随便走一局 → 日志和一路上的 (观察, 动作, 事件)。"""
    env, rng, log, seen = Env(root, start, scale) if start else Env(root), random.Random(root), [], []
    while env.legal_actions() and len(log) < steps:
        a, o = rng.choice(env.legal_actions()), env.observe()
        seen.append((o, a, env.step(a)[2]))
        log.append(a)
    return log, seen


def test_simple_counts_match_the_log():
    """跳过几次、刷新几次、战斗里用掉几张，和日志里数的一样。"""
    total = np.zeros(len(habits.KEEP))
    for root in range(7_700, 7_740):
        log, seen = wander(root)
        n = watch((root, log))
        assert n[AT["跳过盲注"]] == sum(a[0] == "skip_blind" for a in log) and n[AT["刷新货架"]] == sum(a[0] == "reroll" for a in log)
        assert n[AT["战斗中用掉塔罗牌"]] == sum(a[0] == "use" and o["phase"] == "hand" for o, a, _ in seen)
        assert n[AT["走到最后一家店"]] == 0 and (n >= 0).all()
        total += n
    assert total[AT["跳过盲注"]] > 0


def test_wasted_planets(monkeypatch):
    """牌组全是蓝封、目标分很低：一手过关，手里剩的蓝封比空槽多，多出来的都算白丢；手里有塔罗牌却没先用，记一次没腾。"""
    start = {"deck": [(s, r, None, None, "Blue") for s in ("Spades", "Hearts") for r in range(2, 15) for _ in range(2)], "consumables": ["c_justice"]}
    monkeypatch.setattr(habits, "Env", lambda root: Env(root, start, 0.0001))
    env, log = Env(7_800, start, 0.0001), []
    while not log or log[-1][0] != "play":
        a = ("play", 1) if env.observe()["phase"] == "hand" else ("play_blind",)
        o, log = env.observe(), [*log, a]
        events = env.step(a)[2]
    n, made = watch((7_800, log)), sum(e[0] == "consumable_created" for e in events)
    left = len(o["hand"]) - 1
    assert made == o["consumable_slots"] - 1 and n[AT["蓝封变出的星球"]] == made and n[AT["星球白丢"]] == left - made > 0 and n[AT["槽不够时没腾"]] == 1

    env = Env(7_800, start, 0.0001)
    env.step(("play_blind",))
    use = next(a for a in env.legal_actions() if a[0] == "use")
    n = watch((7_800, [("play_blind",), use, ("play", 1)]))
    assert n[AT["槽不够时先腾槽"]] == 1 and n[AT["槽不够时没腾"]] == 0 and n[AT["战斗中用掉塔罗牌"]] == 1


def test_last_shop_is_per_visit(monkeypatch):
    """最后一家店剩几元只算走到那里的局。"""
    a, b = np.zeros((4, len(habits.KEEP))), np.zeros((4, len(habits.KEEP)))
    a[:2, AT["走到最后一家店"]], a[:2, AT["最后一家店剩几元"]] = 1, (10, 20)
    b[3, AT["走到最后一家店"]], b[3, AT["最后一家店剩几元"]] = 1, 5
    monkeypatch.setattr(habits, "count", lambda k: {"a": a, "b": b}[k])
    rows = {k: (base, rest) for k, base, rest in habits.tell(["a", "b"])}
    assert rows["最后一家店剩几元"][0] == 15 and rows["最后一家店剩几元"][1][0][0] == 5 and rows["最后一家店剩几元"][1][0][1][0] == -10
    assert rows["走到最后一家店"][0] == 0.5 and rows["走到最后一家店"][1][0][0] == 0.25


def test_a_new_exam_is_counted_again(tmp_path, monkeypatch):
    """同一个名目重考过，就不能再读重考以前数好的。"""
    exam = lambda name, tail=".npz": tmp_path / f"{name}{tail}"
    monkeypatch.setattr(habits.rounds, "path", exam)
    monkeypatch.setattr(habits, "OUT", tmp_path / "habits")

    def sit(log, when):
        np.savez(exam("a"), root=np.array([7_900]))
        exam("a", "-logs.pkl.gz").write_bytes(gzip.compress(pickle.dumps([log])))
        os.utime(exam("a"), (when, when))

    skip = AT["跳过盲注"]
    sit([("skip_blind",)], 1_000)
    assert habits.count("a", workers=1)[0, skip] == 1
    kept = tmp_path / "habits" / "a.npy"
    os.utime(kept, (2_000, 2_000))
    exam("a", "-logs.pkl.gz").write_bytes(b"")  # 没重考过就只读存下的，不碰日志
    assert habits.count("a", workers=1)[0, skip] == 1
    sit([("play_blind",)], 3_000)
    assert habits.count("a", workers=1)[0, skip] == 0
