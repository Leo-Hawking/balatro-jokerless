"""误差怎么算：几次训练之间的差别、牌局的运气，取宽的；接力只比两边都走到的开局。"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training.studies import relay  # noqa: E402
from training.studies.confirm import interval  # noqa: E402
from training.studies.confirm_full import cleared, luck  # noqa: E402


def test_luck_matches_the_games():
    """从比例倒推出来的标准误，和直接拿每一局算的一样。"""
    rng = np.random.default_rng(0)
    stages = rng.integers(0, 25, (3, 500))
    direct = [[(s >= 3 * a).std() for a in range(1, 9)] + [(s // 3).std()] for s in stages]
    assert np.allclose(luck(np.array([cleared(s) for s in stages]), 500), np.array(direct) / 500**0.5)


def test_interval_is_never_narrower_than_luck():
    """三个数碰巧一样时，t 区间宽度是 0，要用牌局的运气；三个数差得远时，运气不起作用。"""
    mean, low, high = interval([2, 2, 2], [1, 1, 1])
    assert mean == 2 and high - 2 == pytest.approx(1.96 / 3**0.5) and 2 - low == pytest.approx(high - 2)
    assert interval([0, 5, 10], [1, 1, 1]) == interval([0, 5, 10])


def test_hand_over_compares_the_same_openings(monkeypatch):
    """a 只是把会输的局早早输掉：接手以后的通关率高一倍，可是两边都走到的开局里一点不差。"""
    n = 4096
    won = np.arange(n) % 4 == 0
    files = {"a": np.flatnonzero(np.arange(n) % 4 < 2), "b": np.arange(n)}
    monkeypatch.setattr(relay, "load", lambda seed, whose, by: (files[whose], np.where(won[files[whose]], 24, 12)[:, None].repeat(2, 1)))
    a, b = (np.mean(relay.load(0, who, "")[1] == 24) for who in "ab")
    assert a == 2 * b
    gap, error = relay.paired("a", "b", "")
    assert np.allclose(gap, [[-50, 0, 0]] * 3) and np.allclose(error[:, 1:], 0)


def test_same_assets_two_players(monkeypatch):
    """同样的家底换人接手：只比两边都打过的局面，次序不同也对得上。"""
    games = {"a": np.array([5, 1, 3]), "b": np.array([1, 2, 3, 5])}
    stage = {"a": np.array([[24, 24], [24, 0], [0, 0]]), "b": np.array([[0, 0], [24, 24], [0, 0], [24, 0]])}
    monkeypatch.setattr(relay, "load", lambda seed, whose, by: (games[by], stage[by]))
    gap, _ = relay.swapped("a", "b", "")
    assert np.allclose(gap, 100 / 3)  # 第 1、3、5 局：0.5 − 0、0 − 0、1 − 0.5
