"""牌力尺子和“投入同样多”：分数和引擎对得上，牌组改了几张对得上。"""

from collections import Counter

import numpy as np
import pytest
from balatro_rl import Env

from training.studies import builds, ruler

DECKS = {
    "Flush": [("Hearts", r, m, None, None) for r, m in ((3, None), (5, "m_glass"), (9, "m_mult"), (11, None), (14, "m_bonus"))] + [("Spades", 2, "m_steel", None, None), ("Clubs", 7, None, None, None), ("Spades", 12, None, None, None)],
    "Straight": [("Hearts", 6, "m_glass", None, None), ("Spades", 7, None, None, None), ("Clubs", 8, None, None, None), ("Clubs", 9, "m_mult", None, None), ("Diamonds", 10, None, None, None), ("Hearts", 2, "m_steel", None, "Red"), ("Clubs", 13, None, None, None), ("Spades", 13, None, None, None)],
    "Four of a Kind": [(s, 9, m, None, None) for s, m in (("Hearts", "m_glass"), ("Spades", None), ("Clubs", None), ("Diamonds", "m_glass"))] + [("Hearts", 2, "m_steel", None, None), ("Clubs", 4, None, None, None), ("Spades", 6, None, None, None), ("Diamonds", 13, None, None, None)],
}


@pytest.mark.parametrize("hand", DECKS)
def test_score_matches_the_engine(hand):
    """整副牌只有 8 张、只出一次牌：尺子算的总分和引擎打出来的一样。"""
    deck, levels = DECKS[hand], {hand: 4}
    want = ruler.measure([deck], [levels], hand, hands=1, discards=0, trials=3)[0]
    env = Env(1, {"deck": deck, "levels": levels, "ante": 8})
    env.step(("play_blind",))
    ours = {"Flush": lambda c: c[0] == "Hearts", "Straight": lambda c: 6 <= c[1] <= 10, "Four of a Kind": lambda c: c[1] == 9}[hand]
    env.step(("play", sum(1 << i for i, c in enumerate(env.observe()["hand"]) if ours(c))))
    assert np.allclose(want, env.observe()["chips"], rtol=1e-4, atol=1.0)


def test_made_hands():
    """全是红桃，每次出牌都是同花；一张能凑的都没有，一分没有。"""
    hearts = [("Hearts", r, None, None, None) for r in range(2, 15)] * 4
    assert (ruler.measure([hearts], [{"Flush": 1}], "Flush", trials=50) > 4 * 35 * 4).all()
    assert (ruler.measure([[(s, 2 + i % 3, None, None, None) for i in range(12) for s in ("Spades", "Hearts")]], [{}], "Straight", trials=50) == 0).all()


def test_same_budget():
    """每个流派花掉的塔罗牌一样多，牌组改了几张和写的一致。"""
    for ante, (_, tarots, _) in builds.STAGES.items():
        for way, (_, spends) in builds.WAYS.items():
            spend = spends[tarots]
            assert sum(spend.values()) == tarots, (ante, way)
            deck = builds.build(np.random.default_rng(ante), way, tarots)
            marks = Counter(c[2] for c in deck)
            assert len(deck) == 52 - 2 * spend.get("hang", 0)
            assert marks["m_steel"] == spend.get("steel", 0) and marks["m_glass"] == spend.get("glass", 0) + spend.get("death", 0)
            if way == "同花，先改花色":
                assert max(Counter(c[0] for c in deck).values()) == 13 + 3 * spend["suit"]
