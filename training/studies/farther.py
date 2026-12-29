"""不训练，让练好的策略一直往下打，看能走到第几底注：成功样本够不够直接拿第八底注当目标。

    python -m training.studies.farther T-J33-s43-main                          # 4,096 局，正常难度，约 1 分钟
    python -m training.studies.farther T-J33-s43-main --scale 0.1 --games 1024  # 目标分降到十分之一，看牌力差多少倍

只用来探路，不算成绩。结果存进这次训练自己的目录。
"""

import argparse

import numpy as np
from balatro_rl import ENHANCEMENTS, Env

from ..ante_two import DATA
from ..encoding import SLOTS
from ..replay import policy, store
from ..runner import Game, play_all
from ..text import table
from .tarot_evidence import block

ANTES = 8
MARKS = ("m_glass", "m_steel", "m_mult", "m_bonus")
assert set(MARKS) <= set(ENHANCEMENTS)


class Far(Game):
    """多记一样：每个盲注里最高的一手是目标分的几成。"""

    def __init__(self, env):
        self.best = {}
        super().__init__(env, None)

    def _do(self, action):
        before = self.env.observe() if action[0] == "play" else None
        events = super()._do(action)
        for e in events:
            if e[0] == "hand_scored":
                at = (before["ante"], before["next_blind"])
                self.best[at] = max(self.best.get(at, 0), e[4] / before["target"])
        return events


def far(run, roots, scale=1.0):
    """每局：打过几个盲注（0 到 24），停在哪个 Boss，进每个底注时的家底，每个盲注最高一手占目标几成。"""
    games = [Far(Env(r, None, scale)) for r in roots]
    n = len(games)
    out = {
        "root": np.array(roots), "stage": np.zeros(n, int), "decisions": np.zeros((n, 2), int), "last": np.full(n, "", "U20"),
        "deck": np.full((n, ANTES, len(MARKS) + 1), -1), "level": np.full((n, ANTES), -1), "cash": np.full((n, ANTES), -99),
    }  # fmt: skip
    for i, o, kind, _, cleared in play_all(games, policy(run), f"ante{ANTES}", store(run)):
        a = o["ante"] - 1
        out["decisions"][i, 0] += 1
        if a >= 0 and out["level"][i, a] < 0:  # 进这个底注后的第一次出牌决策
            cards = [c[2] for zone in ("hand", "unseen", "discard") for c in o[zone] if c]
            out["deck"][i, a] = [*map(cards.count, MARKS), len(cards)]
            out["level"][i, a], out["cash"][i, a] = max(o["levels"].values()), o["dollars"]
        out["last"][i] = o["blinds"][2] if o["next_blind"] == "Boss" else o["next_blind"]
        if cleared:
            out["stage"][i] = 3 * a + SLOTS[o["next_blind"]] + 1
    out["decisions"][:, 1] = [sum(g.count.values()) for g in games]
    out["best"] = np.array([[g.best.get((a, b), np.nan) for a in range(1, ANTES + 1) for b in SLOTS] for g in games])
    return out


def path(run, n, scale):
    return DATA / run / f"far-{n}-x{scale:g}.npz"


def tell(r):
    n, stage = len(r["stage"]), r["stage"]
    rows = []
    for a in range(ANTES):
        here = r["level"][:, a] >= 0
        if not here.any():
            break
        mean = lambda x: f"{x[here].mean():.1f}"
        best = r["best"][:, 3 * a + 2]
        rows.append([f"第 {a + 1} 底注", f"{here.sum():,}", f"{(stage >= 3 * a + 3).sum():,}", f"{(stage >= 3 * a + 3).mean():.2%}", mean(r["level"][:, a]), mean(r["cash"][:, a]),
                     *(mean(r["deck"][:, a, j]) for j in range(5)), f"{np.nanmedian(best):.0%}" if np.isfinite(best).any() else ""])  # fmt: skip
    head = ["", "进来几局", "打过 Boss 几局", "占全部开局", "最高牌型等级", "钱", "玻璃牌", "钢铁牌", "加倍率的牌", "加筹码的牌", "牌组张数", "Boss 战最高一手占目标"]
    return [f"{n:,} 局，每局平均出牌侧决策 {r['decisions'][:, 0].mean():.0f} 次，在商店里买、开、用、卖、刷新 {r['decisions'][:, 1].mean():.0f} 次", "", *table(head, rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=4096)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    out = path(args.run, args.games, args.scale)
    if not out.exists():
        np.savez_compressed(out, **far(args.run, block(args.run, args.games), args.scale))
    print(f"{args.run}，目标分 × {args.scale:g}：" + "\n".join(tell(np.load(out))))


if __name__ == "__main__":
    main()
